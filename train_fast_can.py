import os
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# ===============================================================
# 🧠 Capa FastKAN (simplificada, versión base de tu código)
# ===============================================================
class SplineLinear(nn.Linear):
    def __init__(self, in_features, out_features, init_scale=0.1, **kw):
        super().__init__(in_features, out_features, bias=False, **kw)
        nn.init.trunc_normal_(self.weight, mean=0, std=init_scale)

class RadialBasisFunction(nn.Module):
    def __init__(self, grid_min=-2., grid_max=2., num_grids=8):
        super().__init__()
        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.register_buffer("grid", grid)
        self.denominator = (grid_max - grid_min) / (num_grids - 1)
    def forward(self, x):
        return torch.exp(-((x[..., None] - self.grid) / self.denominator) ** 2)

class FastKANLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_grids=8):
        super().__init__()
        self.rbf = RadialBasisFunction(num_grids=num_grids)
        self.spline = SplineLinear(in_dim * num_grids, out_dim)
        self.base = nn.Linear(in_dim, out_dim)
        self.act = nn.SiLU()
    def forward(self, x):
        b = self.rbf(x).reshape(x.shape[0], -1)
        return self.spline(b) + self.base(self.act(x))

class FastKANFusionNet(nn.Module):
    def __init__(self, rgb_dim=3*224*224, ms_bands=4, num_classes=2):
        super().__init__()
        # codificadores RGB y MS
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten()
        )
        self.ms_encoder = nn.Sequential(
            nn.Conv2d(ms_bands, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten()
        )
        fused_dim = 32*8*8*2
        self.fusion_kan = FastKANLayer(fused_dim, 128)
        self.classifier = nn.Linear(128, num_classes)
    def forward(self, rgb, ms):
        x1 = self.rgb_encoder(rgb)
        x2 = self.ms_encoder(ms)
        x = torch.cat([x1, x2], dim=1)
        x = self.fusion_kan(x)
        return self.classifier(x)

# ===============================================================
# 📦 Dataset loader
# ===============================================================
class FusionDataset(Dataset):
    def __init__(self, index_csv, stats_json, split="train"):
        df = pd.read_csv(index_csv)
        self.df = df[df.split == split].reset_index(drop=True)
        self.stats = json.load(open(stats_json))
        self.rgb_mean = torch.tensor(self.stats["rgb_mean"]).view(3,1,1)
        self.rgb_std  = torch.tensor(self.stats["rgb_std"]).view(3,1,1)
        self.ms_mean  = torch.tensor(self.stats["ms_mean"]).view(-1,1,1) if "ms_mean" in self.stats else 0
        self.ms_std   = torch.tensor(self.stats["ms_std"]).view(-1,1,1) if "ms_std" in self.stats else 1
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # RGB
        rgb = np.array(Image.open(row.rgb_path).convert("RGB"), dtype=np.float32)/255.0
        rgb = torch.from_numpy(rgb.transpose(2,0,1))
        rgb = (rgb - self.rgb_mean) / self.rgb_std
        # MS
        ms = np.load(row.ms_path).astype(np.float32)
        ms = torch.from_numpy(ms.transpose(2,0,1))
        ms = (ms - self.ms_mean) / self.ms_std
        # label
        label = torch.tensor(row.label, dtype=torch.long)
        return rgb, ms, label

# ===============================================================
# ⚙️ Entrenamiento
# ===============================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for rgb, ms, label in loader:
        rgb, ms, label = rgb.to(device), ms.to(device), label.to(device)
        optimizer.zero_grad()
        out = model(rgb, ms)
        loss = criterion(out, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * label.size(0)
        pred = out.argmax(1)
        correct += (pred == label).sum().item()
        total += label.size(0)
    return total_loss/total, correct/total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for rgb, ms, label in loader:
            rgb, ms, label = rgb.to(device), ms.to(device), label.to(device)
            out = model(rgb, ms)
            loss = criterion(out, label)
            total_loss += loss.item() * label.size(0)
            pred = out.argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)
    return total_loss/total, correct/total

# ===============================================================
# 🚀 Main
# ===============================================================
def main(index_csv="../data/processed/index.csv",
         stats_json="../data/meta/stats.json",
         ms_bands=None,  # <-- permite None
         num_classes=2, epochs=15, batch_size=8, lr=1e-3, device=None):
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("🧠 Device:", device)

    # Carga datasets/loader como ya lo tienes...
    train_ds = FusionDataset(index_csv, stats_json, split="train")
    val_ds   = FusionDataset(index_csv, stats_json, split="val")

    # Detecta ms_bands si no se pasó
    if ms_bands is None:
        ms_bands = infer_ms_bands_from_index(index_csv)

    print(f"[INFO] Usando ms_bands={ms_bands}")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)

    model = FastKANFusionNet(ms_bands=ms_bands, num_classes=num_classes).to(device)
    # ... resto igual
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d}: Train loss={tr_loss:.4f}, acc={tr_acc:.3f} | Val loss={val_loss:.4f}, acc={val_acc:.3f}")

    os.makedirs("runs/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "runs/checkpoints/fastkan_fusion_best.pth")
    print("✅ Modelo guardado en runs/checkpoints/fastkan_fusion_best.pth")
def infer_ms_bands_from_index(index_csv_path: str) -> int:
    import pandas as pd, numpy as np
    df = pd.read_csv(index_csv_path)
    if len(df) == 0:
        raise RuntimeError("index.csv está vacío.")
    sample = df.iloc[0].ms_path
    arr = np.load(sample)
    if arr.ndim == 4:
        # Caso como [H, W, 3, 4] -> aplanar a 12
        c = int(arr.shape[-1] * arr.shape[-2])
    else:
        c = int(arr.shape[-1])
    print(f"[INFO] Detectadas {c} bandas MS en '{sample}'.")
    return c

if __name__ == "__main__":
    main()
