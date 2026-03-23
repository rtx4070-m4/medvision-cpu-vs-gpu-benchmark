"""
AI Medical Imaging — Google Colab Quick-Start
=============================================
Paste this entire file into a Colab notebook cell and run it.
It will:
  1. Clone / mount the project
  2. Install all Python dependencies
  3. Generate a synthetic dataset
  4. Train for a few epochs (GPU if available)
  5. Run the CPU vs GPU benchmark
  6. Generate benchmark graphs

Usage:
    # In a Colab cell:
    !pip install -q gdown
    exec(open('colab_setup.py').read())
    # — OR simply paste this file's contents into a cell —
"""

import subprocess, sys, os, time

# ── 0. Helpers ───────────────────────────────────────────────
def run(cmd, **kw):
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, check=False, **kw)
    return result.returncode == 0

def pip(*packages):
    run(f"{sys.executable} -m pip install -q " + " ".join(packages))

# ── 1. Check GPU ─────────────────────────────────────────────
try:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  GPU: {torch.cuda.get_device_name(0) if device=='cuda' else 'None (CPU mode)'}")
except ImportError:
    device = "cpu"

print(f"  Device: {device}")

# ── 2. Install dependencies ──────────────────────────────────
print("\n[1/5] Installing Python packages…")
pip("torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu118") \
    if device == "cuda" else pip("torch", "torchvision")

pip(
    "fastapi", "uvicorn[standard]", "streamlit",
    "Pillow", "psutil", "matplotlib", "seaborn",
    "scikit-learn", "pandas", "loguru", "pydantic",
    "tqdm", "albumentations", "timm"
)

import torch
import torchvision
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import psutil, time, json, os
from pathlib import Path

print("  ✅ All packages installed")

# ── 3. Synthetic dataset ─────────────────────────────────────
print("\n[2/5] Generating synthetic medical dataset…")

DATA_ROOT = Path("/tmp/medical_dataset")
for split in ["train", "val"]:
    for cls in ["NORMAL", "PNEUMONIA"]:
        (DATA_ROOT / split / cls).mkdir(parents=True, exist_ok=True)

def make_xray(label: str, idx: int, split: str):
    """Generate a synthetic grayscale chest X-ray image."""
    img = np.random.randint(20, 80, (224, 224), dtype=np.uint8)
    # Lung-like ellipses
    cy, cx = 112, 112
    for sign in [-1, 1]:
        for r in range(40, 90, 10):
            for angle in range(0, 360, 5):
                import math
                y = int(cy + r * math.sin(math.radians(angle)))
                x = int(cx + sign * r * 0.6 * math.cos(math.radians(angle)))
                if 0 <= y < 224 and 0 <= x < 224:
                    img[y, x] = min(255, img[y, x] + 40)
    if label == "PNEUMONIA":
        # Add opacities
        for _ in range(15):
            ry, rx = np.random.randint(60, 160, 2)
            for dy in range(-15, 15):
                for dx in range(-15, 15):
                    if 0 <= ry+dy < 224 and 0 <= rx+dx < 224:
                        img[ry+dy, rx+dx] = min(255, img[ry+dy, rx+dx] + 80)
    Image.fromarray(img).save(DATA_ROOT / split / label / f"{label}_{idx}.png")

counts = {"train": {"NORMAL": 100, "PNEUMONIA": 100},
          "val":   {"NORMAL": 25,  "PNEUMONIA": 25}}

for split, cls_counts in counts.items():
    for cls, n in cls_counts.items():
        for i in range(n):
            make_xray(cls, i, split)

total = sum(sum(c.values()) for c in counts.values())
print(f"  ✅ Generated {total} synthetic images")

# ── 4. Quick training ────────────────────────────────────────
print("\n[3/5] Training ResNet-50 (5 epochs)…")

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import DataLoader
import torch.nn as nn

transform_train = T.Compose([
    T.Resize((224, 224)), T.Grayscale(3),
    T.RandomHorizontalFlip(), T.RandomRotation(10),
    T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
transform_val = T.Compose([
    T.Resize((224, 224)), T.Grayscale(3),
    T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_ds = ImageFolder(str(DATA_ROOT/"train"), transform=transform_train)
val_ds   = ImageFolder(str(DATA_ROOT/"val"),   transform=transform_val)
train_dl = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=2)
val_dl   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=2)

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(2048, 2)
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
criterion = nn.CrossEntropyLoss()

history = {"train_loss":[], "val_acc":[]}
for epoch in range(5):
    model.train(); total_loss = 0
    for imgs, labels in train_dl:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward(); optimizer.step()
        total_loss += loss.item()

    model.eval(); correct = total = 0
    with torch.no_grad():
        for imgs, labels in val_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    acc = correct / total
    history["train_loss"].append(total_loss / len(train_dl))
    history["val_acc"].append(acc)
    print(f"    Epoch {epoch+1}/5 | loss={history['train_loss'][-1]:.4f} | val_acc={acc:.3f}")

torch.save(model.state_dict(), "/tmp/medical_model.pth")
print("  ✅ Model saved → /tmp/medical_model.pth")

# ── 5. Benchmark ─────────────────────────────────────────────
print("\n[4/5] Running CPU vs GPU benchmark…")

model.eval()
BATCH_SIZES = [1, 4, 8, 16, 32]
N_RUNS = 20

results = {}
for dev_name, dev in [("cpu", "cpu")] + ([("cuda", "cuda")] if torch.cuda.is_available() else []):
    m = model.to(dev)
    results[dev_name] = {}
    for bs in BATCH_SIZES:
        dummy = torch.randn(bs, 3, 224, 224).to(dev)
        with torch.no_grad():
            for _ in range(3): m(dummy)   # warmup
        times = []
        for _ in range(N_RUNS):
            if dev == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(): m(dummy)
            if dev == "cuda": torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        mean_ms = np.mean(times)
        results[dev_name][bs] = {"mean_ms": mean_ms, "throughput": bs / (mean_ms / 1000)}
        print(f"    {dev_name.upper()} bs={bs:>2} → {mean_ms:6.1f} ms  ({bs/(mean_ms/1000):.1f} img/s)")

os.makedirs("/tmp/results", exist_ok=True)
with open("/tmp/results/colab_benchmark.json", "w") as f:
    json.dump(results, f, indent=2)
print("  ✅ Benchmark complete")

# ── 6. Visualise ─────────────────────────────────────────────
print("\n[5/5] Generating graphs…")
os.makedirs("/tmp/graphs", exist_ok=True)
plt.style.use("dark_background")
COLORS = {"cpu": "#4C9BE8", "cuda": "#F97316"}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor("#0D1117")

for ax in axes:
    ax.set_facecolor("#161B22")
    for sp in ax.spines.values(): sp.set_color("#30363D")
    ax.tick_params(colors="#8B949E")
    ax.xaxis.label.set_color("#C9D1D9"); ax.yaxis.label.set_color("#C9D1D9")
    ax.title.set_color("#E6EDF3")

# Latency
ax = axes[0]
for dev, color in COLORS.items():
    if dev not in results: continue
    bs_list   = sorted(results[dev].keys())
    mean_vals = [results[dev][b]["mean_ms"] for b in bs_list]
    ax.plot(bs_list, mean_vals, "o-", color=color, label=dev.upper(), lw=2, ms=7)
ax.set_title("Inference Latency"); ax.set_xlabel("Batch Size"); ax.set_ylabel("Mean Time (ms)")
ax.legend(facecolor="#21262D", edgecolor="#30363D", labelcolor="#C9D1D9")

# Throughput
ax = axes[1]
for dev, color in COLORS.items():
    if dev not in results: continue
    bs_list = sorted(results[dev].keys())
    tput    = [results[dev][b]["throughput"] for b in bs_list]
    ax.plot(bs_list, tput, "s-", color=color, label=dev.upper(), lw=2, ms=7)
ax.set_title("Throughput"); ax.set_xlabel("Batch Size"); ax.set_ylabel("Images / Second")
ax.legend(facecolor="#21262D", edgecolor="#30363D", labelcolor="#C9D1D9")

# Training curves
ax = axes[2]
epochs = range(1, len(history["train_loss"]) + 1)
ax2 = ax.twinx()
ax.plot(epochs, history["train_loss"], "o-", color="#4C9BE8", label="Train Loss", lw=2)
ax2.plot(epochs, history["val_acc"],   "s-", color="#3FB950", label="Val Acc",   lw=2)
ax.set_title("Training Progress"); ax.set_xlabel("Epoch")
ax.set_ylabel("Loss", color="#4C9BE8"); ax2.set_ylabel("Accuracy", color="#3FB950")
ax.tick_params(axis="y", colors="#4C9BE8"); ax2.tick_params(axis="y", colors="#3FB950")
ax2.set_facecolor("#161B22")

plt.tight_layout()
plt.savefig("/tmp/graphs/colab_benchmark.png", dpi=150,
            bbox_inches="tight", facecolor="#0D1117")
plt.show()
print("  ✅ Graph saved → /tmp/graphs/colab_benchmark.png")

print("""
╔══════════════════════════════════════════════════════════╗
║  ✅ Colab setup complete!                                ║
║                                                          ║
║  Files:                                                  ║
║    Model:     /tmp/medical_model.pth                     ║
║    Benchmark: /tmp/results/colab_benchmark.json          ║
║    Graphs:    /tmp/graphs/colab_benchmark.png            ║
╚══════════════════════════════════════════════════════════╝
""")
