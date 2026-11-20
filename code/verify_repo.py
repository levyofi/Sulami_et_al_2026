"""Quick verification script checking CNN parameter counts, saved checkpoints, and sample GeoTIFFs."""
import json
import os
import sys
import torch
import rasterio as rs

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "code", "dnn_model"))
from model import build_fullres_model

SIZES = [1, 5, 9, 15, 21, 31, 47, 63, 81]
param_counts = {}
for s in SIZES:
    m = build_fullres_model(spatial_size=s)
    param_counts[s] = sum(p.numel() for p in m.parameters())
assert len(set(param_counts.values())) == 1, f"Non-constant params: {param_counts}"
print(f"Verified constant parameter count across all {len(SIZES)} tile sizes: {next(iter(param_counts.values())):,}")

ckpt_path = os.path.join(REPO_ROOT, "models", "best_reanchored_size_31_l1_50_50_seed_0.pth")
cp = torch.load(ckpt_path, map_location="cpu")
m31 = build_fullres_model(spatial_size=31)
m31.load_state_dict(cp["state_dict"])
m31.eval()
with torch.no_grad():
    y = m31(torch.randn(2, 5, 31, 31), torch.randn(2, 8))
assert y.shape == (2,), f"Unexpected output shape: {y.shape}"
print(f"Loaded checkpoint {os.path.basename(ckpt_path)} -> forward pass output shape: {tuple(y.shape)}")

with open(os.path.join(REPO_ROOT, "data", "metadata", "normalization_stats.json")) as f:
    ns = json.load(f)
assert ns["channels"] == ["height", "shade", "real_solar", "skyview", "TGI"]

sample_ir = os.path.join(REPO_ROOT, "data", "submaps_cropped", "Zeelim_23.9.19_1510", "IR_1.tif")
with rs.open(sample_ir) as src:
    arr = src.read(1)
    print(f"Loaded sample raster {os.path.relpath(sample_ir, REPO_ROOT)}: shape={arr.shape}, CRS={src.crs}")
print("ALL VERIFICATION CHECKS PASSED.")
