"""Comprehensive repository verification script.

Verifies:
  1. Constant FullResDilatedCNN parameter count (55,729) across all 9 tile widths.
  2. Presence of all 27 pretrained checkpoints (9 sizes x 3 seeds) and forward pass.
  3. Exact 33-flight catalog (23 train, 10 test) and thermal calibration statistics (Fig. S2).
  4. Normalization metadata schema and sample GeoTIFFs (thermal + RGB).
  5. Exact consistency of key reproduced statistical result tables with the manuscript.
  6. Presence of all 12 manuscript and supplementary figures.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import torch
import rasterio as rs

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "code", "dnn_model"))
from model import build_fullres_model

SIZES = [1, 5, 9, 15, 21, 31, 47, 63, 81]
SEEDS = [0, 1, 2]

# 1. Constant parameter count across all 9 tile sizes
param_counts = {}
for s in SIZES:
    m = build_fullres_model(spatial_size=s)
    param_counts[s] = sum(p.numel() for p in m.parameters())
assert len(set(param_counts.values())) == 1, f"Non-constant params: {param_counts}"
n_params = next(iter(param_counts.values()))
assert n_params == 55729, f"Expected 55,729 params, got {n_params}"
print(f"[OK] Constant parameter count across all {len(SIZES)} tile sizes: {n_params:,}")

# 2. All 27 checkpoints present + forward-pass check
missing_ckpts = []
for s in SIZES:
    for seed in SEEDS:
        p = os.path.join(REPO_ROOT, "models", f"best_reanchored_size_{s}_l1_50_50_seed_{seed}.pth")
        if not os.path.exists(p):
            missing_ckpts.append(p)
assert not missing_ckpts, f"Missing checkpoints: {missing_ckpts[:5]}"
ckpt_path = os.path.join(REPO_ROOT, "models", "best_reanchored_size_31_l1_50_50_seed_0.pth")
cp = torch.load(ckpt_path, map_location="cpu", weights_only=False)
m31 = build_fullres_model(spatial_size=31)
m31.load_state_dict(cp["state_dict"])
m31.eval()
with torch.no_grad():
    y = m31(torch.randn(2, 5, 31, 31), torch.randn(2, 8))
assert y.shape == (2,), f"Unexpected output shape: {y.shape}"
print(f"[OK] All 27 checkpoints present; verified forward pass on {os.path.basename(ckpt_path)} -> {tuple(y.shape)}")

# 3. 33-flight catalog & calibration stats (Table S1 / Fig. S2)
dm = pd.read_csv(os.path.join(REPO_ROOT, "data", "desert_maps.csv"))
assert len(dm) == 33 and int((dm["train"] == 1).sum()) == 23 and int((dm["test"] == 1).sum()) == 10, (
    f"Unexpected desert_maps.csv flight counts: total={len(dm)}"
)
reg = stats.linregress(dm["mean_station"], dm["mean_flight"])
assert abs(reg.slope - 0.99) < 0.01 and abs(reg.rvalue ** 2 - 0.92) < 0.01
off_mean = float(dm["Diff st-flight"].mean())
assert abs(off_mean - 1.10) < 0.02
print(f"[OK] 33-flight catalog verified (23 train, 10 test; slope={reg.slope:.2f}, R2={reg.rvalue**2:.2f}, offset={off_mean:+.2f} C)")

# 4. Normalization schema & sample rasters
with open(os.path.join(REPO_ROOT, "data", "metadata", "normalization_stats.json")) as f:
    ns = json.load(f)
assert ns["channels"] == ["height", "shade", "real_solar", "skyview", "TGI"]

sample_ir = os.path.join(REPO_ROOT, "data", "submaps_cropped", "Zeelim_23.9.19_1510", "IR_1.tif")
with rs.open(sample_ir) as src:
    arr = src.read(1)
    assert arr.size > 0
print(f"[OK] Loaded sample thermal raster {os.path.relpath(sample_ir, REPO_ROOT)}: shape={arr.shape}, CRS={src.crs}")

sample_rgb = os.path.join(REPO_ROOT, "data", "sample_rgb", "Zeelim_23.9.19_1410_submap5_rgb.tif")
with rs.open(sample_rgb) as src:
    rgb = src.read([1, 2, 3])
    assert rgb.shape[0] == 3
print(f"[OK] Loaded sample RGB raster {os.path.relpath(sample_rgb, REPO_ROOT)}: shape={rgb.shape}, CRS={src.crs}")

# 5. Consistency of key statistical output tables with manuscript numbers
res_dir = os.path.join(REPO_ROOT, "code", "statistical_analysis", "results")
gamm_aic = pd.read_csv(os.path.join(res_dir, "gamm_aic_comparison_self_anchored.csv"))
assert abs(float(gamm_aic.sort_values("AIC").iloc[1]["delta_AIC"]) - 35.3) < 0.15

abl = pd.read_csv(os.path.join(res_dir, "final_model_pairwise_ablation_contrasts.csv"))
solar_row = abl[abl["condition"] == "real_solar"].iloc[0]
pool_row = abl[abl["condition"] == "no_pooling"].iloc[0]
assert abs(float(solar_row["ratio"]) - 1.658) < 0.005
assert abs(float(pool_row["ratio"]) - 1.518) < 0.005

lat_sens = pd.read_csv(os.path.join(res_dir, "lateral_on_off_offset_sensitivity.csv"))
sh_eq2 = lat_sens[(lat_sens["offset"] == "eq2_open") & (lat_sens["microhabitat"] == "shade")].iloc[0]
sh_mid = lat_sens[(lat_sens["offset"] == "eq2_open_midday") & (lat_sens["microhabitat"] == "shade")].iloc[0]
sh_raw = lat_sens[(lat_sens["offset"] == "none") & (lat_sens["microhabitat"] == "shade")].iloc[0]
assert abs(float(sh_eq2["MSE_ratio"]) - 0.451) < 0.002
assert abs(float(sh_mid["MSE_ratio"]) - 0.515) < 0.002
assert abs(float(sh_raw["MSE_ratio"]) - 0.626) < 0.002

matched = pd.read_csv(os.path.join(res_dir, "matched_2d_vs_cnn_glmm.csv")).iloc[0]
assert int(matched["n_submaps"]) == 27 and int(matched["cnn_lower_n"]) == 23
assert abs(float(matched["glmm_ratio"]) - 0.558) < 0.002
print("[OK] Statistical result tables match manuscript (Tables S2, S3, S5 & Sec. 3.1-3.3)")

# 6. All 12 publication & supplementary figures present
expected_figs = [
    "Sulami_Fig_1.jpg",
    "Figure 2.png",
    "Figure 3.jpg",
    "schematic_lateral_vs_no_lateral.png",
    "Figure_4_diurnal_gamm_scaling_self_anchored.png",
    "Figure 6.png",
    "Figure_lateral_on_off_paired_boxplot.pdf",
    "Figure_S1_rgb_submap.png",
    "Figure_S2_station_offset.png",
    "figure_dilation_padding_stages.png",
    "Figure_final_model_architecture_CI.png",
    "Figure_lateral_cells_tracked_1610.png",
]
missing_figs = [f for f in expected_figs if not os.path.exists(os.path.join(REPO_ROOT, "figures", f))]
assert not missing_figs, f"Missing figures in figures/: {missing_figs}"
print(f"[OK] All {len(expected_figs)} manuscript and supplementary figures present in figures/")

print("\nALL VERIFICATION CHECKS PASSED.")
