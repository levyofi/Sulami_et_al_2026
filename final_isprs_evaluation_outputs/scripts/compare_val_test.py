import pickle
import torch
import pandas as pd
import sys
import os
sys.path.append('code')
from MicroclimateModelAnalysis import MicroclimateModelAnalysis

print("Loading data and calculating exact block performance...")
ma = MicroclimateModelAnalysis('/data/idan/complete_subimages_cropped', 'data/models', None, None, 47, 'cuda')

with open('error_maps_model_size_47.pkl', 'rb') as f:
    error_maps = pickle.load(f)

def get_val_block_mask(flight, shape):
    import hashlib
    H, W = shape
    mask = torch.zeros(shape, dtype=torch.bool)
    meta = ma.predicted_maps_raster_metadata.get(flight)
    if not meta:
        import rasterio as rs
        raster_path = os.path.join(ma.maps_folder, flight[:-2], f'IR_{flight[-1]}.tif')
        try:
            with rs.open(raster_path) as src:
                meta = src.meta.copy()
            ma.predicted_maps_raster_metadata[flight] = meta
        except Exception as e:
            return mask
            
    transform = meta['transform']
    orig_h, orig_w = meta['height'], meta['width']
    crop_top = (orig_h - H) // 2
    crop_left = (orig_w - W) // 2
    j, i = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
    j = j + crop_left
    i = i + crop_top
    x = transform.c + j * transform.a + i * transform.b
    y = transform.f + j * transform.d + i * transform.e
    block_size_m = 50
    buffer_size_m = 6
    block_x = torch.floor(x / block_size_m).to(torch.int32)
    block_y = torch.floor(y / block_size_m).to(torch.int32)
    unique_blocks = torch.unique(torch.stack((block_x.flatten(), block_y.flatten()), dim=1), dim=0)
    
    for b in unique_blocks:
        bx, by = b[0].item(), b[1].item()
        block_hash = int(hashlib.md5(f"{bx}_{by}".encode()).hexdigest(), 16) % 100
        
        if 15 <= block_hash < 30: # Val block
            block_mask = (block_x == bx) & (block_y == by)
            dist_x = torch.min(x - bx * block_size_m, (bx + 1) * block_size_m - x)
            dist_y = torch.min(y - by * block_size_m, (by + 1) * block_size_m - y)
            buffer_mask = (dist_x >= buffer_size_m) & (dist_y >= buffer_size_m)
            mask[block_mask & buffer_mask] = True
    return mask

val_errors = []
test_errors = []

for flight, error_map in error_maps.items():
    test_mask = ma.get_test_block_mask(flight, error_map.shape).to(error_map.device)
    val_mask = get_val_block_mask(flight, error_map.shape).to(error_map.device)
    
    t_err = error_map[test_mask]
    v_err = error_map[val_mask]
    
    if len(t_err) > 0:
        test_errors.append(t_err)
    if len(v_err) > 0:
        val_errors.append(v_err)

all_test = torch.cat(test_errors)
all_val = torch.cat(val_errors)

# Calculate global micro-average (exact pixel weighting)
t_mae = torch.nanmean(torch.abs(all_test)).item()
t_rmse = (torch.nanmean(all_test**2)**0.5).item()

v_mae = torch.nanmean(torch.abs(all_val)).item()
v_rmse = (torch.nanmean(all_val**2)**0.5).item()

print(f"Model Size 47x47 Micro-Average Validation vs Test Loss:")
print("-" * 50)
print(f"Test Set (Hash 0-14)  : MAE = {t_mae:.4f} °C, RMSE = {t_rmse:.4f} °C (Pixels: {len(all_test):,})")
print(f"Val Set  (Hash 15-29) : MAE = {v_mae:.4f} °C, RMSE = {v_rmse:.4f} °C (Pixels: {len(all_val):,})")
