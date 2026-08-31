import pickle
import torch
import pandas as pd
import sys
import os
import hashlib
sys.path.append('code')
from MicroclimateModelAnalysis import MicroclimateModelAnalysis

sizes = [5, 9, 15, 21, 31, 47, 63, 81]

print("Size,Test_MAE,Test_RMSE,Test_N,Val_MAE,Val_RMSE,Val_N")

for s in sizes:
    ma = MicroclimateModelAnalysis('/data/idan/complete_subimages_cropped', 'data/models', None, None, s, 'cuda')
    try:
        with open(f'error_maps_model_size_{s}.pkl', 'rb') as f:
            error_maps = pickle.load(f)
    except:
        continue

    def get_masks(flight, shape):
        H, W = shape
        test_mask = torch.zeros(shape, dtype=torch.bool)
        val_mask = torch.zeros(shape, dtype=torch.bool)
        meta = ma.predicted_maps_raster_metadata.get(flight)
        if not meta:
            import rasterio as rs
            raster_path = os.path.join(ma.maps_folder, flight[:-2], f'IR_{flight[-1]}.tif')
            try:
                with rs.open(raster_path) as src:
                    meta = src.meta.copy()
                ma.predicted_maps_raster_metadata[flight] = meta
            except Exception as e:
                return test_mask, val_mask
                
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
        
        test_blocks = []
        val_blocks = []
        for b in unique_blocks:
            bx, by = b[0].item(), b[1].item()
            block_hash = int(hashlib.md5(f"{bx}_{by}".encode()).hexdigest(), 16) % 100
            if block_hash < 15:
                test_blocks.append((bx, by))
            elif 15 <= block_hash < 30:
                val_blocks.append((bx, by))
                
        dist_x = torch.min(x - block_x * block_size_m, (block_x + 1) * block_size_m - x)
        dist_y = torch.min(y - block_y * block_size_m, (block_y + 1) * block_size_m - y)
        buffer_mask = (dist_x >= buffer_size_m) & (dist_y >= buffer_size_m)
        
        t_b_mask = torch.zeros(shape, dtype=torch.bool)
        for bx, by in test_blocks:
            t_b_mask |= (block_x == bx) & (block_y == by)
            
        v_b_mask = torch.zeros(shape, dtype=torch.bool)
        for bx, by in val_blocks:
            v_b_mask |= (block_x == bx) & (block_y == by)
            
        test_mask = t_b_mask & buffer_mask
        val_mask = v_b_mask & buffer_mask
        return test_mask, val_mask

    val_errors = []
    test_errors = []

    for flight, error_map in error_maps.items():
        t_mask, v_mask = get_masks(flight, error_map.shape)
        t_mask = t_mask.to(error_map.device)
        v_mask = v_mask.to(error_map.device)
        
        t_err = error_map[t_mask]
        v_err = error_map[v_mask]
        
        if len(t_err) > 0:
            test_errors.append(t_err)
        if len(v_err) > 0:
            val_errors.append(v_err)

    if not test_errors:
        continue
        
    all_test = torch.cat(test_errors)
    all_val = torch.cat(val_errors)

    t_mae = torch.nanmean(torch.abs(all_test)).item()
    t_rmse = (torch.nanmean(all_test**2)**0.5).item()

    v_mae = torch.nanmean(torch.abs(all_val)).item()
    v_rmse = (torch.nanmean(all_val**2)**0.5).item()

    print(f"{s},{t_mae:.4f},{t_rmse:.4f},{len(all_test)},{v_mae:.4f},{v_rmse:.4f},{len(all_val)}")
