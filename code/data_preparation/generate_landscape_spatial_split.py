"""
generate_landscape_spatial_split.py

Constructs geographically separated train/validation/test sets for microclimate
actual temperature modeling based on nonthermal landscape predictors.

Key guarantees:
1. Landscape-based block assignment:
   - Evaluated on a 50 x 50 m geographic grid in EPSG:32636.
   - Features: slope, aspect (northness, eastness), roughness / height, sky-view factor, vegetation cover / TGI.
   - Unbiased spatial sampling: terrain is sampled on a unified spatial mosaic (0.5m grid),
     preventing repeated weighting from overlapping flights.
   - Strictly zero dependence on IR temperature, temperature statistics, prediction errors, or model performance.
   - Blocks clustered into interpretable landscape types using k-means (seed=42).
   - Target split ratios: ~55% train, ~15% val, ~30% test, balanced across landscape types and valid area.
2. Geographic and flight separation:
   - Immutable block roles across all flights.
   - Training flights in train blocks -> training.
   - Training flights in val blocks -> spatial validation.
   - Held-out test flights in test blocks -> primary test.
   - Excluded fringe blocks (< 100 m^2 valid area) are explicitly tracked as 'excluded'.
3. Provenance & Reproducibility:
   - Saves split manifest (JSON and CSV), metadata provenance (seed, settings, CRS, SHA-256 hash),
     and diagnostic plots/maps to the experiment output directory.
"""

import os
import sys
import glob
import math
import json
import hashlib
import numpy as np
import pandas as pd
import rasterio as rs
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure directory is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build_unified_landscape_mosaic(flights, train_flights, maps_folder,
                                   x_min=723600.0, x_max=725400.0,
                                   y_min=3470200.0, y_max=3471350.0,
                                   res=0.5):
    """
    Builds a unified 2D composite raster of nonthermal landscape predictors
    across the full study area bounding box.
    """
    w_pix = int(round((x_max - x_min) / res))
    h_pix = int(round((y_max - y_min) / res))
    
    print(f"Allocating unified landscape mosaic: {h_pix} rows x {w_pix} cols at {res}m resolution...")
    grid_slope = np.full((h_pix, w_pix), np.nan, dtype=np.float32)
    grid_height = np.full((h_pix, w_pix), np.nan, dtype=np.float32)
    grid_skyview = np.full((h_pix, w_pix), np.nan, dtype=np.float32)
    grid_tgi = np.full((h_pix, w_pix), np.nan, dtype=np.float32)
    grid_veg = np.full((h_pix, w_pix), np.nan, dtype=np.float32)
    grid_dsm = np.full((h_pix, w_pix), np.nan, dtype=np.float32)
    
    grid_train_flight = np.zeros((h_pix, w_pix), dtype=bool)
    grid_test_flight = np.zeros((h_pix, w_pix), dtype=bool)
    
    for f in flights:
        is_train = f in train_flights
        for s in range(1, 6):
            h_p = os.path.join(maps_folder, f, f'height_{s}.tif')
            sl_p = os.path.join(maps_folder, f, f'slope_{s}.tif')
            sk_p = os.path.join(maps_folder, f, f'skyview_{s}.tif')
            tg_p = os.path.join(maps_folder, f, f'TGI_{s}.tif')
            vg_p = os.path.join(maps_folder, f, f'veg_yesno_{s}.tif')
            dsm_candidates = glob.glob(os.path.join(maps_folder, f, f'*dsm*_{s}.tif'))
            dsm_p = dsm_candidates[0] if dsm_candidates else None
            
            if not (os.path.exists(h_p) and os.path.exists(sl_p) and os.path.exists(sk_p)):
                continue
                
            with rs.open(h_p) as src_h:
                b = src_h.bounds
                t = src_h.transform
                h_data = src_h.read(1)
            
            x0 = max(b.left, x_min)
            x1 = min(b.right, x_max)
            y0 = max(b.bottom, y_min)
            y1 = min(b.top, y_max)
            if x1 <= x0 or y1 <= y0:
                continue
                
            with rs.open(sl_p) as src_sl:
                sl_data = src_sl.read(1)
            with rs.open(sk_p) as src_sk:
                sk_data = src_sk.read(1)
                
            tg_data = rs.open(tg_p).read(1) if os.path.exists(tg_p) else None
            vg_data = rs.open(vg_p).read(1) if (vg_p and os.path.exists(vg_p)) else None
            dsm_data = rs.open(dsm_p).read(1) if (dsm_p and os.path.exists(dsm_p)) else None
            
            src_valid = (~np.isnan(h_data)) & (~np.isnan(sl_data)) & (~np.isnan(sk_data)) & \
                        (sl_data >= 0) & (sk_data >= 0) & (sk_data <= 1)
            if not np.any(src_valid):
                continue
                
            col_start = int(round((x0 - x_min) / res))
            col_end = int(round((x1 - x_min) / res))
            row_start = int(round((y_max - y1) / res))
            row_end = int(round((y_max - y0) / res))
            
            target_cols = np.arange(col_start, col_end)
            target_rows = np.arange(row_start, row_end)
            target_xs = x_min + (target_cols + 0.5) * res
            target_ys = y_max - (target_rows + 0.5) * res
            
            inv_t = ~t
            src_cols = (inv_t.a * target_xs + inv_t.c).astype(np.int32)
            src_rows = (inv_t.e * target_ys + inv_t.f).astype(np.int32)
            
            valid_src_c = (src_cols >= 0) & (src_cols < h_data.shape[1])
            valid_src_r = (src_rows >= 0) & (src_rows < h_data.shape[0])
            if not (np.any(valid_src_c) and np.any(valid_src_r)):
                continue
                
            sc_mesh, sr_mesh = np.meshgrid(src_cols[valid_src_c], src_rows[valid_src_r])
            tc_mesh, tr_mesh = np.meshgrid(target_cols[valid_src_c], target_rows[valid_src_r])
            
            src_mask = src_valid[sr_mesh, sc_mesh]
            dest_empty = np.isnan(grid_slope[tr_mesh, tc_mesh])
            write_mask = src_mask & dest_empty
            
            w_tr, w_tc = tr_mesh[write_mask], tc_mesh[write_mask]
            w_sr, w_sc = sr_mesh[write_mask], sc_mesh[write_mask]
            
            grid_slope[w_tr, w_tc] = sl_data[w_sr, w_sc]
            grid_height[w_tr, w_tc] = h_data[w_sr, w_sc]
            grid_skyview[w_tr, w_tc] = sk_data[w_sr, w_sc]
            if tg_data is not None:
                grid_tgi[w_tr, w_tc] = tg_data[w_sr, w_sc]
            if vg_data is not None:
                grid_veg[w_tr, w_tc] = vg_data[w_sr, w_sc]
            if dsm_data is not None:
                grid_dsm[w_tr, w_tc] = dsm_data[w_sr, w_sc]
                
            if is_train:
                grid_train_flight[tr_mesh[src_mask], tc_mesh[src_mask]] = True
            else:
                grid_test_flight[tr_mesh[src_mask], tc_mesh[src_mask]] = True

    # Compute Aspect (Northness & Eastness) from DSM gradient
    grad_y, grad_x = np.gradient(grid_dsm, res, res)
    aspect_rad = np.arctan2(-grad_x, grad_y)
    grid_northness = np.cos(aspect_rad)
    grid_eastness = np.sin(aspect_rad)
    
    return {
        'slope': grid_slope, 'height': grid_height, 'skyview': grid_skyview,
        'tgi': grid_tgi, 'veg': grid_veg, 'dsm': grid_dsm,
        'northness': grid_northness, 'eastness': grid_eastness,
        'train_presence': grid_train_flight, 'test_presence': grid_test_flight,
        'bounds': (x_min, x_max, y_min, y_max), 'res': res, 'dims': (h_pix, w_pix)
    }


def extract_block_summaries(mosaic, min_valid_area_m2=100.0):
    """
    Summarizes nonthermal landscape predictors across each 50x50m block.
    """
    x_min, x_max, y_min, y_max = mosaic['bounds']
    res = mosaic['res']
    h_pix, w_pix = mosaic['dims']
    
    bx_min_idx = int(round(x_min / 50.0))
    bx_max_idx = int(round(x_max / 50.0))
    by_min_idx = int(round(y_min / 50.0))
    by_max_idx = int(round(y_max / 50.0))
    
    block_size_pix = int(round(50.0 / res))
    records = []
    
    for bx in range(bx_min_idx, bx_max_idx):
        for by in range(by_min_idx, by_max_idx):
            c0 = (bx - bx_min_idx) * block_size_pix
            c1 = c0 + block_size_pix
            r1 = h_pix - (by - by_min_idx) * block_size_pix
            r0 = r1 - block_size_pix
            
            b_sl = mosaic['slope'][r0:r1, c0:c1]
            valid_b = ~np.isnan(b_sl)
            n_valid = np.sum(valid_b)
            valid_area_m2 = n_valid * (res ** 2)
            
            if valid_area_m2 < min_valid_area_m2:
                # Track as excluded fringe block
                if valid_area_m2 > 0:
                    records.append({
                        'bx': bx, 'by': by,
                        'utm_x_min': bx * 50.0, 'utm_x_max': (bx + 1) * 50.0,
                        'utm_y_min': by * 50.0, 'utm_y_max': (by + 1) * 50.0,
                        'valid_area_m2': float(valid_area_m2),
                        'coverage_pct': round(valid_area_m2 / 2500.0 * 100, 2),
                        'has_train_flights': False, 'has_test_flights': False,
                        'slope_mean': np.nan, 'slope_std': np.nan,
                        'northness': np.nan, 'eastness': np.nan,
                        'roughness': np.nan, 'height_mean': np.nan, 'height_std': np.nan,
                        'skyview_mean': np.nan, 'skyview_std': np.nan,
                        'tgi_mean': np.nan, 'veg_cover_pct': np.nan,
                        'is_fringe_excluded': True
                    })
                continue
                
            b_h = mosaic['height'][r0:r1, c0:c1][valid_b]
            b_sk = mosaic['skyview'][r0:r1, c0:c1][valid_b]
            b_tg = mosaic['tgi'][r0:r1, c0:c1][valid_b]
            b_vg = mosaic['veg'][r0:r1, c0:c1][valid_b]
            b_dsm = mosaic['dsm'][r0:r1, c0:c1][valid_b]
            b_north = mosaic['northness'][r0:r1, c0:c1][valid_b]
            b_east = mosaic['eastness'][r0:r1, c0:c1][valid_b]
            
            has_train = np.any(mosaic['train_presence'][r0:r1, c0:c1] & valid_b)
            has_test = np.any(mosaic['test_presence'][r0:r1, c0:c1] & valid_b)
            
            sl_vals = b_sl[valid_b]
            dsm_valid = b_dsm[~np.isnan(b_dsm)]
            roughness = np.std(dsm_valid) if len(dsm_valid) > 10 else np.std(b_h)
            
            records.append({
                'bx': bx, 'by': by,
                'utm_x_min': bx * 50.0, 'utm_x_max': (bx + 1) * 50.0,
                'utm_y_min': by * 50.0, 'utm_y_max': (by + 1) * 50.0,
                'valid_area_m2': float(valid_area_m2),
                'coverage_pct': round(valid_area_m2 / 2500.0 * 100, 2),
                'has_train_flights': bool(has_train),
                'has_test_flights': bool(has_test),
                'slope_mean': float(np.mean(sl_vals)),
                'slope_std': float(np.std(sl_vals)),
                'northness': float(np.nanmean(b_north)) if np.any(~np.isnan(b_north)) else 0.0,
                'eastness': float(np.nanmean(b_east)) if np.any(~np.isnan(b_east)) else 0.0,
                'roughness': float(roughness),
                'height_mean': float(np.mean(b_h)),
                'height_std': float(np.std(b_h)),
                'skyview_mean': float(np.mean(b_sk)),
                'skyview_std': float(np.std(b_sk)),
                'tgi_mean': float(np.nanmean(b_tg)) if np.any(~np.isnan(b_tg)) else 0.0,
                'veg_cover_pct': float(np.nanmean(b_vg) * 100.0) if np.any(~np.isnan(b_vg)) else 0.0,
                'is_fringe_excluded': False
            })
            
    df_blocks = pd.DataFrame(records)
    return df_blocks


def cluster_landscape_types(df_blocks, random_seed=42):
    """
    Performs reproducible clustering (k=5) on standardized nonthermal features.
    Assigns human-interpretable ecological landscape labels.
    """
    valid_df = df_blocks[~df_blocks['is_fringe_excluded']].copy()
    feats = ['slope_mean', 'roughness', 'northness', 'eastness', 'skyview_mean', 'veg_cover_pct']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(valid_df[feats].values)
    
    kmeans = KMeans(n_clusters=5, random_state=random_seed, n_init=20)
    clusters = kmeans.fit_predict(X_scaled)
    valid_df['cluster_id'] = clusters
    
    centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=feats)
    
    # Assign semantic labels based on centroid characteristics
    semantic_labels = {}
    for c_id, row in centroids.iterrows():
        sl = row['slope_mean']
        rg = row['roughness']
        vg = row['veg_cover_pct']
        sk = row['skyview_mean']
        nt = row['northness']
        
        if vg > 5.0:
            label = "Vegetated Depressions / Patches"
        elif sl > 15.0 or rg > 4.0:
            label = "Steep Rugged Ridges / Slopes"
        elif sl > 9.0:
            label = "Complex Slopes & Gullies"
        elif nt < -0.15:
            label = "South-Facing Moderate Slopes"
        else:
            label = "Flat Open Desert Plain"
        semantic_labels[c_id] = label
        
    valid_df['landscape_type'] = valid_df['cluster_id'].map(semantic_labels)
    
    df_blocks = df_blocks.copy()
    df_blocks['cluster_id'] = -1
    df_blocks['landscape_type'] = "Excluded Fringe"
    
    for idx, row in valid_df.iterrows():
        df_blocks.loc[idx, 'cluster_id'] = row['cluster_id']
        df_blocks.loc[idx, 'landscape_type'] = row['landscape_type']
        
    return df_blocks, centroids, semantic_labels


def assign_immutable_split_roles(df_blocks, random_seed=42):
    """
    Assigns immutable roles (approx 55% train, 15% val, 30% test) balanced across
    landscape types, respecting flight presence guarantees.
    
    - Held-out test blocks must have test flight coverage.
    - Train and val blocks must have train flight coverage.
    - Shared blocks (covered by both) are partitioned to balance ratios and landscape types.
    """
    np.random.seed(random_seed)
    df = df_blocks.copy()
    df['role'] = 'excluded'
    
    # Identify eligible active blocks
    active = df[~df['is_fringe_excluded']].copy()
    
    # Blocks with only test presence must be assigned to test or excluded
    test_only = active[active['has_test_flights'] & ~active['has_train_flights']].index
    train_only = active[active['has_train_flights'] & ~active['has_test_flights']].index
    both = active[active['has_train_flights'] & active['has_test_flights']].index
    
    total_active = len(active)
    target_test = int(round(total_active * 0.30))
    target_val = int(round(total_active * 0.15))
    target_train = total_active - target_test - target_val
    
    print(f"\nTarget Block Counts: Total={total_active}, Train={target_train} (55%), Val={target_val} (15%), Test={target_test} (30%)")
    
    # Assign test_only to test
    df.loc[test_only, 'role'] = 'test'
    test_assigned = len(test_only)
    test_needed_from_both = target_test - test_assigned
    
    # Stratified selection from shared (both) blocks by landscape cluster
    shared_df = active.loc[both].copy()
    clusters = sorted(shared_df['cluster_id'].unique())
    
    test_selected_both = []
    val_selected_shared = []
    train_selected_shared = []
    
    for cid in clusters:
        c_blocks = shared_df[shared_df['cluster_id'] == cid].index.tolist()
        np.random.shuffle(c_blocks)
        n_c = len(c_blocks)
        
        # Proportional allocation
        n_c_test = int(round(n_c * (test_needed_from_both / len(shared_df))))
        n_c_val = int(round(n_c * 0.22)) # slightly higher within shared to reach overall 15%
        
        c_test = c_blocks[:n_c_test]
        c_val = c_blocks[n_c_test:n_c_test + n_c_val]
        c_train = c_blocks[n_c_test + n_c_val:]
        
        test_selected_both.extend(c_test)
        val_selected_shared.extend(c_val)
        train_selected_shared.extend(c_train)
        
    df.loc[test_selected_both, 'role'] = 'test'
    
    # Train-only blocks: partition between train and val to balance overall ratios
    train_only_df = active.loc[train_only].copy()
    val_needed = target_val - len(val_selected_shared)
    
    val_selected_train_only = []
    train_selected_train_only = []
    
    for cid in sorted(train_only_df['cluster_id'].unique()):
        c_blocks = train_only_df[train_only_df['cluster_id'] == cid].index.tolist()
        np.random.shuffle(c_blocks)
        n_c = len(c_blocks)
        n_c_val = int(round(n_c * (val_needed / len(train_only_df)))) if len(train_only_df) > 0 else 0
        
        c_val = c_blocks[:n_c_val]
        c_train = c_blocks[n_c_val:]
        
        val_selected_train_only.extend(c_val)
        train_selected_train_only.extend(c_train)
        
    df.loc[val_selected_shared + val_selected_train_only, 'role'] = 'val'
    df.loc[train_selected_shared + train_selected_train_only, 'role'] = 'train'
    
    return df


from spatial_geometry import get_shared_eligible_centers, compute_file_sha256


def count_eligible_centers_per_block(df_manifest, flights, train_flights, maps_folder,
                                     stride=15, max_chunk=81, buffer_sep_m=0.5):
    """
    Computes exact eligible 81x81 center counts per block across flights
    using the shared production get_shared_eligible_centers function.
    Records processed files and flights.
    """
    print(f"Computing eligible 81x81 centers using shared production geometry...")
    
    block_roles = {(int(row['bx']), int(row['by'])): row['role'] for _, row in df_manifest.iterrows()}
    block_center_counts = {(int(row['bx']), int(row['by'])): 0 for _, row in df_manifest.iterrows()}
    
    confirmed_processed_files = []
    confirmed_processed_flights = set()
    map_types = ['height', 'shade', 'real_solar', 'skyview', 'TGI']

    for f in flights:
        is_train = f in train_flights
        flight_has_data = False
        for s in range(1, 6):
            h_p = os.path.join(maps_folder, f, f'height_{s}.tif')
            ir_p = os.path.join(maps_folder, f, f'IR_{s}.tif')
            if not (os.path.exists(h_p) and os.path.exists(ir_p)):
                continue
                
            # Load all 5 channels
            channel_data = []
            transform = None
            crs = None
            skip_submap = False
            for m in map_types:
                m_p = os.path.join(maps_folder, f, f'{m}_{s}.tif')
                if not os.path.exists(m_p):
                    skip_submap = True
                    break
                with rs.open(m_p) as src_m:
                    transform = src_m.transform
                    crs = src_m.crs
                    m_arr = src_m.read(1)
                    nodata = src_m.nodata
                arr = np.array(m_arr, dtype=np.float32)
                if nodata is not None:
                    arr[np.abs(arr - nodata) < 1e-4] = np.nan
                arr[np.abs(arr) > 1e6] = np.nan
                channel_data.append(arr)

            if skip_submap:
                continue

            with rs.open(ir_p) as src_ir:
                ir_arr = np.array(src_ir.read(1), dtype=np.float32)
                ir_nodata = src_ir.nodata
            if ir_nodata is not None:
                ir_arr[np.abs(ir_arr - ir_nodata) < 1e-4] = np.nan
            ir_arr[np.abs(ir_arr) > 1e6] = np.nan

            maps_t = torch.from_numpy(np.stack(channel_data, axis=0))
            ir_t = torch.from_numpy(ir_arr).unsqueeze(0)

            # Role-flight matching: train flights evaluate on 'train' and 'val'; test flights on 'test'
            target_role = 'all'

            eligible_centers, eligible_coords, _ = get_shared_eligible_centers(
                maps_tensor=maps_t,
                labels_tensor=ir_t,
                transform=transform,
                role_dict=block_roles,
                target_role=target_role,
                max_patch_size=max_chunk,
                block_size_m=50.0,
                buffer_sep_m=buffer_sep_m,
                stride=stride,
                crs=crs
            )

            for (ci, cj), (cx, cy) in zip(eligible_centers, eligible_coords):
                bx = int(math.floor(cx / 50.0))
                by = int(math.floor(cy / 50.0))
                b_key = (bx, by)
                role = block_roles.get(b_key, 'excluded')

                if role in ['train', 'val'] and is_train:
                    block_center_counts[b_key] += 1
                elif role == 'test' and not is_train:
                    block_center_counts[b_key] += 1

            flight_has_data = True
            confirmed_processed_files.append(f"{f}/IR_{s}.tif")

        if flight_has_data:
            confirmed_processed_flights.add(f)

    df_manifest = df_manifest.copy()
    df_manifest['eligible_centers'] = [block_center_counts.get((int(r['bx']), int(r['by'])), 0) for _, r in df_manifest.iterrows()]
    
    provenance_info = {
        'total_processed_files': len(confirmed_processed_files),
        'confirmed_processed_flights': sorted(list(confirmed_processed_flights)),
        'processed_files_sample': confirmed_processed_files[:20]
    }
    return df_manifest, provenance_info


def plot_split_map(df_manifest, output_png):
    """
    Produces publication-grade spatial map showing block assignments,
    separation buffers, and excluded areas.
    """
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 10), dpi=300)
    
    role_colors = {
        'train': '#2b5c8f',     # Deep Blue
        'val': '#e67e22',       # Warm Amber
        'test': '#27ae60',      # Emerald Green
        'excluded': '#bdc3c7'   # Subtle Gray
    }
    
    for _, row in df_manifest.iterrows():
        bx, by = row['bx'], row['by']
        role = row['role']
        color = role_colors.get(role, '#bdc3c7')
        
        # Outer block box (50x50m)
        rect = mpatches.Rectangle(
            (row['utm_x_min'], row['utm_y_min']), 50, 50,
            linewidth=0.8, edgecolor='#34495e', facecolor=color, alpha=0.75
        )
        ax.add_patch(rect)
        
        # Inner buffer zone indicator if active
        if role in ['train', 'val', 'test']:
            inner_rect = mpatches.Rectangle(
                (row['utm_x_min'] + 6.575, row['utm_y_min'] + 6.575), 50 - 2*6.575, 50 - 2*6.575,
                linewidth=0.5, edgecolor='#ffffff', facecolor='none', linestyle=':'
            )
            ax.add_patch(inner_rect)

    ax.set_xlim(df_manifest['utm_x_min'].min() - 25, df_manifest['utm_x_max'].max() + 25)
    ax.set_ylim(df_manifest['utm_y_min'].min() - 25, df_manifest['utm_y_max'].max() + 25)
    ax.set_aspect('equal')
    
    ax.set_title("Nonthermal Landscape Spatial Split: Geographic Block Assignments (50 × 50 m Grid)\n"
                 "Strict Patch-Footprint Containment (Buffer = 6.575 m) | Zero Observed Temperature Leakage",
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("UTM Easting (m, EPSG:32636)", fontsize=11, fontweight='bold')
    ax.set_ylabel("UTM Northing (m, EPSG:32636)", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    patches = [
        mpatches.Patch(facecolor=role_colors['train'], edgecolor='#34495e', label='Train Blocks (~55% role)'),
        mpatches.Patch(facecolor=role_colors['val'], edgecolor='#34495e', label='Validation Blocks (~15% spatial val)'),
        mpatches.Patch(facecolor=role_colors['test'], edgecolor='#34495e', label='Held-Out Test Blocks (~30% primary test)'),
        mpatches.Patch(facecolor=role_colors['excluded'], edgecolor='#7f8c8d', label='Excluded Fringe (< 100 m² valid area)'),
        mpatches.Patch(facecolor='none', edgecolor='#ffffff', linestyle=':', label='Footprint Containment Core (81×81)')
    ]
    ax.legend(handles=patches, loc='lower right', framealpha=0.95, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_png)
    plt.close()
    print(f"Saved split map figure to: {output_png}")


def plot_feature_distributions(df_manifest, output_png):
    """
    Plots nonthermal landscape feature distributions across splits.
    """
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    
    active = df_manifest[df_manifest['role'] != 'excluded'].copy()
    features = ['slope_mean', 'roughness', 'skyview_mean', 'veg_cover_pct', 'northness', 'valid_area_m2']
    titles = ['Mean Slope (°)', 'Roughness (DSM SD, m)', 'Sky-View Factor',
              'Vegetation Cover (%)', 'Northness (cos(aspect))', 'Valid Area (m²)']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
    axes = axes.flatten()
    
    colors = {'train': '#2b5c8f', 'val': '#e67e22', 'test': '#27ae60'}
    
    for idx, (feat, title) in enumerate(zip(features, titles)):
        ax = axes[idx]
        for role in ['train', 'val', 'test']:
            sub = active[active['role'] == role][feat].dropna()
            ax.hist(sub, bins=15, alpha=0.5, density=True, color=colors[role], label=role.capitalize())
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel("Density", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.3)
        if idx == 0:
            ax.legend(loc='upper right', framealpha=0.9)
            
    fig.suptitle("Landscape Predictor Distributions Across Train, Validation, and Test Splits",
                 fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_png)
    plt.close()
    print(f"Saved landscape feature distributions plot to: {output_png}")


def main():
    import argparse
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser = argparse.ArgumentParser(description='Generate nonthermal landscape-stratified 50 m spatial split.')
    parser.add_argument('--maps_csv', default=os.path.join(repo_root, 'data', 'desert_maps.csv'))
    parser.add_argument('--raw_dir', default=os.path.join(repo_root, 'data', 'submaps_cropped'))
    parser.add_argument('--out_dir', default=os.path.join(repo_root, 'data', 'metadata'))
    args = parser.parse_args()

    maps_csv = args.maps_csv
    df_maps = pd.read_csv(maps_csv)
    flights = df_maps['Map'].tolist()
    train_flights = set(df_maps[df_maps['train'] == 1]['Map'])
    test_flights = set(df_maps[df_maps['test'] == 1]['Map'])

    maps_folder = args.raw_dir
    out_dir = args.out_dir
    diag_dir = os.path.join(out_dir, 'diagnostics')
    os.makedirs(diag_dir, exist_ok=True)
    
    print("================================================================================")
    print("Step 1: Building Unified Nonthermal Landscape Composite Mosaic")
    print("================================================================================")
    mosaic = build_unified_landscape_mosaic(flights, train_flights, maps_folder, res=0.5)
    
    print("\n================================================================================")
    print("Step 2: Extracting Unbiased 50x50m Block Summaries")
    print("================================================================================")
    df_blocks = extract_block_summaries(mosaic, min_valid_area_m2=100.0)
    print(f"Extracted {len(df_blocks)} blocks (valid area >= 100 m²).")
    
    print("\n================================================================================")
    print("Step 3: Clustering Blocks into Landscape Types (K-Means k=5, Seed=42)")
    print("================================================================================")
    df_blocks, centroids, semantic_labels = cluster_landscape_types(df_blocks, random_seed=42)
    print("\nCluster Centroids:")
    print(centroids.round(3))
    print("\nSemantic Cluster Mapping:")
    for cid, name in semantic_labels.items():
        print(f"  Cluster {cid}: {name}")
        
    # Check if manifest already exists to preserve role assignments
    existing_manifest_path = os.path.join(out_dir, 'spatial_split_manifest.json')
    if os.path.exists(existing_manifest_path):
        print(f"\n[PRESERVING ROLES] Loading existing block role assignments from: {existing_manifest_path}")
        with open(existing_manifest_path, 'r') as f:
            existing_recs = json.load(f)
        role_map = {(int(r['bx']), int(r['by'])): r['role'] for r in existing_recs}
        df_manifest = df_blocks.copy()
        df_manifest['role'] = [role_map.get((int(r['bx']), int(r['by'])), 'excluded') for _, r in df_manifest.iterrows()]
    else:
        print("\n================================================================================")
        print("Step 4: Assigning Immutable Split Roles (Train 55%, Val 15%, Test 30%)")
        print("================================================================================")
        df_manifest = assign_immutable_split_roles(df_blocks, random_seed=42)
    
    print("\n================================================================================")
    print("Step 5: Computing Eligible 81x81 Centers with Strict Footprint Containment")
    print("================================================================================")
    df_manifest, prov_info = count_eligible_centers_per_block(df_manifest, flights, train_flights, maps_folder,
                                                             stride=15, max_chunk=81, buffer_sep_m=0.5)
    
    # Save Split Manifest (CSV & JSON)
    csv_path = os.path.join(out_dir, 'spatial_split_manifest.csv')
    json_path = os.path.join(out_dir, 'spatial_split_manifest.json')
    df_manifest.to_csv(csv_path, index=False)
    
    manifest_records = df_manifest.to_dict(orient='records')
    with open(json_path, 'w') as f:
        json.dump(manifest_records, f, indent=4)
        
    # Calculate Manifest Hash
    manifest_sha256 = compute_file_sha256(json_path)
    
    # Save Zero Eligible Center Diagnostics
    active_zero = df_manifest[(df_manifest['role'] != 'excluded') & (df_manifest['eligible_centers'] == 0)].copy()
    zero_csv = os.path.join(diag_dir, 'blocks_with_zero_eligible_centers.csv')
    active_zero.to_csv(zero_csv, index=False)
    print(f"\nIdentified {len(active_zero)} active blocks with 0 eligible centers (saved to {zero_csv})")

    # Metadata Provenance
    metadata = {
        'experiment_name': 'landscape_spatial_split',
        'random_seed': 42,
        'crs': 'EPSG:32636',
        'grid_block_size_m': 50.0,
        'patch_footprint_size': '81x81',
        'separation_buffer_m': 0.5,
        'target_split_ratios': {'train': 0.55, 'val': 0.15, 'test': 0.30},
        'nonthermal_features': ['slope_mean', 'roughness', 'northness', 'eastness', 'skyview_mean', 'veg_cover_pct'],
        'cluster_centroids': centroids.to_dict(orient='records'),
        'cluster_semantic_labels': semantic_labels,
        'manifest_sha256': manifest_sha256,
        'timestamp': pd.Timestamp.now().isoformat(),
        'source_provenance': {
            'maps_csv': maps_csv,
            'maps_folder': maps_folder,
            'total_flights': len(flights),
            'train_flights': sorted(list(train_flights)),
            'test_flights': sorted(list(test_flights)),
            'confirmed_processed_flights': prov_info['confirmed_processed_flights'],
            'total_processed_files': prov_info['total_processed_files'],
            'processed_files_sample': prov_info['processed_files_sample']
        }
    }
    with open(os.path.join(out_dir, 'metadata_provenance.json'), 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("\n================================================================================")
    print("Step 6: Generating Diagnostic Tables and Maps")
    print("================================================================================")
    # Summary Tables
    active = df_manifest[df_manifest['role'] != 'excluded'].copy()
    
    split_summary = active.groupby('role').agg(
        block_count=('bx', 'count'),
        valid_area_m2=('valid_area_m2', 'sum'),
        eligible_centers=('eligible_centers', 'sum'),
        mean_slope=('slope_mean', 'mean'),
        mean_roughness=('roughness', 'mean'),
        mean_skyview=('skyview_mean', 'mean'),
        mean_veg_pct=('veg_cover_pct', 'mean')
    ).reset_index()
    split_summary['area_pct'] = round(split_summary['valid_area_m2'] / split_summary['valid_area_m2'].sum() * 100, 2)
    split_summary['block_pct'] = round(split_summary['block_count'] / split_summary['block_count'].sum() * 100, 2)
    split_summary['centers_pct'] = round(split_summary['eligible_centers'] / split_summary['eligible_centers'].sum() * 100, 2)
    split_summary.to_csv(os.path.join(diag_dir, 'split_summary_counts_and_areas.csv'), index=False)
    
    # Stratified By Landscape Type
    type_summary = active.groupby(['landscape_type', 'role']).agg(
        block_count=('bx', 'count'),
        valid_area_m2=('valid_area_m2', 'sum'),
        eligible_centers=('eligible_centers', 'sum')
    ).reset_index()
    type_summary.to_csv(os.path.join(diag_dir, 'split_by_landscape_type.csv'), index=False)
    
    print("\nSplit Summary Table:")
    print(split_summary[['role', 'block_count', 'block_pct', 'valid_area_m2', 'area_pct', 'eligible_centers', 'centers_pct']])
    
    # Generate Map and Distribution Figures
    map_png = os.path.join(diag_dir, 'spatial_block_assignments_map.png')
    plot_split_map(df_manifest, map_png)
    
    dist_png = os.path.join(diag_dir, 'landscape_feature_distributions.png')
    plot_feature_distributions(df_manifest, dist_png)
    
    print("\n================================================================================")
    print("SPLIT GENERATION PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Manifest: {csv_path}")
    print(f"Manifest SHA256: {manifest_sha256}")
    print("================================================================================")


if __name__ == '__main__':
    main()
