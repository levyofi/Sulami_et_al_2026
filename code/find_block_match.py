import os
import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as path_effects
import numpy as np
import hashlib
import math
from glob import glob
import pandas as pd

maps_dir = '/data/idan/complete_subimages_cropped'
df = pd.read_csv('data/desert_maps.csv')
active_flights = df[(df['train']==1)|(df['test']==1)]['Map'].tolist()

src_flight = 'Zeelim_7.11.19_1030'
src_submap = '3'
src_path = os.path.join(maps_dir, src_flight, f'IR_{src_submap}.tif')

with rasterio.open(src_path) as src:
    trans1 = src.transform
    h1, w1 = src.height, src.width

block_size_m = 50
cx, cy = trans1 * (w1 // 2, h1 // 2)

bx_target, by_target = None, None

# Find the nearest train block to the center
min_dist = float('inf')
for i in range(0, h1, int(abs(block_size_m / trans1.e))):
    for j in range(0, w1, int(abs(block_size_m / trans1.a))):
        x, y = trans1 * (j, i)
        block_x = math.floor(x / block_size_m)
        block_y = math.floor(y / block_size_m)
        b_hash = int(hashlib.md5(f"{block_x}_{block_y}".encode()).hexdigest(), 16) % 100
        
        if b_hash >= 30: # Train
            dist = (x - cx)**2 + (y - cy)**2
            if dist < min_dist:
                min_dist = dist
                bx_target = block_x
                by_target = block_y

print(f"Targeting center train block: ({bx_target}, {by_target})")

matches = [] # list of (flight, submap, trans)

for f in active_flights:
    for i in range(1, 6):
        path2 = os.path.join(maps_dir, f, f'IR_{i}.tif')
        if not os.path.exists(path2): continue
        with rasterio.open(path2) as src2:
            trans = src2.transform
            w, h = src2.width, src2.height
            min_x = min(trans.c, trans.c + w * trans.a)
            max_x = max(trans.c, trans.c + w * trans.a)
            min_y = min(trans.f, trans.f + h * trans.e)
            max_y = max(trans.f, trans.f + h * trans.e)
            
            bx_real = bx_target * block_size_m + 25 
            by_real = by_target * block_size_m + 25
            
            if min_x <= bx_real <= max_x and min_y <= by_real <= max_y:
                matches.append((f, str(i), trans))
                break # Only need one submap per flight

print(f"Found {len(matches)} maps containing this exact block!")

# Limit to 12 matches for a 3x4 grid
matches = matches[:12]
n = len(matches)
cols = 4
rows = math.ceil(n / cols)

fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
if n > 1:
    axes = axes.flatten()
else:
    axes = [axes]

def get_pixel_coords(trans, bx, by):
    j1 = int((bx * block_size_m - trans.c) / trans.a)
    j2 = int(((bx+1) * block_size_m - trans.c) / trans.a)
    i1 = int((by * block_size_m - trans.f) / trans.e)
    i2 = int(((by+1) * block_size_m - trans.f) / trans.e)
    return min(j1,j2), max(j1,j2), min(i1,i2), max(i1,i2)

for idx, (flight, submap, trans) in enumerate(matches):
    ax = axes[idx]
    j_min, j_max, i_min, i_max = get_pixel_coords(trans, bx_target, by_target)
    
    rgb_paths = glob(os.path.join(maps_dir, flight, f'*mosaic*_{submap}.tif'))
    if not rgb_paths:
        rgb_paths = [os.path.join(maps_dir, flight, f'IR_{submap}.tif')]
        
    with rasterio.open(rgb_paths[0]) as src:
        if src.count >= 3:
            r = src.read(1).astype(float)
            g = src.read(2).astype(float)
            b = src.read(3).astype(float)
            img = np.dstack((r, g, b))
            p99 = np.percentile(img, 99)
            if p99 > 0: img = img / p99
            img = np.clip(img, 0, 1)
            is_rgb = True
        else:
            img = src.read(1)
            img[abs(img) > 1e6] = np.nan
            is_rgb = False
    
    pad = 50 # smaller pad for grid
    j_min_p, j_max_p = max(0, j_min-pad), min(img.shape[1], j_max+pad)
    i_min_p, i_max_p = max(0, i_min-pad), min(img.shape[0], i_max+pad)
    
    crop = img[i_min_p:i_max_p, j_min_p:j_max_p]
    
    if is_rgb:
        ax.imshow(crop)
    else:
        valid_data = crop[~np.isnan(crop)]
        if len(valid_data) > 0:
            vmin, vmax = np.percentile(valid_data, 2), np.percentile(valid_data, 98)
        else:
            vmin, vmax = 0, 1
        ax.imshow(crop, cmap='gray', vmin=vmin, vmax=vmax)
    
    j_block = j_min - j_min_p
    i_block = i_min - i_min_p
    bw = j_max - j_min
    bh = i_max - i_min
    
    color, label = 'blue', 'Train'
    
    rect = patches.Rectangle((j_block, i_block), bw, bh, linewidth=2, edgecolor=color, facecolor='none', alpha=0.9)
    ax.add_patch(rect)
    
    ax.text(j_block + bw/2, i_block + bh/2, f"{label}\n({bx_target},{by_target})", color='white', 
            fontsize=12, ha='center', va='center', weight='bold',
            path_effects=[path_effects.withStroke(linewidth=2, foreground='black')])
            
    ax.set_title(f"{flight}\n(Submap {submap})", fontsize=12)
    ax.axis('off')

# Hide unused axes
for idx in range(n, len(axes)):
    axes[idx].axis('off')

fig.suptitle(f"Train Block ({bx_target}, {by_target}) Across {n} Different Flights", fontsize=18, weight='bold')
plt.tight_layout()
os.makedirs('Figures/Blocks/Matches', exist_ok=True)
out_path = 'Figures/Blocks/Matches/train_block_multiple_matches.png'
plt.savefig(out_path, dpi=300)
plt.close()
print(f"Saved {out_path}")
