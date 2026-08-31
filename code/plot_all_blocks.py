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

os.makedirs('Figures/Blocks', exist_ok=True)
maps_dir = '/data/idan/complete_subimages_cropped'

csv_path = 'data/desert_maps.csv'
df_maps = pd.read_csv(csv_path)

active_maps = df_maps[(df_maps['train'] == 1) | (df_maps['test'] == 1)]
target_flights = active_maps['Map'].tolist()

flights = [d for d in os.listdir(maps_dir) if os.path.isdir(os.path.join(maps_dir, d))]
flights.sort()
flights = [f for f in flights if f in target_flights]

block_size_m = 50
buffer_size_m = 6

for flight in flights:
    flight_dir = os.path.join('Figures/Blocks', flight)
    os.makedirs(flight_dir, exist_ok=True)
    
    for submap_i in range(1, 6):
        # We need the transform from the IR map as the ground truth projection base
        map_path = os.path.join(maps_dir, flight, f'IR_{submap_i}.tif')
        if not os.path.exists(map_path):
            continue
            
        try:
            with rasterio.open(map_path) as src:
                transform = src.transform
                height, width = src.height, src.width
        except Exception as e:
            print(f"Failed to read {map_path}: {e}")
            continue
            
        rgb_paths = glob(os.path.join(maps_dir, flight, f'*mosaic*_{submap_i}.tif'))
        if not rgb_paths:
            rgb_paths = [map_path] # fallback to IR
            
        try:
            with rasterio.open(rgb_paths[0]) as src:
                if src.count >= 3:
                    r = src.read(1).astype(float)
                    g = src.read(2).astype(float)
                    b = src.read(3).astype(float)
                    image = np.dstack((r, g, b))
                    p99 = np.percentile(image, 99)
                    if p99 > 0: image = image / p99
                    image = np.clip(image, 0, 1)
                    is_rgb = True
                else:
                    image = src.read(1)
                    image[abs(image) > 1e6] = np.nan
                    is_rgb = False
        except Exception as e:
            print(f"Failed to read RGB {rgb_paths[0]}: {e}")
            continue
            
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if is_rgb:
            ax.imshow(image)
        else:
            ax.imshow(image, cmap='gray')
            
        # Draw the blocks
        for i in range(0, height, int(abs(block_size_m / transform.e))):
            for j in range(0, width, int(abs(block_size_m / transform.a))):
                x, y = transform * (j, i)
                block_x = math.floor(x / block_size_m)
                block_y = math.floor(y / block_size_m)
                
                b_hash = int(hashlib.md5(f"{block_x}_{block_y}".encode()).hexdigest(), 16) % 100
                
                if b_hash < 15:
                    color, label = 'red', 'Test'
                elif b_hash < 30:
                    color, label = 'orange', 'Val'
                else:
                    color, label = 'blue', 'Train'
                    
                bw = int(abs(block_size_m / transform.a))
                bh = int(abs(block_size_m / transform.e))
                
                buf_w = int(abs(buffer_size_m / transform.a))
                buf_h = int(abs(buffer_size_m / transform.e))
                
                rect = patches.Rectangle((j, i), bw, bh, linewidth=1, edgecolor='black', facecolor='none', alpha=0.8)
                ax.add_patch(rect)
                
                valid_w = max(0, bw - 2 * buf_w)
                valid_h = max(0, bh - 2 * buf_h)
                
                if valid_w > 0 and valid_h > 0:
                    inner = patches.Rectangle((j + buf_w, i + buf_h), valid_w, valid_h, linewidth=0, facecolor=color, alpha=0.3)
                    ax.add_patch(inner)
                    if j + buf_w < width and i + buf_h < height:
                        ax.text(j + buf_w + valid_w/2, i + buf_h + valid_h/2, label, color='white', 
                                fontsize=8, ha='center', va='center', weight='bold',
                                path_effects=[path_effects.withStroke(linewidth=2, foreground='black')])

        ax.set_title(f'Spatial Blocks - {flight} (Submap {submap_i})\nBlock Size: {block_size_m}m, Buffer: {buffer_size_m}m', fontsize=14)
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.axis('off')
        plt.tight_layout()
        
        out_path = os.path.join(flight_dir, f'submap_{submap_i}_blocks.png')
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"Generated {out_path}")
