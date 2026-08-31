import os
import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as path_effects
import numpy as np
import hashlib
import math

# We will pick two maps from the same location but different dates/resolutions
map1_flight = 'Zeelim_23.9.19_0610'
map2_flight = 'Zeelim_30.1.20_0810'

maps_dir = '/data/idan/complete_subimages_cropped'

def load_and_prep_map(flight):
    map_path = os.path.join(maps_dir, flight, 'IR_1.tif')
    with rasterio.open(map_path) as src:
        image = src.read(1)
        image[abs(image) > 1e6] = np.nan
        transform = src.transform
        return image, transform

img1, trans1 = load_and_prep_map(map1_flight)
img2, trans2 = load_and_prep_map(map2_flight)

block_size_m = 50
buffer_size_m = 6

fig, axes = plt.subplots(1, 2, figsize=(18, 9))

def draw_blocks_on_ax(ax, image, transform, title):
    height, width = image.shape
    im = ax.imshow(image, cmap='gray')
    
    # Just iterate pixel-wise for drawing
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
            
            # draw block boundary
            rect = patches.Rectangle((j, i), bw, bh, linewidth=1, edgecolor='yellow', facecolor='none', alpha=0.8)
            ax.add_patch(rect)
            
            # draw inner valid zone
            valid_w = max(0, bw - 2 * buf_w)
            valid_h = max(0, bh - 2 * buf_h)
            
            if valid_w > 0 and valid_h > 0:
                inner = patches.Rectangle((j + buf_w, i + buf_h), valid_w, valid_h, linewidth=0, facecolor=color, alpha=0.4)
                ax.add_patch(inner)
                if j + buf_w < width and i + buf_h < height:
                    # Write the absolute block ID to prove they are the exact same
                    text_label = f"{label}\n({block_x},{block_y})"
                    ax.text(j + buf_w + valid_w/2, i + buf_h + valid_h/2, text_label, color='white', 
                            fontsize=9, ha='center', va='center', weight='bold',
                            path_effects=[path_effects.withStroke(linewidth=2, foreground='black')])

    ax.set_title(title, fontsize=14)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis('off')

draw_blocks_on_ax(axes[0], img1, trans1, f'Flight 1: {map1_flight}\n(GSD: ~{trans1.a:.2f}m/px)')
draw_blocks_on_ax(axes[1], img2, trans2, f'Flight 2: {map2_flight}\n(GSD: ~{trans2.a:.2f}m/px)')

fig.suptitle("Spatial Blocking Consistency Across Different Flights", fontsize=18, weight='bold')
plt.tight_layout()

out_path = 'Figures/Blocks/side_by_side_verification.png'
plt.savefig(out_path, dpi=300)
print(f"Generated {out_path}")
