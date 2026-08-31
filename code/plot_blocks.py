import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as path_effects
import random
import os
import numpy as np

os.makedirs('Figures', exist_ok=True)

# Path to one of the maps
map_path = 'data/submaps_cropped/Zeelim_23.9.19_0610/IR_1.tif'

try:
    with rasterio.open(map_path) as src:
        image = src.read(1)
        image[abs(image) > 1e6] = np.nan # Clean extreme values
        height, width = image.shape
except Exception as e:
    print(f"Failed to read image: {e}")
    height, width = 1000, 1000 # dummy values
    image = np.zeros((height, width))

block_size = 300
buffer_size = 40
val_split = 0.2

fig, ax = plt.subplots(figsize=(10, 8))
# Show image in grayscale
im = ax.imshow(image, cmap='gray')
plt.colorbar(im, label='Surface Temperature (°C)')

random.seed(42)

# Draw blocks
for i in range(0, height, block_size):
    for j in range(0, width, block_size):
        # Determine Train or Val
        is_val = random.random() < val_split
        color = 'blue' if not is_val else 'orange'
        label_text = 'Val' if is_val else 'Train'
        
        # Block rectangle
        rect = patches.Rectangle((j, i), block_size, block_size, linewidth=2, edgecolor='black', facecolor='none')
        ax.add_patch(rect)
        
        # Buffer zone hatch/shade (red)
        # Inner valid zone
        valid_j = j + buffer_size
        valid_i = i + buffer_size
        valid_w = max(0, min(block_size, width - j) - 2 * buffer_size)
        valid_h = max(0, min(block_size, height - i) - 2 * buffer_size)
        
        # Buffer visual: fill the rest with red hatch
        buffer_mask = patches.Rectangle((j, i), min(block_size, width-j), min(block_size, height-i), 
                                      linewidth=0, facecolor='red', alpha=0.3, hatch='//')
        ax.add_patch(buffer_mask)
        # Redraw inner valid on top so it overrides the hatch
        if valid_w > 0 and valid_h > 0:
            inner_rect2 = patches.Rectangle((valid_j, valid_i), valid_w, valid_h, linewidth=0, facecolor='white', alpha=1.0)
            ax.add_patch(inner_rect2)
            inner_rect3 = patches.Rectangle((valid_j, valid_i), valid_w, valid_h, linewidth=0, facecolor=color, alpha=0.3)
            ax.add_patch(inner_rect3)
            ax.text(valid_j + valid_w/2, valid_i + valid_h/2, label_text, color='white', 
                    fontsize=12, ha='center', va='center', weight='bold', 
                    path_effects=[path_effects.withStroke(linewidth=3, foreground='black')])

ax.set_title(f'Spatial Blocking Strategy\nBlock Size: {block_size}px, Buffer: {buffer_size}px')
ax.set_xlim(0, width)
ax.set_ylim(height, 0)

plt.tight_layout()
plt.savefig('Figures/spatial_blocks_visualization.png', dpi=300)
print("Saved to Figures/spatial_blocks_visualization.png")
