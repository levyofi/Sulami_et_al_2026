import os
import rasterio
import numpy as np
import hashlib
import math
import pandas as pd
from collections import defaultdict

maps_dir = '/data/idan/complete_subimages_cropped'
csv_path = 'data/desert_maps.csv'
df_maps = pd.read_csv(csv_path)

active_maps = df_maps[(df_maps['train'] == 1) | (df_maps['test'] == 1) | (df_maps['validation'] == 1)]
target_flights = active_maps['Map'].tolist()

block_size_m = 50
buffer_size_m = 6

block_to_maps = defaultdict(list)
block_to_assignment = {}

for flight in target_flights:
    map_path = os.path.join(maps_dir, flight, 'IR_1.tif')
    if not os.path.exists(map_path):
        print(f"Skipping {flight}: File not found")
        continue
    
    try:
        with rasterio.open(map_path) as src:
            transform = src.transform
            height, width = src.shape
    except Exception as e:
        print(f"Failed to read {map_path}: {e}")
        continue
        
    # Get blocks for this map by stepping through the image
    # To be precise, we iterate over all pixels, but for speed we can step by a smaller factor than the block
    step_x = max(1, int(abs(block_size_m / transform.a) / 5))
    step_y = max(1, int(abs(block_size_m / transform.e) / 5))
    
    blocks_in_map = set()
    for i in range(0, height, step_y):
        for j in range(0, width, step_x):
            x, y = transform * (j, i)
            block_x = math.floor(x / block_size_m)
            block_y = math.floor(y / block_size_m)
            
            # Check buffer to ensure the block is actually valid for this pixel?
            # We just want to know if the block appears in the map.
            blocks_in_map.add((block_x, block_y))
            
    for b in blocks_in_map:
        block_to_maps[b].append(flight)
        if b not in block_to_assignment:
            b_hash = int(hashlib.md5(f"{b[0]}_{b[1]}".encode()).hexdigest(), 16) % 100
            if b_hash < 15:
                assignment = 'Test'
            elif b_hash < 30:
                assignment = 'Val'
            else:
                assignment = 'Train'
            block_to_assignment[b] = assignment

# Generate Report
total_blocks = len(block_to_maps)
assignment_counts = {'Train': 0, 'Val': 0, 'Test': 0}
map_count_distribution = defaultdict(int)

report_rows = []
for b, maps in block_to_maps.items():
    assignment = block_to_assignment[b]
    assignment_counts[assignment] += 1
    map_count_distribution[len(maps)] += 1
    
    report_rows.append({
        'Block_X': b[0],
        'Block_Y': b[1],
        'Assignment': assignment,
        'Num_Maps': len(maps),
        'Maps': "; ".join(maps)
    })

df_report = pd.DataFrame(report_rows)
df_report.to_csv('data/block_statistics.csv', index=False)

print(f"Total Unique Blocks: {total_blocks}")
print(f"Blocks by Assignment: {assignment_counts}")
print("Block Frequency (How many blocks appear in X maps):")
for count in sorted(map_count_distribution.keys()):
    print(f"  Appears in {count} map(s): {map_count_distribution[count]} blocks")

