import pickle
import math
import hashlib
import sys
sys.path.append('code')
from stage_1_dataset_creator import Dataset

# Load just the dataset wrapper to get shapes and transforms
with open('data/trainset_ofir.pkl', 'rb') as f:
    data = pickle.load(f)

spatial_sizes = [5, 9, 15, 21, 31, 47, 63, 81]

print("Calculating exact tile counts per spatial size...")
print("-" * 60)

for chunk_size in spatial_sizes:
    overlap = int(chunk_size - chunk_size * 3 / 4)
    train_count = 0
    val_count = 0
    test_count = 0
    buffer_dropped = 0
    
    for map_tuple in data:
        maps_tensor = map_tuple[0]
        height, width = maps_tensor.shape[1:]
        transform = map_tuple[3] if len(map_tuple) > 3 else None
        
        for i in range(0, height - chunk_size + 1, chunk_size - overlap):
            for j in range(0, width - chunk_size + 1, chunk_size - overlap):
                center_i = i + chunk_size // 2
                center_j = j + chunk_size // 2
                
                if transform is not None:
                    x, y = transform * (center_j, center_i)
                    block_x = math.floor(x / 50.0)
                    block_y = math.floor(y / 50.0)
                else:
                    block_x = center_j // 50
                    block_y = center_i // 50
                    x, y = center_j, center_i

                block_hash = int(hashlib.md5(f"{block_x}_{block_y}".encode()).hexdigest(), 16) % 100
                
                if block_hash < 15:
                    block_type = 'test'
                elif block_hash < 30:
                    block_type = 'val'
                else:
                    block_type = 'train'
                
                if transform is not None:
                    dist_x = min(x - block_x * 50.0, (block_x + 1) * 50.0 - x)
                    dist_y = min(y - block_y * 50.0, (block_y + 1) * 50.0 - y)
                else:
                    dist_x = min(center_j - block_x * 50.0, (block_x + 1) * 50.0 - center_j)
                    dist_y = min(center_i - block_y * 50.0, (block_y + 1) * 50.0 - center_i)
                    
                if dist_x < 6 or dist_y < 6:
                    buffer_dropped += 1
                    continue
                    
                if block_type == 'train':
                    train_count += 1
                elif block_type == 'val':
                    val_count += 1
                else:
                    test_count += 1

    print(f"Size {chunk_size:2d}: Train={train_count:<9,d} Val={val_count:<8,d} Test={test_count:<8,d} (Dropped={buffer_dropped:,d})")
