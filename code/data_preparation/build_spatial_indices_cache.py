import os
import sys
import pickle
import time
import torch

import argparse
_here = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_here))
sys.path.insert(0, _here)
from raw_dataset import ActualTempDataset
from spatial_geometry import get_shared_eligible_centers, compute_file_sha256
import math

def precompute_spatial_indices(
    dataset_pkl=os.path.join(_repo_root, 'data', 'cache', 'verified_trainset.pkl'),
    manifest_path=os.path.join(_repo_root, 'data', 'metadata', 'spatial_split_manifest.json'),
    output_pkl=os.path.join(_repo_root, 'data', 'cache', 'train_val_eligible_indices_stride5.pkl'),
    fixed_stride=5,
    max_chunk_size=81,
    block_size_m=50.0,
    buffer_sep_m=0.5
):
    torch.set_num_threads(4)
    print(f"Loading verified dataset from: {dataset_pkl}...")
    t0 = time.time()
    ds = ActualTempDataset.load_data(dataset_pkl, manifest_path=manifest_path, use_strict_transforms=False)
    role_dict = ds._global_role_dict
    manifest_hash = compute_file_sha256(manifest_path)
    print(f"Dataset loaded in {time.time() - t0:.2f}s. Submaps: {len(ds.data)}")

    submaps_indices = {}
    total_train = 0
    total_val = 0

    print("Precomputing eligible (center_i, center_j) indices across all submaps...")
    t_start = time.time()
    for idx in range(len(ds.data)):
        item = ds.data[idx]
        data, met_data, labels = item[:3]
        transform = item[3] if len(item) > 3 else None
        crs = item[6] if len(item) > 6 else None

        eligible_centers, eligible_coords, _ = get_shared_eligible_centers(
            maps_tensor=data,
            labels_tensor=labels,
            transform=transform,
            role_dict=role_dict,
            target_role='all',
            max_patch_size=max_chunk_size,
            block_size_m=block_size_m,
            buffer_sep_m=buffer_sep_m,
            stride=fixed_stride,
            crs=crs,
            manifest_path=manifest_path
        )

        train_centers = []
        val_centers = []

        for (center_i, center_j), (x, y) in zip(eligible_centers, eligible_coords):
            bx = math.floor(x / block_size_m)
            by = math.floor(y / block_size_m)
            block_type = role_dict[(int(bx), int(by))]

            if block_type == 'train':
                train_centers.append((center_i, center_j))
            elif block_type == 'val':
                val_centers.append((center_i, center_j))

        submaps_indices[idx] = {
            'train': train_centers,
            'val': val_centers
        }
        total_train += len(train_centers)
        total_val += len(val_centers)

        if (idx + 1) % 25 == 0 or idx + 1 == len(ds.data):
            print(f"  Processed {idx + 1}/{len(ds.data)} submaps... (Train: {total_train}, Val: {total_val})")

    cache_bundle = {
        'schema_version': '1.0-indices',
        'manifest_hash': manifest_hash,
        'manifest_path': os.path.abspath(manifest_path),
        'stride': fixed_stride,
        'max_chunk_size': max_chunk_size,
        'block_size_m': block_size_m,
        'buffer_sep_m': buffer_sep_m,
        'total_train_coords': total_train,
        'total_val_coords': total_val,
        'submaps': submaps_indices
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_pkl)), exist_ok=True)
    with open(output_pkl, 'wb') as f:
        pickle.dump(cache_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\nSaved spatial indices cache to: {output_pkl}")
    print(f"Total time: {time.time() - t_start:.2f}s | Train coordinates: {total_train} | Val coordinates: {total_val}")
    return cache_bundle

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Precompute stride-sampled train/val center indices.')
    parser.add_argument('--dataset_pkl', default=os.path.join(_repo_root, 'data', 'cache', 'verified_trainset.pkl'))
    parser.add_argument('--manifest', default=os.path.join(_repo_root, 'data', 'metadata', 'spatial_split_manifest.json'))
    parser.add_argument('--output_pkl', default=os.path.join(_repo_root, 'data', 'cache', 'train_val_eligible_indices_stride5.pkl'))
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()
    precompute_spatial_indices(args.dataset_pkl, args.manifest, args.output_pkl, fixed_stride=args.stride)
