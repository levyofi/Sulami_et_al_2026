"""
compute_strict_normalization.py

Computes channel-wise input normalization statistics (mean and standard deviation)
strictly from pixels belonging to designated geographic training blocks outside
the dynamic resolution-dependent buffer zone.

This eliminates covariate contamination (where validation and test blocks inadvertently
influence the normalization transforms used during training and testing).
"""

import os
import sys
import argparse

_here = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_here))
sys.path.insert(0, _here)
from raw_dataset import ActualTempDataset
from spatial_geometry import compute_file_sha256, validate_normalization_stats


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute strict training normalization statistics without covariate contamination."
    )
    parser.add_argument(
        '--dataset_pkl',
        type=str,
        default=os.path.join(_repo_root, 'data', 'cache', 'verified_trainset.pkl'),
        help='Path to verified dataset pkl file containing flight submaps'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        default=os.path.join(_repo_root, 'data', 'metadata', 'spatial_split_manifest.json'),
        help='Path to spatial split manifest JSON or CSV'
    )
    parser.add_argument(
        '--output_json',
        type=str,
        default=os.path.join(_repo_root, 'data', 'metadata', 'normalization_stats.json'),
        help='Path to save output JSON normalization file'
    )
    parser.add_argument(
        '--block_size',
        type=float,
        default=50.0,
        help='Spatial block grid size in meters (default: 50.0)'
    )
    parser.add_argument(
        '--buffer_sep',
        type=float,
        default=0.5,
        help='Separation buffer beyond max 81x81 footprint in meters (default: 0.5)'
    )
    return parser.parse_args()


def compute_strict_normalization(dataset_pkl, manifest_file, output_json, block_size_m=50.0, buffer_sep_m=0.5):
    print(f"Loading dataset from: {dataset_pkl}...")
    dataset = ActualTempDataset.load_data(dataset_pkl, use_strict_transforms=False, manifest_path=manifest_file)

    manifest_hash = compute_file_sha256(manifest_file)
    print(f"Using manifest: {manifest_file} (SHA-256: {manifest_hash[:16]}...)")
    print(f"Computing strict training normalization transforms...")

    stats = dataset.compute_strict_training_transforms(
        manifest_path=manifest_file,
        block_size_m=block_size_m,
        buffer_sep_m=buffer_sep_m,
        max_patch_size=81,
        save_json_path=output_json
    )

    # Validate output stats directly
    validate_normalization_stats(stats, expected_channels=dataset.map_types, expected_manifest_hash=manifest_hash)

    print(f"\n========================================================")
    print(f"Strict Normalization Computation Completed Successfully!")
    print(f"========================================================")
    print(f"Total training pixels analyzed: {stats['total_training_pixels']:,}")
    print(f"Channels: {stats['channels']}")
    print(f"Strict Maps Mean: {[round(x, 4) for x in stats['maps_mean']]}")
    print(f"Strict Maps Std:  {[round(x, 4) for x in stats['maps_std']]}")
    print(f"Manifest SHA-256: {stats.get('manifest_hash', 'N/A')}")
    print(f"Saved to: {output_json}\n")

    return stats


if __name__ == '__main__':
    args = parse_args()
    compute_strict_normalization(
        dataset_pkl=args.dataset_pkl,
        manifest_file=args.manifest,
        output_json=args.output_json,
        block_size_m=args.block_size,
        buffer_sep_m=args.buffer_sep
    )
