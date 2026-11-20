"""
build_verified_dataset_cache.py

Constructs a verified dataset cache directly from GeoTIFF rasters and flight CSVs
(e.g., data/submaps_cropped/<flight>/), preserving masks/nodata sentinels and validating CRS/alignment.
"""
import argparse
from datetime import datetime, timezone
import json
import os
import pickle
import sys
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(os.path.dirname(_here))
sys.path.insert(0, _here)

from spatial_geometry import (
    load_and_validate_submap_rasters,
    load_and_validate_meteorological_data,
    compute_file_sha256,
    STANDARD_CHANNELS,
    MET_FEATURE_NAMES,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build verified dataset cache from raw rasters.")
    parser.add_argument("--raw_dir", type=str, default=os.path.join(_repo_root, "data", "submaps_cropped"))
    parser.add_argument("--maps_csv", type=str, default=os.path.join(_repo_root, "data", "desert_maps.csv"))
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--output_pkl", type=str, default=None)
    return parser.parse_args()


def build_verified_cache(raw_dir, maps_csv, split, output_pkl):
    if not os.path.exists(raw_dir):
        raise FileNotFoundError(f"Raw maps directory not found: {raw_dir}")
    if not os.path.exists(maps_csv):
        raise FileNotFoundError(f"Maps CSV not found: {maps_csv}")

    all_maps = pd.read_csv(maps_csv)
    train_flights = list(all_maps[all_maps["train"] == 1]["Map"])
    test_flights = list(all_maps[all_maps["test"] == 1]["Map"])
    target_flights = train_flights if split == "train" else test_flights
    avail_flights = [f for f in target_flights if os.path.isdir(os.path.join(raw_dir, f))]
    if len(avail_flights) < len(target_flights):
        print(f"Note: {len(avail_flights)}/{len(target_flights)} {split} flights present under {raw_dir}.")
    if not avail_flights:
        raise FileNotFoundError(f"No {split} flight directories found under {raw_dir}.")

    submaps_data = []
    flight_provenance = {}
    for f_idx, flight in enumerate(avail_flights, 1):
        print(f"[{f_idx}/{len(avail_flights)}] Processing {split} flight: {flight}...")
        flight_dir = os.path.join(raw_dir, flight)
        met_csv = os.path.join(flight_dir, "meteorological_data.csv")
        if not os.path.exists(met_csv):
            met_csv = os.path.join(flight_dir, "ERA5_meteorological_data.csv")
        met_tensor = load_and_validate_meteorological_data(met_csv)
        met_hash = compute_file_sha256(met_csv)
        flight_provenance[flight] = {"met_csv": os.path.basename(met_csv), "met_hash": met_hash, "submaps": []}

        for s in range(1, 6):
            maps_t, ir_t, transform, crs, _ = load_and_validate_submap_rasters(
                base_dir=raw_dir, flight=flight, sub_idx=s, map_types=STANDARD_CHANNELS, load_ir=True
            )
            ir_hash = compute_file_sha256(os.path.join(flight_dir, f"IR_{s}.tif"))
            submaps_data.append((maps_t, met_tensor, ir_t, transform, flight, s, crs))
            flight_provenance[flight]["submaps"].append(
                {"sub_idx": s, "ir_file": f"IR_{s}.tif", "ir_hash": ir_hash, "shape": list(maps_t.shape[1:])}
            )

    cache_bundle = {
        "schema_version": "2.0-verified",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "train_flights": avail_flights if split == "train" else train_flights,
        "test_flights": avail_flights if split == "test" else test_flights,
        "map_types": STANDARD_CHANNELS,
        "met_feature_names": MET_FEATURE_NAMES,
        "mask_policy": "preserved_no_imputation",
        "submap_count": len(submaps_data),
        "data": submaps_data,
        "flight_provenance": flight_provenance,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_pkl)), exist_ok=True)
    with open(output_pkl, "wb") as f:
        pickle.dump(cache_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    sidecar_json = output_pkl.replace(".pkl", "_metadata.json")
    with open(sidecar_json, "w") as f:
        json.dump({k: v for k, v in cache_bundle.items() if k != "data"}, f, indent=4)
    print(f"Saved {output_pkl} ({len(submaps_data)} submaps)")
    return output_pkl


if __name__ == "__main__":
    args = parse_args()
    default_out = os.path.join(_repo_root, "data", "cache", f"verified_{args.split}set.pkl")
    build_verified_cache(
        raw_dir=os.path.expanduser(args.raw_dir),
        maps_csv=os.path.expanduser(args.maps_csv),
        split=args.split,
        output_pkl=os.path.expanduser(args.output_pkl or default_out),
    )
