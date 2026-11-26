# Data Preparation Pipeline

Constructs the non-overlapping 50 m geographic block split, verified tensor caches, leak-free training normalization statistics, and stride-5 eligible pixel indices from the GeoTIFF submap rasters and flight meteorological CSVs.

## Quick Reproduce

```bash
# Dry-run check (verifies whether all 33 flights are present)
./code/data_preparation/reproduce.sh --dry-run

# Full pipeline from the 33-flight GeoTIFF archive
./code/data_preparation/reproduce.sh --raw-dir /path/to/all_33_flights
```

## Execution Order

1. `generate_landscape_spatial_split.py`: builds a 0.5 m nonthermal landscape mosaic (`height`, `slope`, `northness`, `eastness`, `skyview`, `TGI`), assigns 50 m UTM blocks (`EPSG:32636`) to `train` (55%), `val` (15%), and `test` (30%), and writes `data/metadata/spatial_split_manifest.json`.
2. `build_verified_dataset_cache.py --split train` and `--split test`: validates GeoTIFF geometry and meteorology and writes `data/cache/verified_trainset.pkl` and `data/cache/verified_testset.pkl`.
3. `compute_strict_normalization.py`: computes channel-wise z-score statistics strictly on unbuffered training blocks and writes `data/metadata/normalization_stats.json`.
4. `build_spatial_indices_cache.py --stride 5`: extracts eligible training and validation pixel centers (`>= 6.58 m` inside block borders across all 9 tile widths) into `data/cache/train_val_eligible_indices_stride5.pkl`.
5. `precompute_test_indices.py`: extracts held-out test-block pixel centers into `data/cache/test_eligible_indices_stride5.pkl`.

Precomputed metadata files (`spatial_split_manifest.json`, `normalization_stats.json`) and three sample flights (`data/submaps_cropped/`) are included directly in this repository; the full 33-flight GeoTIFF archive will be deposited on Dryad/Zenodo upon publication.
