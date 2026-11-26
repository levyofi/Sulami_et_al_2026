#!/usr/bin/env bash
# ==============================================================================
# Reproduce the Data Preparation Pipeline
#   1. 50 m UTM terrain-stratified geographic block split (spatial_split_manifest.json)
#   2. Verified train & test tensor caches (verified_trainset.pkl, verified_testset.pkl)
#   3. Leak-free training-only channel normalization stats (normalization_stats.json)
#   4. Stride-5 train/validation eligible pixel indices (train_val_eligible_indices_stride5.pkl)
#   5. Stride-5 test eligible pixel indices (test_eligible_indices_stride5.pkl)
#
# Usage:
#   ./code/data_preparation/reproduce.sh --raw-dir /path/to/all_33_flights
#   ./code/data_preparation/reproduce.sh --help
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
RAW_DIR="${RAW_DIR:-$REPO_ROOT/data/submaps_cropped}"
MAPS_CSV="${MAPS_CSV:-$REPO_ROOT/data/desert_maps.csv}"
META_DIR="${META_DIR:-$REPO_ROOT/data/metadata}"
CACHE_DIR="${CACHE_DIR:-$REPO_ROOT/data/cache}"
STRIDE="${STRIDE:-5}"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Reproduces the 50 m spatial split, verified train/test caches, training-only
normalization statistics, and stride-5 eligible pixel indices from the full
33-flight GeoTIFF archive.

Options:
  --raw-dir DIR     Directory containing all 33 flight folders (default: data/submaps_cropped)
  --maps-csv FILE   Flight catalog CSV (default: data/desert_maps.csv)
  --meta-dir DIR    Output directory for split manifest & normalization JSON (default: data/metadata)
  --cache-dir DIR   Output directory for verified .pkl caches (default: data/cache)
  --stride N        Spatial pixel sampling stride (default: 5)
  --python BIN      Python executable (default: \$PYTHON_BIN or python3)
  --dry-run         Print commands and check inputs without running
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --raw-dir)   RAW_DIR="$2"; shift 2 ;;
    --maps-csv)  MAPS_CSV="$2"; shift 2 ;;
    --meta-dir)  META_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --stride)    STRIDE="$2"; shift 2 ;;
    --python)    PYTHON_BIN="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

echo "=================================================================="
echo "DATA PREPARATION PIPELINE"
echo "  REPO_ROOT : $REPO_ROOT"
echo "  RAW_DIR   : $RAW_DIR"
echo "  MAPS_CSV  : $MAPS_CSV"
echo "  META_DIR  : $META_DIR"
echo "  CACHE_DIR : $CACHE_DIR"
echo "  STRIDE    : $STRIDE"
echo "=================================================================="

# Check that all 33 flights listed in desert_maps.csv are present in RAW_DIR
MISSING=$("$PYTHON_BIN" - "$MAPS_CSV" "$RAW_DIR" <<'PY'
import os, sys, pandas as pd
df = pd.read_csv(sys.argv[1])
raw_dir = sys.argv[2]
flights = df.loc[(df["train"] == 1) | (df["test"] == 1), "Map"].tolist()
missing = [fl for fl in flights if not os.path.isdir(os.path.join(raw_dir, fl))]
print(f"{len(missing)}/{len(flights)}")
if missing:
    for fl in missing[:5]:
        print("  missing:", fl, file=sys.stderr)
    if len(missing) > 5:
        print(f"  ... and {len(missing) - 5} more", file=sys.stderr)
PY
)

MISSING_COUNT="${MISSING%%/*}"
TOTAL_COUNT="${MISSING##*/}"

if [[ "$MISSING_COUNT" -gt 0 ]]; then
  echo ""
  echo "[INFO] Found $((TOTAL_COUNT - MISSING_COUNT))/$TOTAL_COUNT flights in $RAW_DIR ($MISSING_COUNT missing)."
  echo "       Only 3 sample flights are bundled in this repository; full cache generation"
  echo "       requires the complete 33-flight GeoTIFF archive (to be deposited on Dryad/Zenodo)."
  echo "       Precomputed metadata (spatial_split_manifest.json, normalization_stats.json)"
  echo "       are already included under data/metadata/."
  echo "       Re-run with: $0 --raw-dir /path/to/all_33_flights"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] Validation complete."
    exit 0
  fi
  exit 2
fi

run_cmd() {
  echo ""
  echo ">>> $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

mkdir -p "$META_DIR" "$CACHE_DIR"

echo "[1/5] Generating 50 m terrain-stratified geographic spatial split..."
run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/generate_landscape_spatial_split.py" \
  --raw_dir "$RAW_DIR" \
  --maps_csv "$MAPS_CSV" \
  --out_dir "$META_DIR"

echo "[2/5] Building verified train and test tensor caches..."
run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/build_verified_dataset_cache.py" \
  --split train \
  --raw_dir "$RAW_DIR" \
  --maps_csv "$MAPS_CSV" \
  --output_pkl "$CACHE_DIR/verified_trainset.pkl"

run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/build_verified_dataset_cache.py" \
  --split test \
  --raw_dir "$RAW_DIR" \
  --maps_csv "$MAPS_CSV" \
  --output_pkl "$CACHE_DIR/verified_testset.pkl"

echo "[3/5] Computing strict training-only z-score normalization statistics..."
run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/compute_strict_normalization.py" \
  --dataset_pkl "$CACHE_DIR/verified_trainset.pkl" \
  --manifest "$META_DIR/spatial_split_manifest.json" \
  --output_json "$META_DIR/normalization_stats.json"

echo "[4/5] Building stride-$STRIDE train/validation eligible pixel indices..."
run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/build_spatial_indices_cache.py" \
  --dataset_pkl "$CACHE_DIR/verified_trainset.pkl" \
  --manifest "$META_DIR/spatial_split_manifest.json" \
  --output_pkl "$CACHE_DIR/train_val_eligible_indices_stride5.pkl" \
  --stride "$STRIDE"

echo "[5/5] Building stride-$STRIDE held-out test eligible pixel indices..."
run_cmd "$PYTHON_BIN" "$SCRIPT_DIR/precompute_test_indices.py" \
  --manifest "$META_DIR/spatial_split_manifest.json" \
  --testset_pkl "$CACHE_DIR/verified_testset.pkl" \
  --output_pkl "$CACHE_DIR/test_eligible_indices_stride5.pkl" \
  --stride "$STRIDE"

echo ""
echo "[DONE] Data preparation pipeline completed."
