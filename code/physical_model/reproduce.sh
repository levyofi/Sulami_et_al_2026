#!/usr/bin/env bash
# ==============================================================================
# Reproduce the Coupled 1D / 2D Physical Energy-Balance Model Pipeline
#   1. Regenerate Fig. 4 physical schematic (plot_schematic.py)
#   2. Run Julia 1D (LATERAL=off) and coupled 2D (LATERAL=on) solvers
#      (defaults to the 2 sample test flights bundled in data/submaps_cropped/;
#      pass --all-flights and BASE_DATA_DIR=/path/to/full_archive for all 10 flights)
#   3. Evaluate predictions on the CNN's 30% test-block bare-ground pixels
#      (evaluate_errors.py -> errors_per_submap.csv, errors_summary.csv,
#      matched_2d_vs_cnn_27submaps.csv) when test caches are available
#   4. Optionally run demo_s3/run_demo.sh for Fig. S5 (--with-demo-s5)
#
# Usage:
#   ./code/physical_model/reproduce.sh                 # Fig. 4 + Julia 1D/2D on 2 sample flights
#   ./code/physical_model/reproduce.sh --skip-julia    # Fig. 4 (+ evaluate_errors.py if caches exist)
#   ./code/physical_model/reproduce.sh --all-flights --base-data-dir /path/to/all_flights
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
JULIA_BIN="${JULIA_BIN:-julia}"
JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-8}"
BASE_DATA_DIR="${BASE_DATA_DIR:-$REPO_ROOT/data/submaps_cropped}"
FLIGHTS="${FLIGHTS:-Zeelim_23.9.19_0610,Zeelim_23.9.19_1510}"
PRED_ROOT="${PRED_ROOT:-$SCRIPT_DIR/predictions}"
TESTSET_PKL="${TESTSET_PKL:-$REPO_ROOT/data/cache/verified_testset.pkl}"
TEST_INDICES_PKL="${TEST_INDICES_PKL:-$REPO_ROOT/data/cache/test_eligible_indices_stride5.pkl}"

SKIP_JULIA=0
ALL_FLIGHTS=0
WITH_DEMO_S5=0
FORCE_EVAL=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --skip-julia             Skip running the Julia solver (regenerate Fig. 4 & evaluate if possible)
  --all-flights            Run all 10 held-out test flights instead of the 2 bundled sample flights
  --flights LIST           Comma-separated flight names (default: Zeelim_23.9.19_0610,Zeelim_23.9.19_1510)
  --base-data-dir DIR      Directory containing flight GeoTIFF folders (default: data/submaps_cropped)
  --pred-root DIR          Directory for no_lateral/ and with_lateral/ .tif outputs
  --testset-pkl FILE       Path to verified_testset.pkl for evaluate_errors.py
  --test-indices-pkl FILE  Path to test_eligible_indices_stride5.pkl for evaluate_errors.py
  --eval                   Force running evaluate_errors.py (fails if caches/predictions missing)
  --with-demo-s5           Also run scripts/demo_s3/run_demo.sh for Supplementary Fig. S5
  --threads N              Julia thread count (default: \$JULIA_NUM_THREADS or 8)
  --python BIN             Python executable (default: \$PYTHON_BIN or python3)
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-julia)       SKIP_JULIA=1; shift ;;
    --all-flights)      ALL_FLIGHTS=1; shift ;;
    --flights)          FLIGHTS="$2"; shift 2 ;;
    --base-data-dir)    BASE_DATA_DIR="$2"; shift 2 ;;
    --pred-root)        PRED_ROOT="$2"; shift 2 ;;
    --testset-pkl)      TESTSET_PKL="$2"; shift 2 ;;
    --test-indices-pkl) TEST_INDICES_PKL="$2"; shift 2 ;;
    --eval)             FORCE_EVAL=1; shift ;;
    --with-demo-s5)     WITH_DEMO_S5=1; shift ;;
    --threads)          JULIA_NUM_THREADS="$2"; shift 2 ;;
    --python)           PYTHON_BIN="$2"; shift 2 ;;
    -h|--help)          usage; exit 0 ;;
    *)                  echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

echo "=================================================================="
echo "PHYSICAL ENERGY-BALANCE MODEL PIPELINE (1D vs. Coupled 2D)"
echo "  REPO_ROOT     : $REPO_ROOT"
echo "  BASE_DATA_DIR : $BASE_DATA_DIR"
echo "  PRED_ROOT     : $PRED_ROOT"
echo "=================================================================="

echo ""
echo "[1/3] Regenerating Figure 4 schematic (schematic_lateral_vs_no_lateral.png)..."
"$PYTHON_BIN" "$SCRIPT_DIR/scripts/plot_schematic.py" "$REPO_ROOT/figures/schematic_lateral_vs_no_lateral.png"

if [[ "$SKIP_JULIA" -eq 0 ]]; then
  if ! command -v "$JULIA_BIN" >/dev/null 2>&1; then
    echo "[ERROR] Julia executable '$JULIA_BIN' not found on PATH. Install Julia or pass --skip-julia." >&2
    exit 1
  fi
  echo ""
  echo "[2/3] Running Julia physical model (1D LATERAL=off and 2D LATERAL=on, threads=$JULIA_NUM_THREADS)..."
  for lat in off on; do
    sub_out="$PRED_ROOT/$( [[ "$lat" == "on" ]] && echo with_lateral || echo no_lateral )"
    mkdir -p "$sub_out"
    if [[ "$ALL_FLIGHTS" -eq 1 ]]; then
      echo "  -> LATERAL=$lat (all 10 held-out test flights) -> $sub_out"
      BASE_DATA_DIR="$BASE_DATA_DIR" OUT_DIR="$sub_out" JULIA_NUM_THREADS="$JULIA_NUM_THREADS" LATERAL="$lat" \
        "$JULIA_BIN" --startup-file=no "$SCRIPT_DIR/final_physical_model.jl"
    else
      echo "  -> LATERAL=$lat (FLIGHTS=$FLIGHTS) -> $sub_out"
      FLIGHTS="$FLIGHTS" BASE_DATA_DIR="$BASE_DATA_DIR" OUT_DIR="$sub_out" JULIA_NUM_THREADS="$JULIA_NUM_THREADS" LATERAL="$lat" \
        "$JULIA_BIN" --startup-file=no "$SCRIPT_DIR/final_physical_model.jl"
    fi
  done
else
  echo ""
  echo "[2/3] Skipping Julia solver (--skip-julia)."
fi

if [[ "$FORCE_EVAL" -eq 1 ]] || { [[ -f "$TESTSET_PKL" && -f "$TEST_INDICES_PKL" && -d "$PRED_ROOT/no_lateral" && -d "$PRED_ROOT/with_lateral" ]]; }; then
  echo ""
  echo "[3/3] Scoring 1D vs. 2D predictions on CNN 30% test-block pixels (evaluate_errors.py)..."
  "$PYTHON_BIN" "$SCRIPT_DIR/scripts/evaluate_errors.py" \
    --pred_root "$PRED_ROOT" \
    --testset_pkl "$TESTSET_PKL" \
    --test_indices_pkl "$TEST_INDICES_PKL"
else
  echo ""
  echo "[3/3] Skipping evaluate_errors.py (requires full 10-flight predictions and data/cache/verified_testset.pkl)."
  echo "      Precomputed test-block error tables are already included in data/physical_model_outputs/"
  echo "      and code/statistical_analysis/data/errors_per_submap.csv."
fi

if [[ "$WITH_DEMO_S5" -eq 1 ]]; then
  echo ""
  echo "[Fig. S5] Running scripts/demo_s3/run_demo.sh..."
  BASE_DATA_DIR="$BASE_DATA_DIR" JULIA_NUM_THREADS="$JULIA_NUM_THREADS" bash "$SCRIPT_DIR/scripts/demo_s3/run_demo.sh"
fi

echo ""
echo "[DONE] Physical model pipeline completed."
