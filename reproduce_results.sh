#!/usr/bin/env bash
# ==============================================================================
# Top-Level Master Reproduction Script for Sulami et al. (rev_1)
#
# Reproduces all manuscript results, tables (Tables S2, S3, S5), DHARMa checks,
# and publication figures (Figs. 2–7, Figs. S1–S4) directly from this repository,
# and runs code/verify_repo.py to assert exact agreement with manuscript numbers.
#
# Usage:
#   ./reproduce_results.sh                 # Full R + Python figures + verification (~3 min)
#   ./reproduce_results.sh --with-julia    # Also run Julia 1D/2D solver on 2 sample flights
#   ./reproduce_results.sh --help
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RSCRIPT_BIN="${RSCRIPT_BIN:-Rscript}"
WITH_JULIA=0
SKIP_STATS=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Reproduces all self-contained analyses, tables, and publication figures in
Sulami_et_al_2026 (rev_1) by invoking each module's reproduce.sh script.

Options:
  --with-julia    Also run the Julia 1D/2D physical solver on the 2 bundled sample flights
  --skip-stats    Skip the R statistical suite (run Python figures & verification only)
  --python BIN    Python executable (default: \$PYTHON_BIN or python3)
  --rscript BIN   Rscript executable (default: \$RSCRIPT_BIN or Rscript)
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-julia) WITH_JULIA=1; shift ;;
    --skip-stats) SKIP_STATS=1; shift ;;
    --python)     PYTHON_BIN="$2"; shift 2 ;;
    --rscript)    RSCRIPT_BIN="$2"; shift 2 ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

echo "=================================================================="
echo "MASTER REPRODUCTION PIPELINE — Sulami_et_al_2026 (rev_1)"
echo "  REPO_ROOT : $REPO_ROOT"
echo "=================================================================="

echo ""
echo "[Stage 1/5] Generating Fig. 2 (multi-scale tiles) and Figs. S1–S2 (RGB submap & calibration)..."
"$PYTHON_BIN" "$REPO_ROOT/code/figures/Figure_2_tiles.py" --out "$REPO_ROOT/figures/Figure_2_tiles_reproduced.png"
"$PYTHON_BIN" "$REPO_ROOT/code/figures/Figure_S1_S2_site_and_calibration.py"

echo ""
echo "[Stage 2/5] Running CNN verification & architecture/dilation figures (code/dnn_model/reproduce.sh)..."
PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/code/dnn_model/reproduce.sh" --figures-only

echo ""
echo "[Stage 3/5] Running physical model schematic / solver (code/physical_model/reproduce.sh)..."
if [[ "$WITH_JULIA" -eq 1 ]]; then
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/code/physical_model/reproduce.sh"
else
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/code/physical_model/reproduce.sh" --skip-julia
fi

if [[ "$SKIP_STATS" -eq 0 ]]; then
  echo ""
  echo "[Stage 4/5] Running all 5 R statistical analyses & figures (code/statistical_analysis/reproduce.sh)..."
  RSCRIPT_BIN="$RSCRIPT_BIN" bash "$REPO_ROOT/code/statistical_analysis/reproduce.sh"
else
  echo ""
  echo "[Stage 4/5] Skipping R statistical analyses (--skip-stats)."
fi

echo ""
echo "[Stage 5/5] Running repository integrity & numerical verification (code/verify_repo.py)..."
"$PYTHON_BIN" "$REPO_ROOT/code/verify_repo.py"

echo ""
echo "=================================================================="
echo "ALL REPRODUCTION & VERIFICATION STAGES PASSED."
echo "=================================================================="
