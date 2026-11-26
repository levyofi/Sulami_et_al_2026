#!/usr/bin/env bash
# ==============================================================================
# Reproduce the Fixed-Capacity Dilated CNN (FullResDilatedCNN) Pipeline
#   - Verifies constant 55,729 trainable parameters across all 9 tile widths
#     and all 27 pretrained checkpoints in models/
#   - Regenerates Fig. 3 (architecture) and Fig. S3 (dilation & padding stages)
#   - Optionally evaluates all 27 checkpoints on held-out test blocks (--eval)
#   - Optionally runs midday spatial-layer permutations & ablations (--ablation)
#   - Optionally retrains all 27 models from scratch (--retrain)
#
# Usage:
#   ./code/dnn_model/reproduce.sh                 # Verify + Figs. 3 & S3 (+ eval if caches exist)
#   ./code/dnn_model/reproduce.sh --figures-only  # Verify + Figs. 3 & S3 only
#   ./code/dnn_model/reproduce.sh --eval          # Evaluate saved checkpoints on test blocks
#   ./code/dnn_model/reproduce.sh --eval --ablation
#   ./code/dnn_model/reproduce.sh --retrain       # Retrain all 27 models (requires GPU & train cache)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/models}"
TESTSET_PKL="${TESTSET_PKL:-$REPO_ROOT/data/cache/verified_testset.pkl}"
TEST_INDICES_PKL="${TEST_INDICES_PKL:-$REPO_ROOT/data/cache/test_eligible_indices_stride5.pkl}"
NORM_PATH="${NORM_PATH:-$REPO_ROOT/data/metadata/normalization_stats.json}"
GPU_ID="${GPU_ID:-0}"
MAX_CONCURRENT="${MAX_CONCURRENT:-3}"

FIGURES_ONLY=0
DO_EVAL=0
DO_ABLATION=0
DO_RETRAIN=0
AUTO_MODE=1

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --figures-only          Verify checkpoints and regenerate Fig. 3 & Fig. S3 only
  --eval                  Evaluate all 27 saved checkpoints on held-out test blocks
  --ablation              Run midday layer-permutation and architecture ablations
  --retrain               Retrain all 27 models from scratch (9 tile widths x 3 seeds)
  --models-dir DIR        Checkpoint directory (default: models/)
  --testset-pkl FILE      Path to verified_testset.pkl (default: data/cache/verified_testset.pkl)
  --test-indices-pkl FILE Path to test_eligible_indices_stride5.pkl
  --norm-path FILE        Path to normalization_stats.json
  --gpu ID                GPU index for ablation workers (default: 0)
  --max-concurrent N      Parallel ablation workers (default: 3)
  --python BIN            Python executable (default: \$PYTHON_BIN or python3)
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --figures-only)     FIGURES_ONLY=1; AUTO_MODE=0; shift ;;
    --eval)             DO_EVAL=1; AUTO_MODE=0; shift ;;
    --ablation)         DO_ABLATION=1; AUTO_MODE=0; shift ;;
    --retrain)          DO_RETRAIN=1; AUTO_MODE=0; shift ;;
    --models-dir)       MODELS_DIR="$2"; shift 2 ;;
    --testset-pkl)      TESTSET_PKL="$2"; shift 2 ;;
    --test-indices-pkl) TEST_INDICES_PKL="$2"; shift 2 ;;
    --norm-path)        NORM_PATH="$2"; shift 2 ;;
    --gpu)              GPU_ID="$2"; shift 2 ;;
    --max-concurrent)   MAX_CONCURRENT="$2"; shift 2 ;;
    --python)           PYTHON_BIN="$2"; shift 2 ;;
    -h|--help)          usage; exit 0 ;;
    *)                  echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

echo "=================================================================="
echo "DNN MODEL PIPELINE (FullResDilatedCNN)"
echo "  REPO_ROOT  : $REPO_ROOT"
echo "  MODELS_DIR : $MODELS_DIR"
echo "=================================================================="

echo ""
echo "[1/3] Verifying constant 55,729 parameter count and all 27 pretrained checkpoints..."
"$PYTHON_BIN" - "$SCRIPT_DIR" "$MODELS_DIR" <<'PY'
import os, sys, torch
sys.path.insert(0, sys.argv[1])
from model import build_fullres_model
models_dir = sys.argv[2]
sizes = [1, 5, 9, 15, 21, 31, 47, 63, 81]
counts = {s: sum(p.numel() for p in build_fullres_model(spatial_size=s).parameters()) for s in sizes}
assert len(set(counts.values())) == 1 and next(iter(counts.values())) == 55729, counts
for s in sizes:
    for seed in (0, 1, 2):
        p = os.path.join(models_dir, f"best_reanchored_size_{s}_l1_50_50_seed_{seed}.pth")
        assert os.path.exists(p), f"Missing checkpoint: {p}"
cp = torch.load(os.path.join(models_dir, "best_reanchored_size_31_l1_50_50_seed_0.pth"), map_location="cpu", weights_only=False)
m = build_fullres_model(spatial_size=31)
m.load_state_dict(cp["state_dict"])
m.eval()
with torch.no_grad():
    y = m(torch.randn(2, 5, 31, 31), torch.randn(2, 8))
assert y.shape == (2,)
print("[OK] Verified 55,729 parameters across all 9 tile widths and all 27 checkpoints.")
PY

echo ""
echo "[2/3] Regenerating CNN architecture & dilation figures (Fig. 3 & Fig. S3)..."
"$PYTHON_BIN" "$SCRIPT_DIR/plot_architecture_figure.py" "$REPO_ROOT/figures/Figure_3_reproduced.png"
"$PYTHON_BIN" "$SCRIPT_DIR/plot_dilation_padding_stages.py" "$REPO_ROOT/figures/figure_dilation_padding_stages.png"

if [[ "$FIGURES_ONLY" -eq 1 ]]; then
  echo ""
  echo "[DONE] DNN verification and figure generation complete."
  exit 0
fi

if [[ "$DO_RETRAIN" -eq 1 ]]; then
  echo ""
  echo "[Retrain] Running full 9-tile x 3-seed training sweep..."
  "$PYTHON_BIN" "$SCRIPT_DIR/run_9tile_3seed_sweep.py"
fi

if [[ "$AUTO_MODE" -eq 1 ]]; then
  if [[ -f "$TESTSET_PKL" && -f "$TEST_INDICES_PKL" ]]; then
    DO_EVAL=1
  else
    echo ""
    echo "[3/3] Skipping held-out test-block evaluation & ablations (caches not found at $TESTSET_PKL)."
    echo "      Precomputed CNN scaling and midday ablation tables are already provided in"
    echo "      data/dnn_evaluation_outputs/ and code/statistical_analysis/data/."
    echo "      To recompute them from raw rasters, first run code/data_preparation/reproduce.sh"
    echo "      and then re-run: $0 --eval --ablation"
  fi
fi

if [[ "$DO_EVAL" -eq 1 ]]; then
  echo ""
  echo "[3/3] Evaluating all 27 checkpoints on held-out 30% test blocks..."
  "$PYTHON_BIN" "$SCRIPT_DIR/evaluate_on_test_blocks.py" \
    --models_dir "$MODELS_DIR" \
    --results_dir "$REPO_ROOT/results/dnn_model" \
    --testset_pkl "$TESTSET_PKL" \
    --test_indices_pkl "$TEST_INDICES_PKL" \
    --norm_path "$NORM_PATH"
fi

if [[ "$DO_ABLATION" -eq 1 ]]; then
  echo ""
  echo "[Ablation] Running midday spatial-layer permutations and component ablations..."
  "$PYTHON_BIN" "$REPO_ROOT/code/ablation/run_parallel_inference_ablation.py" \
    --gpu "$GPU_ID" \
    --max_concurrent "$MAX_CONCURRENT" \
    --models_dir "$MODELS_DIR" \
    --testset_pkl "$TESTSET_PKL" \
    --test_indices_pkl "$TEST_INDICES_PKL" \
    --norm_path "$NORM_PATH"
fi

echo ""
echo "[DONE] DNN pipeline completed."
