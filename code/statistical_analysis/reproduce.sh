#!/usr/bin/env bash
# ==============================================================================
# Reproduce All Statistical Analyses, Tables (S2, S3, S5), DHARMa Diagnostics,
# and Statistical Publication Figures (Figs. 5, 6, 7, and S4)
#
# Runs completely out-of-the-box using the self-contained submap-level tables
# in code/statistical_analysis/data/.
#
# Usage:
#   ./code/statistical_analysis/reproduce.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RSCRIPT_BIN="${RSCRIPT_BIN:-Rscript}"

if ! command -v "$RSCRIPT_BIN" >/dev/null 2>&1; then
  echo "[ERROR] Rscript executable '$RSCRIPT_BIN' not found on PATH." >&2
  exit 1
fi

cd "$SCRIPT_DIR"

echo "=================================================================="
echo "STATISTICAL ANALYSIS & PUBLICATION FIGURES PIPELINE (R)"
echo "  Working dir : $SCRIPT_DIR"
echo "=================================================================="

echo ""
echo "[1/5] Diurnal spatial-extent GAMMs, Table S2, & Figure 5 (run_paper_statistical_analysis.R)..."
"$RSCRIPT_BIN" run_paper_statistical_analysis.R

echo ""
echo "[2/5] Midday shade plateau GLMM (X_0 = 2.18 m), Holm contrasts, & derivative (statistical_plateau_analysis.R)..."
"$RSCRIPT_BIN" statistical_plateau_analysis.R

echo ""
echo "[3/5] Midday feature permutations & architecture ablations, Table S3, Fig. 6, & Fig. S4 (run_ablation_gamm_analysis.R)..."
"$RSCRIPT_BIN" run_ablation_gamm_analysis.R

echo ""
echo "[4/5] Physical model 1D vs. 2D (eq2_open, midday, raw) & matched 2D vs. CNN GLMMs, Table S5 (test_lateral_on_off_paired.R)..."
"$RSCRIPT_BIN" test_lateral_on_off_paired.R

echo ""
echo "[5/5] Paired 1D vs. 2D submap boxplot, Figure 7 (plot_lateral_on_off_paired_boxplot.R)..."
"$RSCRIPT_BIN" plot_lateral_on_off_paired_boxplot.R

echo ""
echo "[DONE] All 5 statistical scripts completed. Outputs saved to results/ and figures/."
