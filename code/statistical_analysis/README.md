# Statistical Analysis

## Goal
Tests our hypotheses on the spatial tile width at which surrounding terrain improves ground-temperature predictions across microhabitats and times of day, evaluates each spatial predictor layer and network component at midday, tests coupled 2D lateral heat exchange versus the 1D physical baseline, and compares the 2D physical model directly against the 4.65 m CNN on matched midday shaded submaps.

## Input (`code/statistical_analysis/data/`)
- `per_submap_rmse_reanchored_self_anchored.csv`: Submap-level self-anchored prediction errors across all nine tile widths (`1x1` to `81x81` pixels, `0.15 m` to `12.15 m`), microhabitats (`open` sand and `shade`d ground), and times of day (`morning`, `midday`, `evening`).
- `inference_ablation_submaps.csv`: Submap-level midday prediction errors across all nine tile widths for the intact baseline CNN, five permuted spatial map layers, and three ablated network configurations.
- `errors_per_submap.csv`: Paired submap-level prediction errors for the physical model without (1D) and with (2D coupled) lateral heat exchange evaluated on the exact same 437,449 stride-sampled bare-ground pixels in the CNN's 30% 50 m test blocks (`eq2_open` open-ground-centered per Eq. 2, and `none` raw uncentered).

## Output (`code/statistical_analysis/results/` & `figures/`)
Statistical CSV tables, AIC model comparisons (Tables S2–S3), physical-model and matched 2D-vs-CNN GLMM summaries (Table S5), unconditional `DHARMa` residual diagnostics (`dharma_diagnostics_summary.csv`), and publication Figures 5, 6, 7, and S4.

## Quick Reproduce

Run all five R scripts in sequence directly from the repository root (no external data required):

```bash
./code/statistical_analysis/reproduce.sh
```

## Scripts & Execution Order
All scripts run independently from `code/statistical_analysis/` via `Rscript`:

1. **`run_paper_statistical_analysis.R`**: Fits 8 candidate Gamma-log GAMMs using `mgcv::bam` with flight random intercepts and per-submap factor smooths (`s(model_size, submap_hab, bs = "fs", k = 5, m = 1)`), exports Table S2 AICs, paired submap Wilcoxon checks, `>= 50`-pixel and pixel-weighted sensitivity checks, unconditional `DHARMa` diagnostics, and Figure 5 (`figures/Figure_4_diurnal_gamm_scaling_self_anchored.png`).
2. **`statistical_plateau_analysis.R`**: Fits five candidate plateau/non-plateau GLMMs (`glmmTMB`), profile-likelihood breakpoint CI (`X_0 = 14.5 px / 2.18 m`), Holm-adjusted consecutive contrasts, GAMM first-derivative threshold (`14.0 px / 2.10 m`), and unconditional `DHARMa` diagnostics.
3. **`run_ablation_gamm_analysis.R`**: Fits pairwise midday ablation GAMMs with flight, submap, and `submap x condition` random intercepts plus paired Wilcoxon checks, exports Table S3 and `DHARMa` diagnostics, and generates Figure 6 (`figures/Figure 6.png`) and Supplementary Figure S4 (`figures/Figure_final_model_architecture_CI.png`).
4. **`test_lateral_on_off_paired.R`**: Fits the paired Gamma-log GLMMs (`glmmTMB`) for centered all-flight (`eq2_open`), midday-only (`eq2_open_midday`), raw uncentered (`none`), and the direct pixel-matched 2D-vs-CNN (`4.65 m`) comparison across the 27 midday shaded submaps, plus paired Wilcoxon/sign tests, the 8 non-calibration flights check, and unconditional `DHARMa` diagnostics (Table S5).
5. **`plot_lateral_on_off_paired_boxplot.R`**: Generates Figure 7 (`figures/Figure_lateral_on_off_paired_boxplot.pdf/.png`).
