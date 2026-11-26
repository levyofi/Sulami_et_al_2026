# Deep Learning and Energy-Balance Modeling Reveal How Surrounding Terrain and Lateral Heat Exchange Shape Desert Ground Temperatures

_Idan Sulami, Alon Itzkovitch, Michael R. Kearney, Moni Shahar, and Ofir Levy_

This repository (`rev_1` branch) accompanies the revised manuscript and provides the complete, consolidated pipeline to reproduce all deep-learning models, 1D vs. coupled 2D physical model runs, unified test-block evaluations, statistical analyses, residual diagnostics, and publication figures (Figures 1–7, Supplementary Figures S1–S5, and Tables 1 and S1–S5).

## Repository Structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── reproduce_results.sh        # Top-level runner invoking all module reproduce.sh scripts & verify_repo.py
├── models/                     # All 27 trained FullResDilatedCNN checkpoints (9 sizes x 3 seeds, 55,729 params each)
├── figures/                    # Final manuscript (Figs. 1–7) and supplementary (Figs. S1–S5) figures
├── data/
│   ├── desert_maps.csv         # Exact 33-flight catalog (23 train, 10 test; Table S1) & thermal calibration stats (Fig. S2)
│   ├── sample_rgb/             # Representative 15 cm RGB orthophoto submap for Fig. S1 (23 Sep 2019, 14:10)
│   ├── submaps_cropped/        # 3 sample 15 cm drone flights (full 33-flight archive to be deposited on acceptance)
│   ├── metadata/               # 50 m UTM split manifest, training-only normalization stats, flight meteorology
│   ├── physical_model_forcing/ # Test-flight station data, 24 h antecedent ERA5-Land spin-up, and logger CSV
│   ├── dnn_evaluation_outputs/ # CNN 9-tile scaling & midday ablation evaluation tables
│   ├── physical_model_outputs/ # Unified 30% test-block 1D vs. 2D physical-model & matched 2D-vs-CNN tables
│   └── statistical_tests/      # Plateau breakpoint & consecutive-contrast summaries
└── code/
    ├── verify_repo.py          # End-to-end verification: 55,729 params, 27 checkpoints, rasters, & key paper numbers
    ├── data_preparation/       # GeoTIFF -> 50 m spatial split -> verified caches -> stride-5 indices
    ├── dnn_model/              # Fixed-capacity dilated CNN training, evaluation, and architecture/dilation figures
    ├── ablation/               # Midday spatial layer permutations and component ablation workers
    ├── physical_model/         # 1D vs. coupled 2D energy-balance solver (Julia), unified evaluator, & figure scripts
    ├── statistical_analysis/   # GAMM, plateau GLMM, ablation GAMM, lateral & 2D-vs-CNN GLMMs, & DHARMa checks (R)
    └── figures/                # Scripts for Fig. 2 (multi-scale tiles) and Figs. S1–S2 (site RGB & calibration)
```

## Key Findings Reproduced by This Repository

1. **Capacity Control & Midday Plateau Scale (Sec. 3.1, Fig. 5, Table S2)**: `FullResDilatedCNN` holds **55,729** trainable parameters constant across all 9 tile widths (`0.15 m` to `12.15 m`, at `0.15 m/pixel`). Expanding tile width to `4.65 m` cuts midday shaded-ground MSE by **58.9%** (`5.56` to `2.28 °C²`; lower in all 27 shaded submaps; `-56.8%` already by `2.25 m`) versus **20.7%** on midday open sand (`1.87` to `1.48 °C²`; 22 of 30 submaps). Across `N = 27` midday shaded submaps, a quadratic-plateau GLMM places saturation at **`X_0 = 2.18 m`** tile width (`14.5 px`; `95% CI: 1.73–2.70 m`, roughly `0.9–1.4 m` from the target pixel), corroborated by Holm-adjusted consecutive contrasts and the GAMM first-derivative threshold (`2.10 m`). At low sun angles, open-sand error did not decrease with tile width (`p >= 0.49`) and shaded-ground error declined only weakly in the morning (`p = 0.051`) and at the widest `7–12.15 m` tiles in the evening (`p < 0.001`).
2. **Spatial Predictors & Readout Structure at Midday (Sec. 3.2, Fig. 6, Fig. S4, Table S3)**: Permuting incoming solar radiation (`+65.8%`, `p < 0.001`), skyview factor (`+20.0%`, `p = 0.030`), binary shade (`+12.0%`, `p = 0.011`), and obstacle height (`+10.6%`, `p = 0.011`) significantly degrades accuracy, whereas permuting TGI (`+5.7%`, `p = 0.14`) or zeroing weather (`-4.0%`, `p = 0.062`) is non-significant. Removing tile-wide average/maximum summary pooling increases MSE by **`+51.8%`** (`p < 0.001`).
3. **1D vs. Coupled 2D Physical Model & Direct CNN Comparison (Sec. 3.3, Fig. 7, Table S5)**: Evaluated on the exact same `437,449` stride-sampled bare-ground pixels in the CNN's 30% `50 x 50 m` test blocks (`N = 50` open, `N = 47` shaded submaps; `27` midday shaded), adding neutral-stability turbulent mixing and `0.4–1.4 m` upwind warm-air advection lowers centered (Eq. 2) shaded-ground MSE in **41 of 47 submaps (`87.2%`)**, cutting estimated MSE by **`-54.9%`** (GLMM MSE ratio `= 0.451`, `95% CI: 0.358–0.568`, `p < 0.001`; mean MSE `7.78 -> 3.96 °C²`; bias `-1.80 -> -0.61 °C`) while leaving open-ground MSE nearly unchanged (`0.848`, `p = 0.14`). Improvement holds in the midday-only subset (`MSE ratio = 0.515`, `p < 0.001`), on raw uncentered temperatures (`MSE ratio = 0.626`, `p < 0.001`), and across the 8 non-calibration flights (`34/37` shaded submaps, `6.87 -> 3.13 °C²`). Directly comparing the 2D physical model against the `4.65 m` CNN on the exact same `27` midday shaded submaps (`8,273` pixels) shows lower CNN error in `23/27` submaps (`2.65 ± 1.68` vs. `4.88 ± 3.50 °C²`; GLMM ratio `= 0.558`, `p < 0.001`).

## Reproduce All Tables and Figures

| Paper Item | Script | Command / Output |
|---|---|---|
| Full repository verification | `code/verify_repo.py` | `python code/verify_repo.py` |
| Fig. 2 (Multi-scale tiles) | `code/figures/Figure_2_tiles.py` | `python code/figures/Figure_2_tiles.py` |
| Fig. 3 (CNN architecture) | `code/dnn_model/plot_architecture_figure.py` | `python code/dnn_model/plot_architecture_figure.py figures/Figure_3.png` |
| Fig. 4 (Physical schematic) | `code/physical_model/scripts/plot_schematic.py` | `python code/physical_model/scripts/plot_schematic.py` |
| Fig. 5 & Table S2 (Diurnal GAMM) | `code/statistical_analysis/run_paper_statistical_analysis.R` | `Rscript code/statistical_analysis/run_paper_statistical_analysis.R` |
| Plateau GLMM & Contrasts (Sec. 3.1) | `code/statistical_analysis/statistical_plateau_analysis.R` | `Rscript code/statistical_analysis/statistical_plateau_analysis.R` |
| Fig. 6, Fig. S4, Table S3 (Ablations) | `code/statistical_analysis/run_ablation_gamm_analysis.R` | `Rscript code/statistical_analysis/run_ablation_gamm_analysis.R` |
| Fig. 7 & Table S5 (1D vs. 2D & 2D vs. CNN GLMMs) | `code/statistical_analysis/test_lateral_on_off_paired.R` + `plot_lateral_on_off_paired_boxplot.R` | Run sequentially via `Rscript` |
| Fig. S1 & Fig. S2 (RGB submap & calibration) | `code/figures/Figure_S1_S2_site_and_calibration.py` | `python code/figures/Figure_S1_S2_site_and_calibration.py` |
| Fig. S3 (Dilation & padding stages) | `code/dnn_model/plot_dilation_padding_stages.py` | `python code/dnn_model/plot_dilation_padding_stages.py figures/figure_dilation_padding_stages.png` |
| Fig. S5 (Edge-cell evolution) | `code/physical_model/scripts/demo_s3/run_demo.sh` | Requires `Zeelim_23.9.19_1610` & `1410` rasters; plots `plot_lateral_demo.py` |

## Full Reproduction Steps

### One-Command Master Runner

Reproduce all self-contained statistical tables (Tables S2, S3, S5), DHARMa diagnostics, and publication figures (Figs. 2–7, S1–S4), and verify exact agreement with manuscript numbers:

```bash
./reproduce_results.sh              # R statistical suite + Python figures + verify_repo.py
./reproduce_results.sh --with-julia # Also run Julia 1D/2D solver on the 2 bundled sample flights
```

### Per-Module Reproduce Scripts

Each analysis directory provides its own standalone `reproduce.sh` script (run with `--help` for options):

```bash
./code/data_preparation/reproduce.sh --raw-dir /path/to/all_33_flights  # 50 m split, caches, normalization, indices
./code/dnn_model/reproduce.sh                                           # Verify 27 checkpoints + Figs. 3 & S3 (--eval/--ablation/--retrain)
./code/physical_model/reproduce.sh                                      # Fig. 4 + 1D/2D Julia solver (--all-flights --eval for full 10 flights)
./code/statistical_analysis/reproduce.sh                                # All 5 R scripts: Tables S2, S3, S5; Figs. 5–7, S4; DHARMa
```

### Individual Commands

1. **Statistical Analyses & Publication Figures** (R packages: `dplyr`, `tidyr`, `lubridate`, `stringr`, `mgcv`, `ggeffects`, `glmmTMB`, `emmeans`, `car`, `ggplot2`, `ggpubr`, `DHARMa`):
   ```bash
   cd code/statistical_analysis
   Rscript run_paper_statistical_analysis.R
   Rscript statistical_plateau_analysis.R
   Rscript run_ablation_gamm_analysis.R
   Rscript test_lateral_on_off_paired.R
   Rscript plot_lateral_on_off_paired_boxplot.R
   ```
2. **Python Figures & Repository Verification (`pip install -r requirements.txt`)**:
   ```bash
   python code/verify_repo.py
   python code/figures/Figure_2_tiles.py
   python code/figures/Figure_S1_S2_site_and_calibration.py
   python code/dnn_model/plot_architecture_figure.py figures/Figure_3_reproduced.png
   python code/dnn_model/plot_dilation_padding_stages.py figures/figure_dilation_padding_stages.png
   python code/physical_model/scripts/plot_schematic.py
   ```
3. **CNN Evaluation, Ablations, & Retraining**:
   After generating/placing `data/cache/` from GeoTIFF rasters (via `code/data_preparation/`):
   ```bash
   python code/dnn_model/run_9tile_3seed_sweep.py              # retrain all 27 models & evaluate
   python code/dnn_model/evaluate_on_test_blocks.py            # score saved checkpoints in models/
   python code/ablation/run_parallel_inference_ablation.py     # run midday permutations & ablations
   ```
4. **Physical 1D / 2D Energy-Balance Model (Julia + Python)**:
   Run directly on the included sample flights or point `BASE_DATA_DIR` to the full 10-test-flight archive:
   ```bash
   FLIGHTS=Zeelim_23.9.19_0610,Zeelim_23.9.19_1510 JULIA_NUM_THREADS=8 LATERAL=off julia --startup-file=no code/physical_model/final_physical_model.jl
   FLIGHTS=Zeelim_23.9.19_0610,Zeelim_23.9.19_1510 JULIA_NUM_THREADS=8 LATERAL=on  julia --startup-file=no code/physical_model/final_physical_model.jl
   python code/physical_model/scripts/evaluate_errors.py       # score on CNN 30% test-block pixels & build matched 2D-vs-CNN CSV
   ```
