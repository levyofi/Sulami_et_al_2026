# Deep Learning and Energy-Balance Modeling Reveal How Surrounding Terrain and Lateral Heat Exchange Shape Desert Ground Temperatures

_Idan Sulami, Alon Itzkovitch, Michael R. Kearney, Moni Shahar, and Ofir Levy_

This repository accompanies the revised manuscript and provides the full pipeline to reproduce all deep-learning models, 1D vs. coupled 2D physical model runs, statistical analyses, diagnostics, and publication figures.

## Repository Structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── models/                     # All 27 trained FullResDilatedCNN checkpoints (9 sizes x 3 seeds, 55,729 params each)
├── figures/                    # Final manuscript and supplementary figures
├── data/
│   ├── desert_maps.csv         # Flight catalog & train/test split
│   ├── submaps_cropped/        # 3 sample 15 cm drone flights (full 33-flight archive to be deposited on acceptance)
│   ├── metadata/               # 50 m UTM split manifest, training-only normalization stats, flight meteorology
│   ├── physical_model_forcing/ # Test-flight station data, 24 h antecedent ERA5-Land spin-up, and logger CSV
│   ├── dnn_evaluation_outputs/ # CNN 9-tile scaling & intraday ablation evaluation tables
│   ├── physical_model_outputs/ # 1D vs. 2D physical-model error tables & transects
│   └── statistical_tests/      # Plateau breakpoint & consecutive-contrast summaries
└── code/
    ├── verify_repo.py          # Smoke check: 55,729-parameter model, checkpoint loading, sample GeoTIFFs
    ├── data_preparation/       # GeoTIFF -> 50 m spatial split -> verified caches -> stride-5 indices
    ├── dnn_model/              # Fixed-capacity dilated CNN training, evaluation, and architecture/dilation figures
    ├── ablation/               # Midday spatial layer permutations and component ablation workers
    ├── physical_model/         # 1D vs. coupled 2D energy-balance solver (Julia) & figure scripts
    ├── statistical_analysis/   # GAMM, plateau GLMM, ablation GAMM, lateral GLMM, Wilcoxon & DHARMa checks (R)
    └── figures/                # Sample multi-scale tile crop visualizer
```

## Key Findings

1. **Capacity Control & Midday Plateau Scale**: `FullResDilatedCNN` holds **55,729** trainable parameters constant across all 9 tile widths (`0.15 m` to `12.15 m`, at `0.15 m/pixel`). Expanding tile width to `4.65 m` cuts midday shaded-ground MSE by **58.9%** (`5.56` to `2.28 °C²`; `p < 0.001`) versus **20.7%** on midday open sand (`1.87` to `1.48 °C²`; `p < 0.001`). Across `N = 27` midday shaded submaps, a quadratic-plateau GLMM places saturation at **`X_0 = 2.18 m`** tile width (`95% CI: 1.73–2.70 m`, roughly `0.9–1.4 m` from the target pixel). At low sun angles, open-sand error did not decrease with tile width (`p >= 0.49`) and shaded-ground error declined only at the widest `7–12.15 m` tiles (`evening paired p = 0.032`; `morning p = 0.31`).
2. **Spatial Predictors & Readout Structure at Midday**: Permuting incoming solar radiation (`+65.8%`, `p < 0.001`), skyview factor (`+20.0%`, `p = 0.030`), binary shade (`+12.0%`, `p = 0.011`), and obstacle height (`+10.6%`, `p = 0.011`) significantly degrades accuracy, whereas permuting TGI (`+5.7%`, `p = 0.14`) or zeroing weather (`-4.0%`, `p = 0.062`) is non-significant. Removing tile-wide average/maximum summary pooling increases MSE by **`+51.8%`** (`p < 0.001`).
3. **1D vs. Coupled 2D Physical Model**: Adding neutral-stability turbulent mixing and `0.4–1.4 m` upwind warm-air advection reduces shaded-ground MSE across `31` of `32` shaded submaps (**`-70.2%`** GLMM MSE reduction, `p < 0.001`; midday cold bias `-3.03 °C` reduced to `-1.24 °C`) while leaving open-ground MSE nearly unchanged (`p = 0.10`).

## Reproduce Tables and Figures

| Paper Item | Script | Command / Output |
|---|---|---|
| Quick model/data check | `code/verify_repo.py` | `python code/verify_repo.py` |
| Fig. 2 (Multi-scale tiles) | `code/figures/Figure_2_tiles.py` | `python code/figures/Figure_2_tiles.py` |
| Fig. 3 (CNN architecture) | `code/dnn_model/plot_architecture_figure.py` | `python code/dnn_model/plot_architecture_figure.py figures/Figure_3.png` |
| Fig. 4 (Physical schematic) | `code/physical_model/scripts/plot_schematic.py` | `python code/physical_model/scripts/plot_schematic.py` |
| Fig. 5, Tables S2 & S6 (Diurnal GAMM) | `code/statistical_analysis/run_paper_statistical_analysis.R` | `Rscript code/statistical_analysis/run_paper_statistical_analysis.R` |
| Plateau GLMM & Contrasts (Sec. 3.1, Table S6) | `code/statistical_analysis/statistical_plateau_analysis.R` | `Rscript code/statistical_analysis/statistical_plateau_analysis.R` |
| Fig. 6, Fig. S2, Tables S3 & S6 (Ablations) | `code/statistical_analysis/run_ablation_gamm_analysis.R` | `Rscript code/statistical_analysis/run_ablation_gamm_analysis.R` |
| Fig. 7, Tables S5 & S6 (1D vs 2D GLMM) | `code/statistical_analysis/test_lateral_on_off_paired.R` + `plot_lateral_on_off_paired_boxplot.R` | Run sequentially via `Rscript` |
| Fig. S1 (Dilation & padding stages) | `code/dnn_model/plot_dilation_padding_stages.py` | `python code/dnn_model/plot_dilation_padding_stages.py figures/figure_dilation_padding_stages.png` |
| Fig. S3 (Edge-cell evolution) | `code/physical_model/scripts/demo_s3/run_demo.sh` | Requires test-flight rasters; plots `plot_lateral_demo.py` |

## Full Reproduction Steps

1. **Statistical Analyses & Publication Figures (< 1 min, R packages: `dplyr`, `tidyr`, `lubridate`, `stringr`, `mgcv`, `ggeffects`, `glmmTMB`, `emmeans`, `ggplot2`, `ggpubr`, `DHARMa`)**:
   ```bash
   cd code/statistical_analysis
   Rscript run_paper_statistical_analysis.R
   Rscript statistical_plateau_analysis.R
   Rscript run_ablation_gamm_analysis.R
   Rscript test_lateral_on_off_paired.R
   Rscript plot_lateral_on_off_paired_boxplot.R
   ```
2. **CNN Evaluation, Ablations, & Retraining**:
   Install Python dependencies (`pip install -r requirements.txt`). After generating/placing `data/cache/` from GeoTIFF rasters (via `code/data_preparation/`):
   ```bash
   python code/dnn_model/run_9tile_3seed_sweep.py              # retrain all 27 models & evaluate
   python code/dnn_model/evaluate_on_test_blocks.py            # score saved checkpoints in models/
   python code/ablation/run_parallel_inference_ablation.py     # run midday permutations & ablations
   ```
3. **Physical 1D / 2D Energy-Balance Model (Julia + Python)**:
   Run directly on the included sample flights or point `BASE_DATA_DIR` to the full flight archive:
   ```bash
   FLIGHTS=Zeelim_23.9.19_0610,Zeelim_23.9.19_1510 JULIA_NUM_THREADS=8 LATERAL=off julia --startup-file=no code/physical_model/final_physical_model.jl
   FLIGHTS=Zeelim_23.9.19_0610,Zeelim_23.9.19_1510 JULIA_NUM_THREADS=8 LATERAL=on  julia --startup-file=no code/physical_model/final_physical_model.jl
   ```
