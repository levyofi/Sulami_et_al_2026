# Capacity-Controlled Dilated CNN (`FullResDilatedCNN`)

## Overview
- **Architecture (`model.py`)**: 6-layer full-resolution dilated CNN (3x3 kernels; dilations `1, 1, 2, 4, 8, 16`; zero padding matching each dilation) with 32 channels, `GroupNorm(8)`, `GELU`, FiLM weather conditioning from 8 station variables, center-pixel + tile-mean + tile-max readout, and a direct raw center-pixel skip connection (**55,729 trainable parameters at every tile width from `1x1` to `81x81` pixels**, `0.15 m` to `12.15 m` at `0.15 m/pixel`).
- **Pretrained checkpoints (`models/`)**: All 27 trained checkpoints (`best_reanchored_size_{1,5,9,15,21,31,47,63,81}_l1_50_50_seed_{0,1,2}.pth`) are included in `models/`.
- **Self-anchored evaluation protocol**: Predictions and observations are centered per submap on flat bare open sand (`height < 0.20 m`, `shade == 0`) so within-submap spatial contrast skill is isolated from flight-wide meteorological offsets (`266,250` midday target pixels; `437,449` across all 10 test flights).

## Quick Reproduce

```bash
# Verify 55,729 constant params & all 27 checkpoints + regenerate Fig. 3 & Fig. S3
# (automatically runs held-out test-block evaluation if data/cache/verified_testset.pkl exists)
./code/dnn_model/reproduce.sh

# Explicitly run test-block evaluation and midday ablations (requires data/cache/)
./code/dnn_model/reproduce.sh --eval --ablation

# Retrain all 27 models from scratch (requires GPU & data/cache/verified_trainset.pkl)
./code/dnn_model/reproduce.sh --retrain
```

## Retrain All 27 Models (9 Tile Widths x 3 Seeds)
Requires caches built by `code/data_preparation/` (`data/cache/verified_trainset.pkl`, `data/cache/train_val_eligible_indices_stride5.pkl`, and `data/metadata/normalization_stats.json`):
```bash
python code/dnn_model/run_9tile_3seed_sweep.py
```
Or train a single tile width and seed:
```bash
python code/dnn_model/trainer.py --size 31 --seed 0 --loss_type l1_50_50 --epochs 200 --patience 30
```

## Evaluate Saved Checkpoints on Held-Out Test Blocks
Requires `data/cache/verified_testset.pkl` (or `--testset_pkl`) and `data/cache/test_eligible_indices_stride5.pkl`:
```bash
python code/dnn_model/evaluate_on_test_blocks.py --models_dir models --results_dir results/dnn_model
```

## Architecture & Dilation Figures
```bash
python code/dnn_model/plot_architecture_figure.py figures/Figure_3_architecture.png
python code/dnn_model/plot_dilation_padding_stages.py figures/figure_dilation_padding_stages.png
```
