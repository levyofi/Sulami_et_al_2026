# Coupled 1D / 2D Physical Ground-Temperature Model

A one-dimensional Noah-MP-derived surface energy balance per 15.6 cm pixel, initialized with 24 h antecedent ERA5-Land spin-up (`1` pass; `SPINUP_CYCLES = 1`), optionally coupled to lateral heat exchange across shadow margins:

1. **Neutral-stability floor on turbulent exchange coefficients** (`ADV_MODE` / floor in [`final_physical_model.jl`](final_physical_model.jl)): prevents spurious windless stagnation in small isolated shadows surrounded by heated sand.
2. **Advected near-surface air layer** (`L_g = 1.0 m` and `L_e = 2.5 m` at `2 m/s`, scaled by wind speed within `0.5x–2.0x`, surface-air resistance ratio `phi = 3.0`): solved via an implicit upwind march along flight wind direction over `20` damped fixed-point iterations (`ADV_RELAX = 0.25`) per timestep.

Full equations and symbol definitions are provided in [`docs/model_description.tex`](docs/model_description.tex) and [`docs/lateral_model_equations_and_code.md`](docs/lateral_model_equations_and_code.md).

## Contents

| Path | Description |
|---|---|
| `final_physical_model.jl` | Core solver. `LATERAL=off` runs the 1D column model; `LATERAL=on` enables coupled 2D lateral heat exchange. |
| `scripts/evaluate_errors.py` | Scores predicted `.tif` rasters against the exact 437,449 stride-sampled bare-ground pixels in the CNN's 30% 50 m test blocks (`eq2_open` open-ground-centered per main-text Eq. 2, and `none` raw uncentered), and builds `matched_2d_vs_cnn_27submaps.csv`. |
| `scripts/plot_comparison.py` | Generates paired comparison boxplots and PSF-blurred shade-edge transects. |
| `scripts/plot_schematic.py` | Generates Figure 4 (`schematic_lateral_vs_no_lateral.png`). |
| `scripts/plot_lateral_detail_graphs.py`, `scripts/plot_code_flowchart.py`, `scripts/plot_flowchart_simple.py`, `scripts/plot_flowchart_plain.py` | Supporting physical-model diagrams and quantitative response profiles. |
| `scripts/demo_s3/` | Stage-dump solver and plotting script for Supplementary Figure S5 (`plot_lateral_demo.py`). |

## Run Commands

Forcing CSVs (10 test-flight `met_data/`, `24hr_weather_files/`, and `relevant_station_data.csv`) are included under `data/physical_model_forcing/`. Use `reproduce.sh` to run the full module cleanly:

```bash
# Regenerate Fig. 4 schematic and run 1D/2D Julia solver on the 2 bundled sample test flights
./code/physical_model/reproduce.sh

# Regenerate Fig. 4 schematic only (skip Julia solver)
./code/physical_model/reproduce.sh --skip-julia

# Full 10-flight 1D & 2D run + unified 30% test-block evaluation (requires full flight archive + data/cache/)
./code/physical_model/reproduce.sh --all-flights --base-data-dir /path/to/all_flights --eval
```

Or invoke individual scripts directly (`BASE_DATA_DIR` defaults to `data/submaps_cropped/`):

```bash
# Test immediately on the two sample test flights included in data/submaps_cropped/
FLIGHTS=Zeelim_23.9.19_0610,Zeelim_23.9.19_1510 JULIA_NUM_THREADS=8 LATERAL=off julia --startup-file=no code/physical_model/final_physical_model.jl
FLIGHTS=Zeelim_23.9.19_0610,Zeelim_23.9.19_1510 JULIA_NUM_THREADS=8 LATERAL=on  julia --startup-file=no code/physical_model/final_physical_model.jl

# Evaluate on held-out test blocks and regenerate Figure 4 schematic
python code/physical_model/scripts/evaluate_errors.py
python code/physical_model/scripts/plot_schematic.py
```
