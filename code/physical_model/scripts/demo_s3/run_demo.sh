#!/bin/bash
# Generates stage dumps and Supplementary Fig. S3 matrix plots.
# Requires flights Zeelim_23.9.19_1610 and Zeelim_23.9.19_1410 under BASE_DATA_DIR (data/submaps_cropped by default).
set -e
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../../../.. && pwd)"
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-8}
export FORCING_DIR="${FORCING_DIR:-$REPO_ROOT/data/physical_model_forcing/24hr_weather_files}"
export MET_DIR="${MET_DIR:-$REPO_ROOT/data/physical_model_forcing/met_data}"
export STATION_LOGGER="${STATION_LOGGER:-$REPO_ROOT/data/physical_model_forcing/relevant_station_data.csv}"
export DUMP_DIR="${DUMP_DIR:-/tmp/lateral_demo_dump}"
export OUT_DIR="${OUT_DIR:-/tmp/lateral_demo_pred}"
export ADV_ITERS="${ADV_ITERS:-20}"
export ADV_RELAX="${ADV_RELAX:-0.25}"
for lat in on off; do
  LATERAL=$lat FLIGHTS=Zeelim_23.9.19_1610 MAPS=3 julia --startup-file=no model_variant_demo.jl
  LATERAL=$lat FLIGHTS=Zeelim_23.9.19_1410 MAPS=5 julia --startup-file=no model_variant_demo.jl
done
python3 plot_lateral_demo.py
