# Data Directory

- **`submaps_cropped/`**: Sample 15 cm drone raster bundles (`IR_s.tif`, `height_s.tif`, `shade_s.tif`, `real_solar_s.tif`, `skyview_s.tif`, `TGI_s.tif`, `meteorological_data.csv`) for three example flights (`Zeelim_23.9.19_0610`, `Zeelim_23.9.19_1510`, `Zeelim_23.9.19_1700`) enabling immediate smoke tests of data loading and the Julia physical model. The full 33-flight GeoTIFF archive will be archived in a public repository (Zenodo/Dryad) upon acceptance.
- **`metadata/`**: 50 m geographic split manifest (`spatial_split_manifest.json`/`.csv`), strict training-only z-score statistics (`normalization_stats.json`), flight metadata (`desert_maps.csv`, `met_train_test_flights.csv`), and block diagnostics.
- **`physical_model_forcing/`**: Flight meteorological forcing (`met_data/`), 24 h antecedent ERA5-Land spin-up series (`24hr_weather_files/`), and 10-minute station logger records (`relevant_station_data.csv`) for all 10 evaluation flights.
- **`dnn_evaluation_outputs/`, `physical_model_outputs/`, `ablation_outputs/`, `statistical_tests/`**: Self-contained submap-level evaluation tables used directly by `code/statistical_analysis/`.
