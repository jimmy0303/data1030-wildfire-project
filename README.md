# Western U.S. wildfire size

This project studies reported wildfire size in 11 western U.S. states during 2020–2025. The dataset has 75,272 incident records and 33 columns. The target is an ordered size class derived from reported IncidentSize, not verified final burned area.

The current code uses Python 3.14.6, pandas 3.0.3, NumPy 2.4.6, scikit-learn 1.9.0, and matplotlib 3.11.0. These versions are listed in `environment.yml`. Run from the project folder:

```text
conda env create -f environment.yml
conda activate wildfire-data
python src/collect_fires.py
python src/pull_weather.py
python src/merge_weather.py
python src/model_checkin.py
```

The collection scripts reuse saved files and request only missing data. The saved data allow `merge_weather.py` and `model_checkin.py` to run without new API requests. To reproduce the existing EDA, run `python eda.py` from `src/`.

## Current model check-in

The first model uses 2020–2023 for training and January 8–December 31, 2024 for validation. January 8–December 31, 2025 is reserved for the final test. January 1–7 of 2024 and 2025 are gap periods. Each weather window uses the seven complete days before discovery, so these gaps separate the weather dates on either side of a split.

The 15 inputs are ten weather features, latitude, longitude, cell elevation, state, and month. Numeric inputs use `StandardScaler`; state and month use one-hot encoding. Both transformations are fitted on training data only. These inputs have no missing values in the saved table. `results/checkin_features.csv` lists their units and roles.

The initial logistic regression uses L2 regularization, `C=1`, balanced class weights, and random state 42. It is compared with a majority-class baseline. Macro-F1 gives each class equal weight. Accuracy, balanced accuracy, and per-class scores provide additional context. This is one fixed-parameter validation run. Cross-validation and hyperparameter tuning have not been completed, and no 2025 test predictions or scores are produced.

Reported area and final acreage contain outcome information, so they are excluded from the inputs. IDs, query metadata, and constant quality flags are also excluded. The initial feature set is limited to weather, location, and season. Discovery-time availability has not been established for the recorded cause, fuel, and landowner fields. Missing values remain in the original dataset. ERA5 is retrospective, so this is a historical evaluation rather than a verified real-time system.

## Files

`data/` contains raw and processed data and field dictionaries. `src/` contains collection, preparation, EDA, and check-in code. `figures/` contains the EDA plots and validation confusion matrix. `results/` contains validation scores, predictions, split assignments, and the model feature list. `report/Data1030.pdf` is the team's existing midterm report. `data/DATA_DICTIONARY.md` defines every final column. `data/category_values.csv` lists category meanings, and `data/raw_field_dictionary.csv` describes the original fire table.

## Sources

Fire records come from the [NIFC WFIGS API](https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Incident_Locations/FeatureServer/0). Weather comes from [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) using ERA5 from the Copernicus Climate Change Service/ECMWF. Elevation comes from [Copernicus DEM GLO-90 through Open-Meteo](https://open-meteo.com/en/docs/elevation-api). Open-Meteo data use CC BY 4.0; the MIT license applies to code, not the source data.

Preprocessing and modeling follow the [DATA1030 Fall 2026 lectures](https://github.com/BrownDSI/DATA1030-fall2026), especially lectures 9–10 and 12–16. Macro-F1 is the multiclass form of the F-score discussed in class.
