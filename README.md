# Western U.S. wildfire size

We study reported wildfire size in 11 western U.S. states from 2020 through 2025. The saved dataset contains 75,272 fires and 33 columns. Reported `IncidentSize` defines the labels for both tasks. We predict one of four size classes (A, B, C, or D+) and whether a fire reached 10 acres (C or D+).

## Reproduce the analysis

The environment pins Python 3.14.6, pandas 3.0.3, NumPy 2.4.6, scikit-learn 1.9.0, matplotlib 3.11.0, XGBoost 3.2.0, tqdm 4.70.1, and SHAP 0.52.0.

To reproduce model selection and test scores, run these commands from the project root with the saved `data/processed/wildfire_dataset.csv`:

```sh
conda env create -f environment.yml
conda activate wildfire-data
python src/tune_model.py
```

The tuning script saves the fitted models locally in `results/models/`. These files are large, so the repository excludes that folder.

To recreate the EDA figures, run `python eda.py` from `src/`. To rebuild the dataset, run `python src/collect_fires.py`, `python src/pull_weather.py`, and `python src/merge_weather.py` from the project root. The scripts reuse saved inputs when available.

## Models and evaluation

We use 15 inputs covering location, month, elevation, and weather from the seven complete days before discovery. Each training fold fits the numeric scaling and one-hot encoding. Reported size and final acreage are left out of the predictors.

We compare regularized logistic regression, decision trees, random forests, and XGBoost using four expanding time-based folds in 2020–2024 and three random seeds (0, 42, and 84). XGBoost uses early stopping. We use macro-F1 for the four-class task and F1 for the 10-acre task. The baselines predict the most common class for the four-class task and always predict C/D+ for the binary task. For each task and seed, we select the best model by CV score and evaluate that model on fires discovered from January 8, 2025 onward.

## Files

The raw data and field definitions are in `data/`. The [processed wildfire dataset](data/processed/wildfire_dataset.csv) is ready to use for modeling.

The [CV results](results/tune_cv_results.csv) and [2025 test scores](results/tune_test_scores.csv) are saved in `results/`. The [final presentation](report/Final%20Presentation.pdf) contains the updated confusion matrices and SHAP plots. The [midterm report](report/Data1030.pdf) describes the data and EDA.

`src/model_comparison_results.py`, `results/final_test_scores.csv`, and the `final_*` figures in `figures/` document the earlier comparison. That script evaluates all four model families on the test set.

## Sources

Fire records come from the [NIFC WFIGS API](https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Incident_Locations/FeatureServer/0). Weather comes from the Copernicus Climate Change Service/ECMWF ERA5 dataset via [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api). Elevation comes from [Copernicus DEM GLO-90 via Open-Meteo](https://open-meteo.com/en/docs/elevation-api). Open-Meteo data use CC BY 4.0. The MIT license covers the project code.

The preprocessing, model comparison, and interpretation follow the [DATA1030 Fall 2026 lectures](https://github.com/BrownDSI/DATA1030-fall2026).
