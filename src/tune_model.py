from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from tqdm import tqdm


# paths
root = Path(__file__).resolve().parents[1]
results = root / 'results'
figures = root / 'figures'
models_dir = results / 'models'
models_dir.mkdir(parents=True, exist_ok=True)
figures.mkdir(exist_ok=True)

# load data
df = pd.read_csv(root / 'data/processed/wildfire_dataset.csv', low_memory=False)
df['month'] = df['month'].astype(str)
df['date'] = pd.to_datetime(df['discovery_datetime_utc'], utc=True)
classes = ['A', 'B', 'C', 'D+']

# features
numeric = [
    'temp_max_mean_7d',
    'precipitation_sum_7d',
    'wind_speed_max_7d',
    'wind_gust_max_7d',
    'et0_sum_7d',
    'rh_min_mean_7d',
    'vpd_max_7d',
    'dry_days_7d',
    'previous_day_temp_max',
    'previous_day_rh_min',
    'latitude',
    'longitude',
    'cell_elevation_m',
]
categorical = ['state', 'month']
features = numeric + categorical

# time split
df = df.sort_values('date').reset_index(drop=True)
other = df['date'] < pd.Timestamp('2025-01-01', tz='UTC')
test = df['date'] >= pd.Timestamp('2025-01-08', tz='UTC')
X_other = df.loc[other, features]
X_test = df.loc[test, features]

# targets
le = LabelEncoder().fit(classes)
tasks = {
    'four class': {
        'y_other': le.transform(df.loc[other, 'size_class']),
        'y_test': le.transform(df.loc[test, 'size_class']),
        'scoring': 'f1_macro',
        'average': 'macro',
    },
    'binary': {
        'y_other': df.loc[other, 'size_class'].isin(['C', 'D+']).astype(int).values,
        'y_test': df.loc[test, 'size_class'].isin(['C', 'D+']).astype(int).values,
        'scoring': 'f1',
        'average': 'binary',
    },
}


# preprocessor
def get_preprocessor():
    return ColumnTransformer([
        ('numeric', StandardScaler(), numeric),
        ('categorical', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical),
    ])


# models and parameter sets
models = {
    'logistic regression': (
        LogisticRegression,
        {'solver': 'saga', 'class_weight': 'balanced', 'max_iter': 2000},
        {'logisticregression__C': np.logspace(-3, 3, 7),
         'logisticregression__l1_ratio': [0, 1]},
    ),
    'decision tree': (
        DecisionTreeClassifier,
        {'class_weight': 'balanced'},
        {'decisiontreeclassifier__max_depth': [1, 3, 5, 10, 20, 30]},
    ),
    'random forest': (
        RandomForestClassifier,
        {'n_estimators': 100, 'class_weight': 'balanced', 'n_jobs': -1},
        {'randomforestclassifier__max_depth': [3, 10, 30, None],
         'randomforestclassifier__max_features': [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]},
    ),
    'xgboost': (
        xgboost.XGBClassifier,
        {'learning_rate': 0.1, 'colsample_bytree': 0.9, 'n_jobs': -1},
        {'max_depth': [3, 5, 10, 20, 30],
         'reg_lambda': np.logspace(-2, 4, 4),
         'subsample': [0.5, 0.9]},
    ),
}

# cv settings
nr_states = 3
tscv = TimeSeriesSplit(n_splits=4)

# progress bar
cv_rows = []
summary_rows = []
test_rows = []
n_fits = sum(len(ParameterGrid(m[2])) for m in models.values()) * tscv.n_splits * nr_states * len(tasks)
pbar = tqdm(total=n_fits, unit='fit')
# tuning loop
for task, t in tasks.items():
    y_other, y_test, average = t['y_other'], t['y_test'], t['average']
    final_models = {name: [] for name in models}
    best_params = {name: [] for name in models}
    val_scores = {name: np.zeros(nr_states) for name in models}
    for i in range(nr_states):
        state_models = {}
        for name, (model, fixed, param_grid) in models.items():
            pbar.set_description(f'{task} | {name} | random state {i + 1}')
            # xgboost with early stopping
            if name == 'xgboost':
                pg = ParameterGrid(param_grid)
                train_score = np.zeros(len(pg))
                val_score = np.zeros(len(pg))
                val_std = np.zeros(len(pg))
                n_trees = np.zeros(len(pg))
                for p in range(len(pg)):
                    params = pg[p]
                    fold_train, fold_val, fold_trees = [], [], []
                    for train_idx, val_idx in tscv.split(X_other):
                        prep = get_preprocessor()
                        X_train_prep = prep.fit_transform(X_other.iloc[train_idx])
                        X_val_prep = prep.transform(X_other.iloc[val_idx])
                        y_train, y_val = y_other[train_idx], y_other[val_idx]
                        # class weights from the training fold only
                        labels = np.unique(y_train)
                        class_weight = dict(zip(labels, compute_class_weight('balanced', classes=labels, y=y_train)))
                        XGB = model(**fixed, n_estimators=10000, random_state=42 * i)
                        XGB.set_params(**params, early_stopping_rounds=50)
                        XGB.fit(X_train_prep, y_train, sample_weight=compute_sample_weight(class_weight, y_train),
                                eval_set=[(X_val_prep, y_val)],
                                sample_weight_eval_set=[compute_sample_weight(class_weight, y_val)],
                                verbose=False)
                        fold_train.append(f1_score(y_train, XGB.predict(X_train_prep), average=average))
                        fold_val.append(f1_score(y_val, XGB.predict(X_val_prep), average=average))
                        fold_trees.append(XGB.best_iteration)
                        pbar.update(1)
                    train_score[p] = np.mean(fold_train)
                    val_score[p] = np.mean(fold_val)
                    val_std[p] = np.std(fold_val)
                    n_trees[p] = np.mean(fold_trees)
                best = np.argmax(val_score)
                params = dict(pg[best], n_estimators=int(n_trees[best]) + 1)
                best_model = make_pipeline(get_preprocessor(), model(**fixed, **params, random_state=42 * i))
                best_model.fit(X_other, y_other, xgbclassifier__sample_weight=compute_sample_weight('balanced', y_other))
                best_score = val_score[best]
                cv = pd.DataFrame({'params': list(pg), 'mean_train_score': train_score,
                                   'mean_test_score': val_score, 'std_test_score': val_std})
            # grid search
            else:
                pipe = make_pipeline(get_preprocessor(), model(**fixed, random_state=42 * i))
                grid = GridSearchCV(pipe, param_grid=param_grid, scoring=t['scoring'],
                                    cv=tscv, return_train_score=True)
                grid.fit(X_other, y_other)
                pbar.update(len(ParameterGrid(param_grid)) * tscv.n_splits)
                params = grid.best_params_
                best_model = grid.best_estimator_
                best_score = grid.best_score_
                cv = pd.DataFrame(grid.cv_results_)[['params', 'mean_train_score', 'mean_test_score', 'std_test_score']]
            # cv scores
            cv.insert(0, 'random_state', 42 * i)
            cv.insert(0, 'model', name)
            cv.insert(0, 'task', task)
            cv_rows.append(cv)
            final_models[name].append(best_model)
            best_params[name].append(params)
            val_scores[name][i] = best_score
            state_models[name] = (best_score, best_model)
            tqdm.write(f'{task} | {name} | random state {i + 1}: best {params}, validation {best_score:.3f}')
        # test only the model selected by cv
        selected = max(state_models, key=lambda n: state_models[n][0])
        best_model = state_models[selected][1]
        row = {'task': task, 'random_state': 42 * i, 'selected_model': selected,
               'val_score': state_models[selected][0],
               'test_score': f1_score(y_test, best_model.predict(X_test), average=average)}
        if task == 'binary':
            row['test_ap'] = average_precision_score(y_test, best_model.predict_proba(X_test)[:, 1])
        test_rows.append(row)
        tqdm.write(f"{task} | random state {i + 1}: selected {selected}, test {row['test_score']:.3f}")
    # cv summary
    for name in models:
        summary_rows.append({'task': task, 'model': name, 'best_params': best_params[name],
                             'val_mean': val_scores[name].mean(), 'val_std': val_scores[name].std()})
        # save models
        file = open(models_dir / f"{task.replace(' ', '_')}_{name.replace(' ', '_')}.save", 'wb')
        pickle.dump((final_models[name], X_test, y_test), file)
        file.close()

    # baseline
    base_val = []
    for train_idx, val_idx in tscv.split(X_other):
        if task == 'four class':
            y_base = np.full(len(val_idx), np.bincount(y_other[train_idx]).argmax())
        else:
            y_base = np.ones(len(val_idx), dtype=int)
        base_val.append(f1_score(y_other[val_idx], y_base, average=average))
    if task == 'four class':
        y_base = np.full(len(y_test), np.bincount(y_other).argmax())
    else:
        y_base = np.ones(len(y_test), dtype=int)
    summary_rows.append({'task': task, 'model': 'baseline', 'best_params': None,
                         'val_mean': np.mean(base_val), 'val_std': 0})
    row = {'task': task, 'random_state': None, 'selected_model': 'baseline', 'val_score': np.mean(base_val),
           'test_score': f1_score(y_test, y_base, average=average)}
    if task == 'binary':
        row['test_ap'] = y_test.mean()
    test_rows.append(row)
pbar.close()

# save results
pd.concat(cv_rows).to_csv(results / 'tune_cv_results.csv', index=False)
summary = pd.DataFrame(summary_rows)
summary.to_csv(results / 'tune_summary.csv', index=False)
test_scores = pd.DataFrame(test_rows)
test_scores.to_csv(results / 'tune_test_scores.csv', index=False)
print(summary.drop(columns='best_params').to_string(index=False))
print(test_scores.to_string(index=False))
# test mean and std of the selected models
for task in tasks:
    sub = test_scores[(test_scores['task'] == task) & (test_scores['selected_model'] != 'baseline')]
    print(f"{task}: test {sub['test_score'].mean():.3f} +/- {sub['test_score'].std(ddof=0):.3f}")

# cv score figure
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, task, ylabel in zip(axes, tasks, ['CV macro F1', 'CV F1 of C/D+']):
    sub = summary[summary['task'] == task]
    ax.bar(range(len(sub)), sub['val_mean'], yerr=sub['val_std'], capsize=4)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub['model'], rotation=30, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(f'cross validation on 2020-2024: {task}')
plt.tight_layout()
plt.savefig(figures / 'tune_cv_scores.png', dpi=300)
plt.close()
