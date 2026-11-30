from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight


root = Path(__file__).resolve().parents[1]
results = root / 'results'
figures = root / 'figures'
results.mkdir(exist_ok=True)
figures.mkdir(exist_ok=True)

df = pd.read_csv(root / 'data/processed/wildfire_dataset.csv', low_memory=False)
dates = pd.to_datetime(df['discovery_datetime_utc'], utc=True)
df['month'] = df['month'].astype(str)
classes = ['A', 'B', 'C', 'D+']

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

# same time split as model_checkin.py, the 2025 test set is not used
train = dates < pd.Timestamp('2024-01-01', tz='UTC')
validation = (
    (dates >= pd.Timestamp('2024-01-08', tz='UTC'))
    & (dates < pd.Timestamp('2025-01-01', tz='UTC'))
)
X_train = df.loc[train, features]
X_val = df.loc[validation, features]

# four classes, and a binary target: A/B (< 10 acres) vs C/D+ (>= 10 acres)
le = LabelEncoder().fit(classes)
tasks = {
    'four class': {
        'y_train': le.transform(df.loc[train, 'size_class']),
        'y_val': le.transform(df.loc[validation, 'size_class']),
        'labels': classes,
        'average': 'macro',
    },
    'binary': {
        'y_train': df.loc[train, 'size_class'].isin(['C', 'D+']).astype(int).values,
        'y_val': df.loc[validation, 'size_class'].isin(['C', 'D+']).astype(int).values,
        'labels': ['A/B', 'C/D+'],
        'average': 'binary',
    },
}

preprocessor = ColumnTransformer([
    ('numeric', StandardScaler(), numeric),
    ('categorical', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical),
])

# model class, fixed parameters, and parameters to tune
models = {
    'logistic regression': (
        LogisticRegression,
        {'l1_ratio': 0, 'class_weight': 'balanced', 'max_iter': 2000, 'random_state': 42},
        {'C': np.logspace(-3, 3, 7)},
    ),
    'decision tree': (
        DecisionTreeClassifier,
        {'class_weight': 'balanced', 'random_state': 42},
        {'max_depth': [3, 5, 10, 20]},
    ),
    'random forest': (
        RandomForestClassifier,
        {'n_estimators': 100, 'class_weight': 'balanced', 'n_jobs': -1, 'random_state': 42},
        {'max_depth': [3, 10, 30], 'max_features': [0.3, 0.5, 0.7]},
    ),
    'xgboost': (
        xgboost.XGBClassifier,
        {'learning_rate': 0.1, 'n_jobs': -1, 'random_state': 42},
        {'max_depth': [3, 5, 10], 'n_estimators': [100, 300]},
    ),
}

rows = []
best_rows = []
best = {}
for task, t in tasks.items():
    y_train, y_val, average = t['y_train'], t['y_val'], t['average']
    # xgboost has no class_weight, so balanced sample weights are used instead
    weights = compute_sample_weight('balanced', y_train)
    best[task] = {}
    for name, (model, fixed, param_grid) in models.items():
        print(task, '-', name)
        best_score = -1
        for params in ParameterGrid(param_grid):
            clf = model(**fixed, **params)
            pipe = Pipeline([('preprocessor', preprocessor), ('model', clf)])
            if name == 'xgboost':
                pipe.fit(X_train, y_train, model__sample_weight=weights)
            else:
                pipe.fit(X_train, y_train)
            train_score = f1_score(y_train, pipe.predict(X_train), average=average)
            y_val_pred = pipe.predict(X_val)
            val_score = f1_score(y_val, y_val_pred, average=average)
            print('  ', params, round(train_score, 3), round(val_score, 3))
            rows.append({'task': task, 'model': name, 'params': params,
                         'train_f1': train_score, 'val_f1': val_score})
            if val_score > best_score:
                best_score = val_score
                best[task][name] = {'params': params, 'val_f1': val_score, 'y_val_pred': y_val_pred,
                                    'y_val_prob': pipe.predict_proba(X_val)}
        row = {'task': task, 'model': name, 'params': best[task][name]['params'], 'val_f1': best_score}
        if task == 'binary':
            row['val_average_precision'] = average_precision_score(y_val, best[task][name]['y_val_prob'][:, 1])
        best_rows.append(row)

    # baselines: majority class for four class, always C/D+ for binary
    if task == 'four class':
        baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    else:
        baseline = DummyClassifier(strategy='constant', constant=1).fit(X_train, y_train)
    row = {'task': task, 'model': 'baseline', 'params': {},
           'val_f1': f1_score(y_val, baseline.predict(X_val), average=average)}
    if task == 'binary':
        row['val_average_precision'] = y_val.mean()
    best_rows.append(row)

pd.DataFrame(rows).to_csv(results / 'base_model_scores.csv', index=False)
best_table = pd.DataFrame(best_rows)
best_table.to_csv(results / 'base_model_best.csv', index=False)
print(best_table.to_string(index=False))

# best validation score of each model
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, task, ylabel in zip(axes, tasks, ['validation macro F1', 'validation F1 of C/D+']):
    sub = best_table[best_table['task'] == task]
    ax.bar(sub['model'], sub['val_f1'])
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub['model'], rotation=30, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(f'2024 validation: {task}')
plt.tight_layout()
plt.savefig(figures / 'base_model_scores.png', dpi=300)
plt.close()

# confusion matrices of the best model of each type, normalized by true class
for task, t in tasks.items():
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (name, b) in zip(axes.ravel(), best[task].items()):
        cm = confusion_matrix(t['y_val'], b['y_val_pred'], normalize='true')
        disp = ConfusionMatrixDisplay(cm, display_labels=t['labels'])
        disp.plot(ax=ax, values_format='.2f', cmap='Blues', colorbar=False)
        ax.set_xlabel('predicted size class')
        ax.set_ylabel('true size class')
        ax.set_title(f"{name}\nF1 = {b['val_f1']:.3f}")
    plt.tight_layout()
    plt.savefig(figures / f"base_model_cm_{task.replace(' ', '_')}.png", dpi=300)
    plt.close()

# precision-recall curves for the binary task
y_val = tasks['binary']['y_val']
plt.figure(figsize=(6, 4))
for name, b in best['binary'].items():
    p, r, p_crits = precision_recall_curve(y_val, b['y_val_prob'][:, 1])
    ap = average_precision_score(y_val, b['y_val_prob'][:, 1])
    plt.plot(r, p, label=f'{name} (AP = {ap:.3f})')
plt.axhline(y_val.mean(), color='gray', linestyle='--', label=f'baseline (AP = {y_val.mean():.3f})')
plt.xlabel('recall')
plt.ylabel('precision')
plt.title('2024 validation: C/D+ vs A/B')
plt.legend()
plt.tight_layout()
plt.savefig(figures / 'base_model_pr_curve.png', dpi=300)
plt.close()
