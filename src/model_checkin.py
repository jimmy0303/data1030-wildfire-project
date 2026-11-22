from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


root = Path(__file__).resolve().parents[1]
results = root / 'results'
figures = root / 'figures'
results.mkdir(exist_ok=True)
figures.mkdir(exist_ok=True)

df = pd.read_csv(root / 'data/processed/wildfire_dataset.csv', low_memory=False)
dates = pd.to_datetime(df['discovery_datetime_utc'], utc=True)
df['month'] = df['month'].astype(str)
classes = ['A', 'B', 'C', 'D+']

# use weather, location, and season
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

# leave seven days between the years used for each set
train = dates < pd.Timestamp('2024-01-01', tz='UTC')
validation = (
    (dates >= pd.Timestamp('2024-01-08', tz='UTC'))
    & (dates < pd.Timestamp('2025-01-01', tz='UTC'))
)
test = dates >= pd.Timestamp('2025-01-08', tz='UTC')

splits = df[['fire_id', 'discovery_datetime_utc']].copy()
splits['split'] = 'gap_before_validation'
splits.loc[dates >= pd.Timestamp('2025-01-01', tz='UTC'), 'split'] = 'gap_before_test'
splits.loc[train, 'split'] = 'training'
splits.loc[validation, 'split'] = 'validation'
splits.loc[test, 'split'] = 'reserved_test'
splits.to_csv(results / 'checkin_split.csv', index=False)

X_train = df.loc[train, features]
y_train = df.loc[train, 'size_class']
X_val = df.loc[validation, features]
y_val = df.loc[validation, 'size_class']

print('rows in each set:')
print(splits['split'].value_counts().to_string())
print('\nclass counts:')
print(pd.DataFrame({
    'training': y_train.value_counts().reindex(classes),
    'validation': y_val.value_counts().reindex(classes),
}).to_string())

# fit the scaler and encoder on training data only
preprocessor = ColumnTransformer([
    ('numeric', StandardScaler(), numeric),
    ('categorical', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical),
])
model = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(
        C=1,
        l1_ratio=0,
        class_weight='balanced',
        max_iter=2000,
        random_state=42,
    )),
])
model.fit(X_train, y_train)
prediction = model.predict(X_val)

# compare with always choosing the most common training class
baseline = DummyClassifier(strategy='most_frequent')
baseline.fit(X_train, y_train)
baseline_prediction = baseline.predict(X_val)

score_rows = []
report_rows = []
for name, predicted in [
    ('logistic regression', prediction),
    ('majority baseline', baseline_prediction),
]:
    scores = {
        'model': name,
        'validation_rows': len(y_val),
        'macro_f1': f1_score(y_val, predicted, labels=classes, average='macro', zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(y_val, predicted),
        'accuracy': accuracy_score(y_val, predicted),
    }
    recalls = recall_score(y_val, predicted, labels=classes, average=None, zero_division=0)
    for label, recall in zip(classes, recalls):
        scores['recall_' + label] = recall
    score_rows.append(scores)

    report = classification_report(
        y_val, predicted, labels=classes, output_dict=True, zero_division=0,
    )
    for label in classes + ['macro avg', 'weighted avg']:
        report_rows.append({'model': name, 'class': label, **report[label]})

score_table = pd.DataFrame(score_rows)
score_table.to_csv(results / 'checkin_scores.csv', index=False)
pd.DataFrame(report_rows).to_csv(results / 'checkin_classification_report.csv', index=False)
print('\nvalidation scores:')
print(score_table.to_string(index=False))

predictions = df.loc[validation, ['fire_id']].copy()
predictions['true'] = y_val
predictions['pred'] = prediction
predictions['baseline'] = baseline_prediction
predictions.to_csv(results / 'checkin_predictions.csv', index=False)

feature_rows = [
    ('temp_max_mean_7d', 'numeric', 'degrees C', 'recent heat'),
    ('precipitation_sum_7d', 'numeric', 'mm', 'recent rain'),
    ('wind_speed_max_7d', 'numeric', 'm/s', 'wind that may affect fire spread'),
    ('wind_gust_max_7d', 'numeric', 'm/s', 'short periods of strong wind'),
    ('et0_sum_7d', 'numeric', 'mm', 'recent water demand from the air'),
    ('rh_min_mean_7d', 'numeric', '%', 'recent humidity'),
    ('vpd_max_7d', 'numeric', 'kPa', 'how dry the air was'),
    ('dry_days_7d', 'numeric', 'days', 'days with less than 1 mm of rain'),
    ('previous_day_temp_max', 'numeric', 'degrees C', 'heat on the day before discovery'),
    ('previous_day_rh_min', 'numeric', '%', 'humidity on the day before discovery'),
    ('latitude', 'numeric', 'degrees north', 'fire location'),
    ('longitude', 'numeric', 'degrees east', 'fire location'),
    ('cell_elevation_m', 'numeric', 'm', 'height at the weather request location'),
    ('state', 'categorical', 'state code', 'broad differences between locations'),
    ('month', 'categorical', 'month number', 'season of discovery'),
]
pd.DataFrame(feature_rows, columns=['feature', 'type', 'unit', 'reason']).to_csv(
    results / 'checkin_features.csv', index=False,
)

# each row shows the share of one true class
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_val,
    prediction,
    labels=classes,
    display_labels=classes,
    normalize='true',
    values_format='.2f',
    cmap='Blues',
    colorbar=False,
    ax=ax,
)
ax.set_xlabel('Predicted size class')
ax.set_ylabel('True size class')
ax.set_title('2024 validation: logistic regression\nShare within each true class')
fig.tight_layout()
fig.savefig(figures / 'checkin_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close(fig)
