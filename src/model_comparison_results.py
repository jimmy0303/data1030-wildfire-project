#model comparison + interpritation. (RUN tune_model.py FIRST!!!!!!)

#imports
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, average_precision_score,balanced_accuracy_score,confusion_matrix,f1_score

#paths in the same layout as tune_model.py
root = Path(__file__).resolve().parents[1]
results = root / "results"
figures = root / "figures"
models_dir = results / "models"

#working with features, same as tune_model.py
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
classes = ['A','B','C','D+']
model_names = ['logistic regression', 'decision tree', 'random forest', 'xgboost']

#same as model tuning with edits
tasks = {
    'four class': {
        'average': 'macro', 'labels': classes, 'ylabel': 'macro F1', 'baseline': 0 
    },
    'binary': {'average': 'binary', 'labels': ['A/B', 'C/D+'], 'ylabel': 'F1 of C/D+', 'baseline': 1  
    },
}

#settings for SHAP
task_intrp = 'four class'
class_intrp = 3

def model_load(task,name):
    #loading outputs of tune_model (lec 20+edits)
    file = open(models_dir / f"{task.replace(' ', '_')}_{name.replace(' ', '_')}.save", 'rb')
    final_models, X_test, y_test = pickle.load(file)
    file.close()
    return final_models, X_test, y_test

def original_ftr(ftr):
    #gets original name of features back (turns onehot names back to original)
    ftr = ftr.split('__')[1]
    for c in categorical:
        if ftr.startswith(c + '_'):
            return c
    return ftr

#1. CV scores
#get best parameter for each random state, then get the mean and std of that.
cv = pd.read_csv(results / 'tune_cv_results.csv')
best_cv = cv.loc[cv.groupby(['task', 'model', 'random_state'])['mean_test_score'].idxmax()]
cv_summary = best_cv.groupby(['task', 'model']).agg(
    cv_mean=('mean_test_score', 'mean'),
    cv_std=('std_test_score', 'mean'),
    cv_std_states=('mean_test_score', 'std'),
).reset_index()
summary = pd.read_csv(results / 'tune_summary.csv')  #for the baseline cv score
print('CV scores (best parameters of each random state, averaged)')
print(cv_summary.to_string(index=False))
print()

#figures for the above (mean +- the std for each model)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (task, t) in zip(axes, tasks.items()):
    sub = cv_summary[cv_summary['task'] == task].set_index('model').loc[model_names]
    baseline_score = summary.loc[(summary['task'] == task) & (summary['model'] == 'baseline'), 'val_mean'].iloc[0]
    ax.bar(range(len(sub)), sub['cv_mean'], yerr=sub['cv_std'], capsize=4)
    ax.axhline(baseline_score, color='gray', linestyle='--', label='baseline')
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(model_names, rotation=30, ha='right')
    ax.set_ylabel(f"CV {t['ylabel']}")
    ax.set_title(f'4 fold time series CV on 2020-2024: {task}')
    ax.legend()
plt.tight_layout()
plt.savefig(figures / 'final_cv_scores.png', dpi=300)
plt.close()

#2. test scores for 2025, every model, 3 random states + baseline
rows = []
for task, t in tasks.items():
    average = t['average']
    for name in model_names:
        final_models, X_test, y_test = model_load(task, name)
        for i in range(len(final_models)):
            y_test_pred = final_models[i].predict(X_test)
            row = {'task': task, 'model': name, 'random_state': 42 * i,
                   'f1': f1_score(y_test, y_test_pred, average=average),
                   'accuracy': accuracy_score(y_test, y_test_pred),
                   'balanced_accuracy': balanced_accuracy_score(y_test, y_test_pred)}
            if task == 'binary':
                row['average_precision'] = average_precision_score(y_test, final_models[i].predict_proba(X_test)[:, 1])
            rows.append(row)
    y_base = np.full(len(y_test), t['baseline'])
    row = {'task': task, 'model': 'baseline', 'random_state': 0,
           'f1': f1_score(y_test, y_base, average=average),
           'accuracy': accuracy_score(y_test, y_base),
           'balanced_accuracy': balanced_accuracy_score(y_test, y_base)}
    if task == 'binary':
        row['average_precision'] = y_test.mean()
    rows.append(row)
    t['X_test'], t['y_test'] = X_test, y_test

#mean,std of the models on the random states, + merge with cv score
pd_test_scores = pd.DataFrame(rows)
pd_test_summary = pd_test_scores.drop(columns='random_state').groupby(['task', 'model'], sort=False).agg(['mean', 'std'])
pd_test_summary.columns = ['_'.join(c) for c in pd_test_summary.columns]
pd_test_summary = pd_test_summary.reset_index()
pd_test_summary = pd_test_summary.merge(cv_summary, on=['task', 'model'], how='left')
pd_test_summary.to_csv(results / 'final_test_scores.csv', index=False)
print('2025 test scores (mean and std over 3 random states)')
print(pd_test_summary.round(3).to_string(index=False))
print()

#3. for each task, what is the best model? (chosen from cv score).
#comparing improvement vs baseline, and seeing performance compared to the 2nd best model. 
best_models = {}
for task, t in tasks.items():
    sub = cv_summary[cv_summary['task'] == task].sort_values('cv_mean', ascending=False)
    name = sub['model'].iloc[0]
    second_name = sub['model'].iloc[1]
    best_states = best_cv[(best_cv['task'] == task) & (best_cv['model'] == name)]
    i = int(np.argmax(best_states['mean_test_score'].values))
    final_models, X_test, y_test = model_load(task, name)
    best_models[task] = {'name': name, 'model': final_models[i]}

    temp_test = pd_test_summary[pd_test_summary['task'] == task].set_index('model')
    improvement = temp_test.loc[name, 'f1_mean'] - temp_test.loc['baseline', 'f1_mean']
    print(f'{task}: best model is {name}')
    print(f"   test {t['ylabel']} = {temp_test.loc[name, 'f1_mean']:.3f} +/- {temp_test.loc[name, 'f1_std']:.3f}, "
          f"baseline = {temp_test.loc['baseline', 'f1_mean']:.3f}")
    print(f"   improvement over baseline = {improvement:.3f}, "
          f"which is {improvement / sub['cv_std'].iloc[0]:.1f} cv fold stds")
    print(f"   cv gap to {second_name} = {sub['cv_mean'].iloc[0] - sub['cv_mean'].iloc[1]:.3f}, "
          f"cv fold std = {sub['cv_std'].iloc[0]:.3f}")
    print(f"   test accuracy = {temp_test.loc[name, 'accuracy_mean']:.3f} (baseline {temp_test.loc['baseline', 'accuracy_mean']:.3f}), "
          f"balanced accuracy = {temp_test.loc[name, 'balanced_accuracy_mean']:.3f} "
          f"(baseline {temp_test.loc['baseline', 'balanced_accuracy_mean']:.3f})")
print()

#confusion matrix of best models (2025), (lec 12 + edits). each row = recall of that class
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (task, t) in zip(axes, tasks.items()):
    y_test_pred = best_models[task]['model'].predict(t['X_test'])
    cm = confusion_matrix(t['y_test'], y_test_pred, normalize='true')
    disp = ConfusionMatrixDisplay(cm, display_labels=t['labels'])
    disp.plot(ax=ax, values_format='.2f', cmap='Blues', colorbar=False)
    ax.set_xlabel('predicted size class')
    ax.set_ylabel('true size class')
    ax.set_title(f"2025 test: {task}, {best_models[task]['name']}")
plt.tight_layout()
plt.savefig(figures / 'final_cm.png', dpi=300)
plt.close()


#4. The global feature importances of best model (the 4 methods mentioned in the lectures)
t = tasks[task_intrp]
best_model = best_models[task_intrp]['model']
name = best_models[task_intrp]['name']
X_test, y_test, average = t['X_test'], t['y_test'], t['average']
prep = best_model[0]  #fitted preprocessor
clf = best_model[-1]  #fitted classifier
ftrs = prep.get_feature_names_out()  #36 columns after one hot encoding
short_ftrs = np.array([f.split('__')[1] for f in ftrs])  #without 'numeric__' etc, for plots
ftr_names = X_test.columns  #15 raw features

#method 1: permutation importance (lec 20 + edits) f1 instead of accuracy
np.random.seed(42)
nr_runs = 10
perm_scores = np.zeros([len(ftr_names), nr_runs])

test_score = f1_score(y_test, best_model.predict(X_test), average=average)
print('test score = ', np.around(test_score, 3))
print('test baseline = ', np.around(f1_score(y_test, np.full(len(y_test), t['baseline']), average=average), 3))
for i in range(len(ftr_names)):
    print('shuffling ' + str(ftr_names[i]))
    f1_scores = []
    for j in range(nr_runs):
        X_test_shuffled = X_test.copy()
        X_test_shuffled[ftr_names[i]] = np.random.permutation(X_test[ftr_names[i]].values)
        f1_scores.append(f1_score(y_test, best_model.predict(X_test_shuffled), average=average))
    print('   shuffled test score:', np.around(np.mean(f1_scores), 3), '+/-', np.around(np.std(f1_scores), 3))
    perm_scores[i] = f1_scores

#boxplot of feature importances
order = np.argsort(np.mean(perm_scores, axis=1))[::-1]
plt.rcParams.update({'font.size': 11})
plt.figure(figsize=(6, 5))
plt.boxplot(perm_scores[order].T, tick_labels=ftr_names[order], orientation='horizontal')
plt.axvline(test_score, label='test score')
plt.title('Permutation Importances (test set)')
plt.xlabel(f"{t['ylabel']} with perturbed feature")
plt.legend()
plt.tight_layout()
plt.savefig(figures / 'final_permutation_importance.png', dpi=300)
plt.close()
perm_importances = pd.Series(test_score - np.mean(perm_scores, axis=1), index=ftr_names)  #drop in score

#method 2: xgboost importance (lec 20)
#weight = total_gain = weight (number of splits on a feature) * gain (average performance gain) (plotted)

if hasattr(clf, 'get_booster'):
    booster = clf.get_booster()
    for importance_type in ['weight', 'gain', 'total_gain']:
        importance_dict = booster.get_score(importance_type=importance_type)
        model_importances = np.array([importance_dict.get(f'f{k}', 0) for k in range(len(ftrs))])
        print(importance_type, 'top 5:', short_ftrs[np.argsort(model_importances)[::-1][:5]].tolist())
    importance_label = 'XGBoost total gain'  #total_gain is the last one in the loop
else:
    #if the best model is a random forest / tree instead
    model_importances = clf.feature_importances_
    importance_label = 'mean decrease in impurity'
print()

#bar plot of the top 10
order = np.argsort(model_importances)
plt.figure(figsize=(6, 4))
plt.barh(np.arange(10), model_importances[order[-10:]])
plt.yticks(np.arange(10), short_ftrs[order[-10:]])
plt.xlabel(importance_label)
plt.title(f'{name} importance')
plt.tight_layout()
plt.savefig(figures / 'final_model_importance.png', dpi=300)
plt.close()

#method 3: mean absolute shap (lec 21 + edits)
explainer = shap.TreeExplainer(clf)
X_test_trans = prep.transform(X_test)
print(np.shape(X_test_trans))
sample = np.random.choice(len(X_test), size=1000, replace=False)
shap_values = explainer.shap_values(X_test_trans[sample])
print(np.shape(shap_values))  # = (fires, features, classes)

#sum over classes, then mean
if shap_values.ndim == 3:
    shap_summary = np.mean(np.sum(np.abs(shap_values), axis=2), axis=0)
else:
    shap_summary = np.mean(np.abs(shap_values), axis=0)
order = np.argsort(shap_summary)

plt.figure(figsize=(6, 4))
plt.barh(short_ftrs[order[-10:]], shap_summary[order[-10:]])
plt.xlabel('mean(|SHAP value|), summed over classes')
plt.title(f'{name} mean |SHAP|')
plt.tight_layout()
plt.savefig(figures / 'final_shap_importance.png', dpi=300)
plt.close()

#summary plot for class D+ (lec 21),
class_shap_values = shap_values[:, :, class_intrp] if shap_values.ndim == 3 else shap_values
shap.summary_plot(class_shap_values, X_test_trans[sample], feature_names=short_ftrs, max_display=15, show=False)
plt.title(f"SHAP values for class {t['labels'][class_intrp]}")
plt.tight_layout()
plt.savefig(figures / 'final_shap_summary.png', dpi=300)
plt.close()

#shap dependence plot (lec 21 + edits): temperature vs its shap value, colored by humidity
ftr1 = 'numeric__previous_day_temp_max'
ftr2 = 'numeric__previous_day_rh_min'
indx1 = np.argwhere(ftrs == ftr1)[0, 0]
indx2 = np.argwhere(ftrs == ftr2)[0, 0]
plt.figure(figsize=(5, 3))
plt.scatter(X_test_trans[sample, indx1], class_shap_values[:, indx1], c=X_test_trans[sample, indx2], s=5)
plt.ylabel(f"SHAP value ({t['labels'][class_intrp]})")
plt.xlabel(ftr1 + ' (standardized)')
plt.colorbar(label=ftr2)
plt.tight_layout()
plt.savefig(figures / 'final_shap_dependence.png', dpi=300)
plt.close()

#do the 3 methods agree? one hot columns added back into state / month, then rank correlation
raw_ftrs = [original_ftr(f) for f in ftrs]
pd_importances = pd.DataFrame({
    'permutation': perm_importances,
    'model_specific': pd.Series(model_importances, index=ftrs).groupby(raw_ftrs).sum(),
    'mean_abs_shap': pd.Series(shap_summary, index=ftrs).groupby(raw_ftrs).sum(),
})
for method in ['permutation', 'model_specific', 'mean_abs_shap']:
    pd_importances[f'{method}_rank'] = pd_importances[method].rank(ascending=False).astype(int)
pd_importances = pd_importances.sort_values('mean_abs_shap_rank')
pd_importances.to_csv(results / 'final_feature_importance.csv')
print(pd_importances.round(4).to_string())
print()
print('spearman rank correlation between methods')
print(pd_importances[['permutation', 'model_specific', 'mean_abs_shap']].corr(method='spearman').round(2))
print()


#5. explaining one prediction with SHAP (lec 21 + edits)
y_test_proba = best_model.predict_proba(X_test)
y_test_pred = np.argmax(y_test_proba, axis=1)
candidates = np.where((y_test == class_intrp) & (y_test_pred == class_intrp))[0]
index = candidates[np.argmax(y_test_proba[candidates, class_intrp])]

index_shap_values = explainer.shap_values(X_test_trans[[index]])
index_shap_values = index_shap_values[0, :, class_intrp] if index_shap_values.ndim == 3 else index_shap_values[0]
expected_value = np.atleast_1d(explainer.expected_value)
expected_value = expected_value[class_intrp] if len(expected_value) > 1 else expected_value[0]

print('explained fire: test row', index)
print(X_test.iloc[index].to_string())
print('true class:', t['labels'][y_test[index]], ' predicted class:', t['labels'][y_test_pred[index]])
print('predicted probabilities:', {c: round(float(p), 3) for c, p in zip(t['labels'], y_test_proba[index])})
print(f'SHAP reference value = {expected_value:.3f}, model output = {expected_value + index_shap_values.sum():.3f} (log odds)')
contributions = pd.Series(index_shap_values, index=short_ftrs).sort_values()
print('features pushing it lower:')
print(contributions.head(5).round(3).to_string())
print('features pushing it higher:')
print(contributions.tail(5)[::-1].round(3).to_string())

#force plot (lec 21)
ftr_values_shown = X_test_trans[index].copy()
ftr_values_shown[:len(numeric)] = X_test.iloc[index][numeric].values
shap.force_plot(expected_value, index_shap_values, features=np.round(ftr_values_shown, 1), feature_names=short_ftrs,
                matplotlib=True, show=False, text_rotation=30)
plt.savefig(figures / 'final_shap_force.png', dpi=300, bbox_inches='tight')
plt.close()
