"""Incident-grouped ML benchmark: rules vs log-only, metrics-only, combined ML.
No test incident participates in feature fitting or cross-validation.
"""
import json
import re
from collections import Counter
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from rootwise.common import RAW, PRIVATE, MODELS, REPORTS, ensure_dirs
from rootwise.observe import NUMERIC, LOG_NUMERIC

CLASSES = ['normal', 'config_fault', 'port_conflict', 'storage_limit']


def load_dataset():
    observed = pd.read_csv(RAW / 'observations.csv')
    labeled = pd.read_csv(PRIVATE / 'ground_truth.csv')
    if observed.empty or labeled.empty or labeled['run_id'].duplicated().any():
        raise ValueError('Dataset empty or duplicate ground truth incident IDs')
    data = observed.merge(labeled, on='run_id', validate='many_to_one')
    if data.isna().any().any():
        raise ValueError('Dataset contains missing fields; investigate failed collection')
    if sorted(data.root_cause.unique()) != sorted(CLASSES):
        raise ValueError('Dataset must contain all four planned categories')
    counts = labeled.root_cause.value_counts()
    if counts.min() < 4:
        raise ValueError('Need at least four independent incidents per class')
    return data


def pipeline_for(feature_group, model_name, c_value=1.0):
    branches = []
    if feature_group in ('logs', 'combined'):
        branches.append(('tfidf', TfidfVectorizer(ngram_range=(1,2),
                          max_features=2500, sublinear_tf=True), 'log_text'))
    if feature_group in ('metrics', 'combined'):
        cols = NUMERIC + (LOG_NUMERIC if feature_group == 'combined' else [])
        branches.append(('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ]), cols))
    if feature_group not in ('logs', 'metrics', 'combined'):
        raise ValueError(feature_group)
    clf = (LogisticRegression(C=c_value, max_iter=2000, class_weight='balanced')
           if model_name == 'Logistic Regression'
           else LinearSVC(C=c_value, class_weight='balanced', max_iter=6000))
    return Pipeline([('pre', ColumnTransformer(branches)), ('clf', clf)])


def incident_vote(y_true, y_pred, group_ids):
    df = pd.DataFrame({'id': list(group_ids), 'true': list(y_true), 'pred': list(y_pred)})
    rows = []
    for incident, group in df.groupby('id', sort=True):
        if len(set(group.true)) != 1:
            raise ValueError(f'Conflicting labels for incident {incident}')
        common = Counter(group.pred).most_common()
        # Reproducible tie breaking: alphabetical
        max_n = common[0][1]
        predicted = sorted(x for x, count in common if count == max_n)[0]
        rows.append({'run_id': incident, 'true': group.true.iloc[0], 'pred': predicted})
    return pd.DataFrame(rows)


def rule_predict(row):
    text = str(row['log_text']).lower()
    if re.search(r'address already in use|cannot assign requested address|bind.*failed', text):
        return 'port_conflict'
    if re.search(r'cannot parse listen port|invalid literal|outside allowed range', text):
        return 'config_fault'
    if re.search(r'file too large|write operation failed|file size limit', text):
        return 'storage_limit'
    if int(row['service_active']) == 1:
        return 'normal'
    return 'unknown'


def score_incidents(data, predicted):
    incidents = incident_vote(data.root_cause, predicted, data.run_id)
    labels = CLASSES + (['unknown'] if 'unknown' in set(incidents.pred) else [])
    return {
        'macro_f1': round(float(f1_score(incidents.true, incidents.pred,
                                         labels=CLASSES, average='macro', zero_division=0)), 4),
        'classification_report': classification_report(incidents.true, incidents.pred,
                              labels=CLASSES, output_dict=True, zero_division=0),
        'confusion_labels': labels,
        'confusion_matrix': confusion_matrix(incidents.true, incidents.pred,
                              labels=labels).tolist(),
        'n_test_incidents': len(incidents),
    }, incidents


def main():
    ensure_dirs()
    dataset = load_dataset()
    runs = dataset[['run_id', 'root_cause']].drop_duplicates()
    train_ids, test_ids = train_test_split(
        runs.run_id.to_numpy(), test_size=0.25, random_state=42,
        stratify=runs.root_cause.to_numpy())
    train_data = dataset[dataset.run_id.isin(train_ids)].copy()
    test_data = dataset[dataset.run_id.isin(test_ids)].copy()
    assert not set(train_data.run_id) & set(test_data.run_id)

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=21)
    records = []
    winners = {}
    for group in ('metrics', 'logs', 'combined'):
        candidates = []
        for model_name in ('Logistic Regression', 'Linear SVM'):
            for c_value in (0.1, 1.0, 10.0):
                pipe = pipeline_for(group, model_name, c_value)
                cv_scores = cross_val_score(pipe, train_data, train_data.root_cause,
                            groups=train_data.run_id, cv=cv, scoring='f1_macro')
                candidates.append((float(np.mean(cv_scores)), model_name, c_value))
        # Model selection uses DEVELOPMENT DATA ONLY.
        mean_cv, winner, c_value = max(candidates, key=lambda x: x[0])
        pipe = pipeline_for(group, winner, c_value)
        pipe.fit(train_data, train_data.root_cause)
        pred = pipe.predict(test_data)
        scores, incident_preds = score_incidents(test_data, pred)
        records.append({'features': group, 'model': winner, 'C': c_value,
                        'cv_macro_f1': round(mean_cv,4),
                        'heldout_incident_macro_f1': scores['macro_f1']})
        winners[group] = {'model': pipe, 'name': winner, 'C': c_value,
                          'scores': scores, 'incident_predictions': incident_preds}
        incident_preds.to_csv(REPORTS / f'predictions_{group}.csv', index=False)

    rules = [rule_predict(row) for _, row in test_data.iterrows()]
    rule_scores, rule_incidents = score_incidents(test_data, rules)
    records.append({'features': 'rules', 'model': 'Keyword baseline', 'C': None,
                    'cv_macro_f1': None,
                    'heldout_incident_macro_f1': rule_scores['macro_f1']})
    rule_incidents.to_csv(REPORTS / 'predictions_rules.csv', index=False)

    # Deploy the best combined-input estimator chosen by *development CV*.
    chosen = winners['combined']
    joblib.dump({'pipeline': chosen['model'], 'classes': CLASSES,
                 'features': 'combined', 'name': chosen['name'],
                 'C': chosen['C']}, MODELS / 'rootwise_model.joblib')
    result = {
        'dataset': {'incidents_total': len(runs), 'windows_total': len(dataset),
                    'development_incidents': len(train_ids),
                    'heldout_incidents': len(test_ids),
                    'classes': CLASSES,
                    'split_policy': 'stratified incident split; grouped CV on development'},
        'comparison': records,
        'heldout_confusion_combined': chosen['scores'],
        'heldout_confusion_rules': rule_scores,
        'deployed_model': {'feature_set': 'combined', 'model': chosen['name'],
                           'C': chosen['C']},
        'warning': 'Laboratory faults only. Do not generalize scores to arbitrary Linux systems.'
    }
    (REPORTS / 'results.json').write_text(json.dumps(result, indent=2))
    pd.DataFrame(records).to_csv(REPORTS / 'model_comparison.csv', index=False)
    print(pd.DataFrame(records).to_string(index=False))
    print('\nDeployment model:', chosen['name'], 'combined C=', chosen['C'])
    print('Saved:', MODELS / 'rootwise_model.joblib')
    print('Reports:', REPORTS / 'results.json')

if __name__ == '__main__':
    main()
