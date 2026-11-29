"""Cross-service evaluation and small adaptation experiment.

A previously trained demo-only model predicts Nginx incidents it never saw.
A combined model is trained on original demo incidents plus the Nginx
DEVELOPMENT incidents; Nginx held-out incident IDs stay isolated throughout.
This does not demonstrate general Linux coverage.
"""
import argparse
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split

from rootwise.common import MODELS, REPORTS
from rootwise.nginx_experiments import NG_RAW, NG_LABELS
from rootwise.train import load_dataset, pipeline_for, incident_vote

NGINX_CLASSES = ['normal', 'config_fault', 'port_conflict']
ALL_CLASSES = ['normal', 'config_fault', 'port_conflict', 'storage_limit']


def nginx_rule(row):
    txt = str(row['log_text']).lower()
    if re.search(r'address already in use|bind\(.*\).*failed|cannot bind', txt):
        return 'port_conflict'
    if re.search(r'unknown directive|invalid port|invalid parameter|invalid number of arguments|unexpected .* in |host not found in', txt):
        return 'config_fault'
    if int(row['service_active']) == 1:
        return 'normal'
    return 'unknown'


def _score(data, predictions):
    incident_df = incident_vote(data.root_cause, predictions, data.run_id)
    score = f1_score(incident_df.true, incident_df.pred, labels=NGINX_CLASSES,
                     average='macro', zero_division=0)
    return {'nginx_macro_f1': round(float(score), 4),
            'incident_accuracy': round(float(np.mean(incident_df.true == incident_df.pred)), 4),
            'n_nginx_test_incidents': len(incident_df),
            'classification_report': classification_report(
                incident_df.true, incident_df.pred, labels=NGINX_CLASSES,
                output_dict=True, zero_division=0),
            'confusion_labels': ALL_CLASSES + (['unknown'] if 'unknown' in set(incident_df.pred) else []),
            'confusion_matrix': confusion_matrix(
                incident_df.true, incident_df.pred,
                labels=ALL_CLASSES + (['unknown'] if 'unknown' in set(incident_df.pred) else [])).tolist()}, incident_df


def _load_nginx():
    if not NG_RAW.exists() or not NG_LABELS.exists():
        raise FileNotFoundError('Collect Nginx data first: python -m rootwise.nginx_experiments --repeats 8 --samples 3 --fresh')
    obs = pd.read_csv(NG_RAW)
    gt = pd.read_csv(NG_LABELS)
    if obs.empty or gt.empty or gt.run_id.duplicated().any():
        raise ValueError('Nginx dataset missing or duplicate labels')
    merged = obs.merge(gt, on='run_id', validate='many_to_one')
    if merged.isna().any().any():
        raise ValueError('Nginx observations contain missing values')
    if set(merged.root_cause.unique()) != set(NGINX_CLASSES):
        raise ValueError('Nginx dataset must cover normal/config_fault/port_conflict')
    if gt.root_cause.value_counts().min() < 4:
        raise ValueError('At least 4 Nginx incidents per class required')
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    demo_model_path = MODELS / 'rootwise_model.joblib'
    if not demo_model_path.exists():
        raise FileNotFoundError('Train original demo model first: python -m rootwise.train')
    # Trained demo-only estimator is never refit using the Nginx holdout.
    demo_model = joblib.load(demo_model_path)
    demo_data = load_dataset()
    nginx_data = _load_nginx()
    ng_runs = nginx_data[['run_id','root_cause']].drop_duplicates()
    nginx_dev_ids, nginx_test_ids = train_test_split(
        ng_runs.run_id.to_numpy(), test_size=0.25,
        stratify=ng_runs.root_cause.to_numpy(), random_state=args.seed)
    ng_dev = nginx_data[nginx_data.run_id.isin(nginx_dev_ids)].copy()
    ng_test = nginx_data[nginx_data.run_id.isin(nginx_test_ids)].copy()
    assert set(ng_dev.run_id).isdisjoint(set(ng_test.run_id))

    # Match the demo-only model's ORIGINAL development partition to limit
    # confounding from a larger number of demo incident runs.
    demo_runs = demo_data[['run_id','root_cause']].drop_duplicates()
    demo_dev_ids, _ = train_test_split(
        demo_runs.run_id.to_numpy(), test_size=0.25,
        stratify=demo_runs.root_cause.to_numpy(), random_state=42)
    demo_dev = demo_data[demo_data.run_id.isin(demo_dev_ids)].copy()
    train_data = pd.concat([demo_dev, ng_dev], ignore_index=True)

    candidates = []
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=21)
    for model_name in ('Logistic Regression','Linear SVM'):
        for c in (0.1, 1.0, 10.0):
            model = pipeline_for('combined', model_name, c)
            cv_score = cross_val_score(model, train_data, train_data.root_cause,
                                       groups=train_data.run_id, cv=cv, scoring='f1_macro')
            candidates.append((float(np.mean(cv_score)), model_name, c))
    cv_f1, name, c = max(candidates, key=lambda row: row[0])
    adapted = pipeline_for('combined', name, c)
    adapted.fit(train_data, train_data.root_cause)

    evaluations = {}
    for label, pred in (
        ('demo_only_ml', demo_model['pipeline'].predict(ng_test)),
        ('rules', [nginx_rule(row) for _,row in ng_test.iterrows()]),
        ('demo_plus_nginx_ml', adapted.predict(ng_test))):
        score, incidents = _score(ng_test, pred)
        evaluations[label] = score
        incidents.to_csv(REPORTS / f'nginx_predictions_{label}.csv', index=False)

    bundle = {'pipeline': adapted, 'name': name,
              'features': 'combined', 'classes': ALL_CLASSES,
              'C': c, 'training_sources': ['rootwise-demo.service', 'rootwise-nginx-lab.service']}
    joblib.dump(bundle, MODELS / 'rootwise_nginx_model.joblib')
    report = {'evaluation_scope': 'NGINX only, independent held-out incidents',
              'nginx_independent_runs': len(ng_runs),
              'nginx_dev_runs': len(nginx_dev_ids),
              'nginx_test_runs': len(nginx_test_ids),
              'nginx_labels': NGINX_CLASSES,
              'demo_training_runs': len(demo_dev_ids),
              'adapted_cv_macro_f1': round(cv_f1, 4),
              'adapted_estimator': {'model': name, 'C': c},
              'evaluations': evaluations,
              'warning': ('Only 3 overlapping classes tested on a sandbox Nginx service. '
                          'This does not prove accuracy on arbitrary Nginx configurations, '
                          'on OpenSSH, or on unseen Linux faults. Do not repeatedly tune '
                          'against the held-out Nginx incidents.')}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / 'nginx_cross_service.json').write_text(json.dumps(report, indent=2))
    print('Nginx independent held-out incidents:', len(nginx_test_ids))
    for label, score in evaluations.items():
        print(f'{label:23s} Nginx macro F1={score["nginx_macro_f1"]:.4f}, accuracy={score["incident_accuracy"]:.4f}')
    print('Adapted ML:', name, 'C=', c, 'development CV macro F1=', round(cv_f1,4))
    print('Saved: models/rootwise_nginx_model.joblib')
    print('Report: reports/nginx_cross_service.json')


if __name__ == '__main__':
    main()
