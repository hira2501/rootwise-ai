"""Train ONE model on Nginx+Apache; evaluate unchanged model on held-out OpenSSH.

No training, vocabulary fitting, hyperparameter tuning or threshold selection
uses SSH data. Incidents (not rows) are the independent evaluation units.
"""
import argparse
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
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from rootwise.common import MODELS, REPORTS
from rootwise.cross_experiments import paths
from rootwise.observe import NUMERIC, LOG_NUMERIC

CLASSES = ['normal', 'config_fault', 'port_conflict']
TRAIN_SOURCES = ['nginx', 'apache']
TEST_SOURCE = 'ssh'


def load_source(service):
    observation_file, label_file = paths(service)
    if not observation_file.exists() or not label_file.exists():
        raise FileNotFoundError(f'Collect real {service} experiments before training.')
    obs = pd.read_csv(observation_file)
    truth = pd.read_csv(label_file)
    if truth.empty or obs.empty or truth.run_id.duplicated().any():
        raise ValueError(f'{service}: empty data or duplicate experiment labels')
    expected = set(CLASSES)
    if set(truth.root_cause) != expected:
        raise ValueError(f'{service}: expected classes {expected}, got {set(truth.root_cause)}')
    if truth.root_cause.value_counts().min() < 4:
        raise ValueError(f'{service}: require >=4 independent incidents per class')
    if not set(obs.run_id).issubset(set(truth.run_id)) or set(obs.run_id) != set(truth.run_id):
        raise ValueError(f'{service}: orphan or missing incident observations')
    if 'root_cause' in obs or 'scenario' in obs:
        raise ValueError('Forbidden target present in observation features')
    data = obs.merge(truth[['run_id', 'root_cause']], on='run_id', validate='many_to_one')
    if data.isna().any().any() or not (data.service_source == service).all():
        raise ValueError(f'{service}: missing evidence or invalid source metadata')
    if data.log_text.str.len().min() == 0:
        raise ValueError(f'{service}: at least one incident has empty log evidence')
    return data


def make_pipeline(kind, algorithm, c=1.0):
    if kind not in ('logs', 'metrics', 'combined'):
        raise ValueError(kind)
    branches = []
    if kind in ('logs', 'combined'):
        branches.append(('text', TfidfVectorizer(ngram_range=(1,2), max_features=3000,
                          sublinear_tf=True, token_pattern=r'(?u)\b\w\w+\b'), 'log_text'))
    if kind in ('metrics', 'combined'):
        cols = NUMERIC + (LOG_NUMERIC if kind == 'combined' else [])
        branches.append(('numbers', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ]), cols))
    if algorithm == 'Logistic Regression':
        clf = LogisticRegression(C=c, max_iter=2500, class_weight='balanced')
    elif algorithm == 'Linear SVM':
        clf = LinearSVC(C=c, class_weight='balanced', max_iter=6000)
    else:
        raise ValueError(algorithm)
    return Pipeline([('pre', ColumnTransformer(branches)), ('clf', clf)])


def rule_predict(row):
    log = str(row['log_text']).lower()
    if re.search(r'address already in use|bind\(\) failed|could not bind|bind to port.*failed|make_sock.*failed|could not create listener', log):
        return 'port_conflict'
    if re.search(r'unknown directive|unknown option|bad configuration option|invalid command|invalid port|illegal parameter|syntax error|invalid number|badoption|notaport', log):
        return 'config_fault'
    if int(row['service_active']) == 1:
        return 'normal'
    return 'unknown'


def collapse_incidents(data, guesses):
    df = pd.DataFrame({'run_id': data.run_id.to_list(), 'true': data.root_cause.to_list(), 'pred': list(guesses)})
    rows = []
    for run_id, part in df.groupby('run_id'):
        if part.true.nunique() != 1:
            raise ValueError('Contradictory incident labels')
        counts = Counter(part.pred)
        max_count = max(counts.values())
        vote = sorted(x for x, n in counts.items() if n == max_count)[0]
        rows.append({'run_id': run_id, 'true': part.true.iloc[0], 'pred': vote})
    return pd.DataFrame(rows)


def evaluate(data, guesses):
    result = collapse_incidents(data, guesses)
    labs = CLASSES + (['unknown'] if 'unknown' in set(result.pred) else [])
    report = {'incidents': len(result),
              'macro_f1': round(float(f1_score(result.true, result.pred, labels=CLASSES, average='macro', zero_division=0)), 4),
              'accuracy': round(float(accuracy_score(result.true, result.pred)), 4),
              'labels': labs,
              'confusion_matrix': confusion_matrix(result.true, result.pred, labels=labs).tolist(),
              'classification_report': classification_report(result.true, result.pred, labels=CLASSES,
                                     output_dict=True, zero_division=0)}
    return report, result


def grouped_split(data, seed=42):
    train, test = [], []
    for service in TRAIN_SOURCES:
        sub = data[data.service_source == service]
        units = sub[['run_id','root_cause']].drop_duplicates()
        train_ids, test_ids = train_test_split(units.run_id.to_numpy(), test_size=.25,
            stratify=units.root_cause.to_numpy(), random_state=seed)
        train.append(sub[sub.run_id.isin(train_ids)])
        test.append(sub[sub.run_id.isin(test_ids)])
    return pd.concat(train, ignore_index=True), pd.concat(test, ignore_index=True)


def run(ssh_test=True):
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    main_data = pd.concat([load_source(s) for s in TRAIN_SOURCES], ignore_index=True)
    train, test = grouped_split(main_data)
    if set(train.run_id) & set(test.run_id):
        raise AssertionError('Incident data leakage')
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=21)
    records, outcomes, candidates = [], {}, {}
    for kind in ('metrics','logs','combined'):
        scores = []
        for algo in ('Logistic Regression','Linear SVM'):
            for c in (.1, 1.0, 10.0):
                pipe = make_pipeline(kind, algo, c)
                folds = cross_val_score(pipe, train, train.root_cause,
                    groups=train.run_id, cv=cv, scoring='f1_macro', error_score='raise')
                scores.append((float(np.mean(folds)), algo, c))
        cv_score, algo, c = max(scores, key=lambda x: x[0])
        chosen = make_pipeline(kind, algo, c)
        chosen.fit(train, train.root_cause)
        predicted = chosen.predict(test)
        eval_known, individual = evaluate(test, predicted)
        individual.to_csv(REPORTS / f'cross_known_{kind}.csv', index=False)
        records.append({'dataset':'known_services_heldout','features':kind,'algorithm':algo,
                        'C':c,'cv_macro_f1':round(cv_score,4), 'macro_f1':eval_known['macro_f1'],
                        'n_incidents':eval_known['incidents']})
        outcomes[f'known_{kind}'] = eval_known
        candidates[kind] = {'pipeline':chosen,'algorithm':algo,'C':c}
    model = candidates['combined']
    known_rules, known_rows = evaluate(test, [rule_predict(r) for _,r in test.iterrows()])
    known_rows.to_csv(REPORTS / 'cross_known_rules.csv', index=False)
    records.append({'dataset':'known_services_heldout','features':'rules','algorithm':'Keyword baseline',
                    'C':None,'cv_macro_f1':None,'macro_f1':known_rules['macro_f1'],
                    'n_incidents':known_rules['incidents']})
    outcomes['known_rules'] = known_rules
    # Freeze the model and CV selection before looking at OpenSSH data.
    bundle = {'pipeline':model['pipeline'], 'name':model['algorithm'], 'C':model['C'],
              'training_services':TRAIN_SOURCES, 'external_service':TEST_SOURCE,
              'classes':CLASSES, 'features':'combined'}
    joblib.dump(bundle, MODELS / 'rootwise_cross_service.joblib')
    if ssh_test:
        ssh_data = load_source(TEST_SOURCE)
        predicted = model['pipeline'].predict(ssh_data)
        ext, ext_rows = evaluate(ssh_data, predicted)
        ext_rows.to_csv(REPORTS / 'cross_ssh_unseen_ml.csv', index=False)
        ext_rules, ext_rule_rows = evaluate(ssh_data, [rule_predict(r) for _,r in ssh_data.iterrows()])
        ext_rule_rows.to_csv(REPORTS / 'cross_ssh_unseen_rules.csv', index=False)
        records += [
            {'dataset':'unseen_ssh_NO_RETRAIN','features':'combined','algorithm':model['algorithm'],
             'C':model['C'], 'cv_macro_f1':None,'macro_f1':ext['macro_f1'], 'n_incidents':ext['incidents']},
            {'dataset':'unseen_ssh_NO_RETRAIN','features':'rules','algorithm':'Keyword baseline',
             'C':None, 'cv_macro_f1':None,'macro_f1':ext_rules['macro_f1'], 'n_incidents':ext_rules['incidents']},
        ]
        outcomes['ssh_external_ml'] = ext
        outcomes['ssh_external_rules'] = ext_rules
    pd.DataFrame(records).to_csv(REPORTS / 'cross_service_comparison.csv', index=False)
    (REPORTS / 'cross_service_results.json').write_text(json.dumps({
        'question':'Does one model trained on real Nginx and Apache faults transfer to an unseen OpenSSH service?',
        'design':'Nginx and Apache grouped train/CV/held-out; OpenSSH 100% external test, no retraining or tuning.',
        'training_incidents':train.run_id.nunique(), 'known_test_incidents':test.run_id.nunique(),
        'training_services':TRAIN_SOURCES, 'test_service':TEST_SOURCE if ssh_test else None,
        'selected_combined_model':{'name':model['algorithm'], 'C':model['C']},
        'results':outcomes,
        'limitations':'Only three categories on isolated lab instances. Logs often explicitly reveal causes; compare to rules. External performance is not general Linux coverage. Do not tune on SSH test set.'
    }, indent=2))
    print(pd.DataFrame(records).to_string(index=False))
    print('\nSaved single model: models/rootwise_cross_service.joblib')
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--skip-ssh', action='store_true', help='Provisional training only; not final unseen-service evaluation')
    a = p.parse_args()
    run(ssh_test=not a.skip_ssh)


if __name__ == '__main__':
    main()
