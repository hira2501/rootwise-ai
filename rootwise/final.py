"""RootWise AI final research release: one pipeline, trained on Nginx/Apache only.

systemd distinguishes running, cleanly inactive, masked, failed and ambiguous
unit states; only confirmed failed service log evidence reaches a binary TF-IDF ML classifier (config_fault / port_conflict). SSH is a pilot,
Redis is the fourth-service frozen evaluation. This is not production diagnosis.

    python -m rootwise.final train
    python -m rootwise.final predict --service ssh
    python -m rootwise.final redis-install
    python -m rootwise.final redis-evaluate --repeats 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from rootwise.common import BASE, MODELS, REPORTS
from rootwise.cross_experiments import paths

TRAIN_SERVICES = ('nginx', 'apache')
PILOT_SERVICE = 'ssh'
UNSEEN_SERVICE = 'redis'
CLASSES = ('normal', 'config_fault', 'port_conflict')
CAUSES = ('config_fault', 'port_conflict')
ARTIFACT = MODELS / 'rootwise_final.joblib'


def make_model(algorithm='Logistic Regression', c=1.0):
    # IMPORTANT: Exactly one feature field used by ML: normalized journal TEXT.
    # Host CPU/memory/disk, run_id, service name, timestamps and labels excluded.
    pre = ColumnTransformer([
        ('text', TfidfVectorizer(ngram_range=(1, 2), max_features=3000,
                                 sublinear_tf=True, token_pattern=r'(?u)\b\w\w+\b'),
         'log_text'),
    ], remainder='drop')
    if algorithm == 'Logistic Regression':
        clf = LogisticRegression(C=c, max_iter=2500, class_weight='balanced')
    elif algorithm == 'Linear SVM':
        clf = LinearSVC(C=c, max_iter=6000, class_weight='balanced')
    else:
        raise ValueError(algorithm)
    return Pipeline([('pre', pre), ('clf', clf)])


def load_training_source(service):
    if service not in TRAIN_SERVICES:
        raise ValueError('Training is strictly limited to Nginx and Apache.')
    obs_path, labels_path = paths(service)
    if not obs_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(f'Missing {service} observations or labels; run cross_experiments first.')
    obs = pd.read_csv(obs_path)
    labels = pd.read_csv(labels_path)
    needed_obs = {'run_id', 'service_source', 'log_text', 'service_active'}
    needed_labels = {'run_id', 'root_cause'}
    if not needed_obs.issubset(obs) or not needed_labels.issubset(labels):
        raise ValueError(f'{service}: input columns missing')
    if not len(obs) or not len(labels) or labels.run_id.duplicated().any():
        raise ValueError(f'{service}: empty or duplicated labels')
    if set(labels.root_cause) != set(CLASSES) or labels.root_cause.value_counts().min() < 4:
        raise ValueError(f'{service}: require >=4 incidents of each known class')
    if set(obs.run_id) != set(labels.run_id) or not (obs.service_source == service).all():
        raise ValueError(f'{service}: mismatched incident IDs or service sources')
    if 'root_cause' in obs.columns or 'scenario' in obs.columns:
        raise ValueError('Target leakage: labels must be in private/ground_truth.csv only')
    data = obs.merge(labels[['run_id', 'root_cause']], on='run_id', validate='many_to_one')
    if data[['log_text', 'service_active', 'root_cause']].isna().any().any():
        raise ValueError(f'{service}: missing evidence')
    if data.log_text.astype(str).str.len().min() == 0:
        raise ValueError(f'{service}: blank journal text')
    return data


def split_known(data, seed=42):
    dev, hold = [], []
    for service in TRAIN_SERVICES:
        frame = data[data.service_source == service]
        incidents = frame[['run_id', 'root_cause']].drop_duplicates()
        tr, te = train_test_split(incidents.run_id.to_numpy(), test_size=.25,
                                  stratify=incidents.root_cause.to_numpy(), random_state=seed)
        dev.append(frame[frame.run_id.isin(tr)])
        hold.append(frame[frame.run_id.isin(te)])
    development = pd.concat(dev, ignore_index=True)
    holdout = pd.concat(hold, ignore_index=True)
    if set(development.run_id) & set(holdout.run_id):
        raise AssertionError('Incident leak across development and holdout')
    return development, holdout


def diagnose_dataframe(model, frame):
    """Score controlled benchmark incidents only (inactive = injected failure).

    For live diagnosis, use predict(), which checks full systemd state first.
    """
    if not {'service_active', 'log_text'}.issubset(frame.columns):
        raise ValueError('Missing service_active or log_text')
    # State classification is NOT machine learning: source of "normal" is systemd.
    active = pd.to_numeric(frame.service_active, errors='raise').to_numpy() == 1
    result = np.empty(len(frame), dtype=object)
    result[active] = 'normal'
    if (~active).any():
        result[~active] = model.predict(frame.loc[~active])
    return result


def collapse(frame, predictions):
    rows = pd.DataFrame({'run_id': frame.run_id.to_numpy(),
                         'actual': frame.root_cause.to_numpy(),
                         'predicted': list(predictions)})
    out=[]
    for run_id, part in rows.groupby('run_id'):
        if part.actual.nunique() != 1:
            raise ValueError(f'Inconsistent label for incident {run_id}')
        counts=Counter(part.predicted)
        best = sorted(k for k,v in counts.items() if v == max(counts.values()))[0]
        out.append({'run_id': run_id, 'actual': part.actual.iloc[0], 'predicted': best})
    return pd.DataFrame(out)


def metrics(truth, prediction, classes):
    return {
        'n_incidents': int(len(truth)),
        'accuracy': float(accuracy_score(truth, prediction)),
        'macro_f1': float(f1_score(truth, prediction, labels=classes, average='macro', zero_division=0)),
        'labels': list(classes),
        'confusion_matrix': confusion_matrix(truth, prediction, labels=classes).tolist(),
        'classification_report': classification_report(truth, prediction, labels=classes,
                                                      output_dict=True, zero_division=0),
    }


def choose_model(development):
    failed = development[development.root_cause.isin(CAUSES)].copy()
    if failed.run_id.nunique() < 6:
        raise ValueError('Need at least 6 distinct failure incidents for grouped CV')
    cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=21)
    results=[]
    for algorithm in ('Logistic Regression', 'Linear SVM'):
        for c in (0.1, 1.0, 10.0):
            fold_scores=[]
            for tr, va in cv.split(failed, failed.root_cause, groups=failed.run_id):
                a, b=failed.iloc[tr], failed.iloc[va]
                pipe=make_model(algorithm,c)
                pipe.fit(a, a.root_cause)
                grouped=collapse(b, pipe.predict(b))
                fold_scores.append(float(f1_score(grouped.actual, grouped.predicted,
                                                   labels=CAUSES, average='macro', zero_division=0)))
            results.append({'algorithm': algorithm, 'C': c,
                            'cv_macro_f1': float(np.mean(fold_scores)),
                            'fold_scores': fold_scores})
    # Explicit deterministic tie rule, to avoid accidental changes to model selection.
    best=sorted(results, key=lambda r: (-r['cv_macro_f1'],
                                        0 if r['algorithm']=='Logistic Regression' else 1,
                                        abs(np.log10(r['C']))))[0]
    model=make_model(best['algorithm'], best['C'])
    model.fit(failed, failed.root_cause)
    return model,best,results


def train():
    if ARTIFACT.exists():
        raise FileExistsError(f'{ARTIFACT} already exists. Do not overwrite a frozen model.')
    data=pd.concat([load_training_source(s) for s in TRAIN_SERVICES],ignore_index=True)
    if data.run_id.groupby(data.service_source).nunique().sum()!=data.run_id.nunique():
        raise ValueError('Run IDs are duplicated between Nginx and Apache')
    dev,hold=split_known(data)
    model,best,candidates=choose_model(dev)
    test=collapse(hold, diagnose_dataframe(model,hold))
    known=metrics(test.actual,test.predicted,CLASSES)
    failed=test[test.actual.isin(CAUSES)]
    ml=metrics(failed.actual,failed.predicted,CAUSES)
    bundle={'pipeline':model, 'algorithm':best['algorithm'], 'C':best['C'],
            'training_services':list(TRAIN_SERVICES), 'feature_inputs':['log_text'],
            'prediction_method':'systemd active state + binary TF-IDF classifier',
            'development_incidents':int(dev.run_id.nunique())}
    MODELS.mkdir(exist_ok=True,parents=True); REPORTS.mkdir(exist_ok=True,parents=True)
    joblib.dump(bundle,ARTIFACT)
    report={'model_version':'rootwise-final',
            'model_sha256':hashlib.sha256(ARTIFACT.read_bytes()).hexdigest(),
            'selected_model':best, 'candidate_cv_results':candidates,
            'development_incidents':int(dev.run_id.nunique()),
            'known_holdout_incidents':int(hold.run_id.nunique()),
            'known_end_to_end':known, 'known_ml_faults_only':ml,
            'notes':['Nginx and Apache only in training and hyperparameter choice.',
                     'SSH previously used during development, so not untouched.',
                     'Redis must not be inspected or used for tuning prior to final evaluation.',
                     'ActiveState is not a functional health check.',
                     'Only two known fault causes, no abstain class.',
                     'Reused fault templates limit generalization.']}
    (REPORTS/'final_known_evaluation.json').write_text(json.dumps(report,indent=2))
    test.to_csv(REPORTS/'final_known_incidents.csv',index=False)
    print(json.dumps({'selected':best,'known_end_to_end_accuracy':known['accuracy'],
                      'known_ml_fault_macro_f1':ml['macro_f1'],
                      'model_sha256':report['model_sha256'],
                      'redis_outcome':'NOT YET MEASURED'},indent=2))
    return report


def load_model():
    if not ARTIFACT.is_file():
        raise FileNotFoundError('Train first: python -m rootwise.final train')
    bundle=joblib.load(ARTIFACT)  # Only locally trusted model files.
    if set(bundle.get('training_services',[]))!=set(TRAIN_SERVICES):
        raise RuntimeError('Invalid training services: expected only nginx and apache')
    if set(bundle['pipeline'].classes_)!=set(CAUSES):
        raise RuntimeError('Model must predict exactly two failure causes')
    return bundle, hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()


def adopt_validated_model():
    """Copy the already SSH-tested two-stage model; never refit or modify weights.

    This is the preferred migration for the user's current experiment. The
    model file must be locally trusted, trained on Nginx/Apache and logs-only.
    """
    import shutil
    source = MODELS / 'rootwise_cross_two_stage.joblib'
    if ARTIFACT.exists():
        raise FileExistsError(f'{ARTIFACT} exists; refusing to overwrite a frozen model')
    if not source.is_file():
        raise FileNotFoundError(f'No existing tested model at {source}. Use train instead.')
    old = joblib.load(source)  # Local trained model only; do not use untrusted joblib files.
    if set(old.get('training_services', [])) != set(TRAIN_SERVICES):
        raise RuntimeError('Existing model not trained exclusively on Nginx and Apache')
    pipe = old.get('pipeline')
    if pipe is None or set(getattr(pipe, 'classes_', [])) != set(CAUSES):
        raise RuntimeError('Existing model must classify exactly the two failed-service causes')
    pre = pipe.named_steps.get('pre')
    if pre is None or pre.remainder != 'drop':
        raise RuntimeError('Unrecognized feature pipeline')
    branches = [(name, columns) for name, _, columns in pre.transformers_ if name != 'remainder']
    if branches != [('text', 'log_text')]:
        raise RuntimeError(f'Refusing legacy model containing host metrics: {branches}')
    if old.get('algorithm') not in ('Logistic Regression', 'Linear SVM'):
        raise RuntimeError('Unrecognized classifier')
    MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, ARTIFACT)
    digest=hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS/'final_model_provenance.json').write_text(json.dumps({
        'source':'existing SSH-tested two-stage model',
        'source_file':source.name,
        'final_file':ARTIFACT.name,
        'sha256':digest,
        'training_services':list(TRAIN_SERVICES),
        'fitting_performed_during_adoption':False,
        'external_redis_test_used_during_adoption':False,
        'note':'Copy verified model bytes, not refitting or reselecting on SSH/Redis.'
    },indent=2)+'\n')
    print(json.dumps({'adopted':True,'algorithm':old['algorithm'],
                      'training_services':old['training_services'],
                      'model_sha256':digest,
                      'model_unchanged':True},indent=2))


def status(service):
    """Read-only state report; does not require ML model or journal history."""
    from rootwise.service_state import snapshot, service_unit
    report = snapshot(service)
    return {'service': service, 'unit': service_unit(service), **report,
            'ml_invoked': False}


def predict(service):
    """Live diagnosis: systemd gate first, ML only for confirmed failures."""
    from rootwise.service_state import snapshot, service_unit, stable_state
    before = snapshot(service)
    common = {'service': service, 'unit': service_unit(service), **before}
    if before['action'] != 'diagnose':
        mapping = {'active': 'normal', 'stopped': 'stopped',
                   'masked': 'masked', 'unknown': 'unknown'}
        payload = {**common, 'predicted_cause': mapping[before['action']],
                   'decision_source': 'systemd state assessment (NOT ML)',
                   'ml_invoked': False,
                   'normalized_journal_evidence': None,
                   'manual_recommendation': before['state_reason'],
                   'limitation': 'Stopped does not prove administrator intent; active does not prove functional health.'}
        if service == 'redis' and before['action'] == 'active':
            # A successful PING is a functional check, not a new ML diagnosis.
            from rootwise.redis_holdout import ping_current
            ping_ok = ping_current()
            payload['redis_ping_ok'] = ping_ok
            if not ping_ok:
                payload.update(predicted_cause='unknown', action='unknown',
                               manual_recommendation='systemd active but Redis PING failed; investigate functionality.')
        print(json.dumps(payload, indent=2)); return

    if service == 'redis':
        from rootwise.redis_holdout import capture
        obs = capture()
    else:
        from rootwise.cross_observe import capture
        obs = capture(service)
    after = snapshot(service)
    if not stable_state(before, after) or bool(obs['service_active']):
        print(json.dumps({**common, 'predicted_cause': 'unknown',
                          'action': 'unknown', 'ml_invoked': False,
                          'decision_source': 'systemd consistency check (NOT ML)',
                          'manual_recommendation': 'State changed while collecting evidence; rerun after it stabilizes.'},
                         indent=2))
        return

    bundle, sha = load_model()
    label = str(bundle['pipeline'].predict(pd.DataFrame([obs]))[0])
    guidance = {
        'config_fault': 'Inspect isolated lab configuration; use the relevant syntax/config checker.',
        'port_conflict': 'Inspect loopback listeners (ss -ltnp); use a free lab port.',
    }[label]
    print(json.dumps({**common, 'predicted_cause': label,
        'decision_source': 'TF-IDF ML failed-service classifier', 'ml_invoked': True,
        'algorithm': bundle['algorithm'], 'training_services': bundle['training_services'],
        'normalized_journal_evidence': str(obs['log_text'])[:1200],
        'manual_recommendation': guidance, 'model_sha256': sha,
        'limitation': 'Only config_fault or port_conflict known to ML; other failures may be forced into these classes.'},
        indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='command',required=True)
    s.add_parser('train')
    s.add_parser('adopt-validated')
    q=s.add_parser('predict');q.add_argument('--service',required=True,choices=('nginx','apache','ssh','redis'))
    st=s.add_parser('status');st.add_argument('--service',required=True,choices=('nginx','apache','ssh','redis'))
    a=s.add_parser('lab-install')
    l=s.add_parser('lab');l.add_argument('--service',required=True,choices=('nginx','apache','ssh'))
    l.add_argument('--scenario',required=True,choices=CLASSES);l.add_argument('--seed',type=int,default=0)
    s.add_parser('redis-install')
    r=s.add_parser('redis-scenario');r.add_argument('--scenario',required=True,choices=CLASSES)
    r.add_argument('--seed',type=int,default=0)
    e=s.add_parser('redis-evaluate');e.add_argument('--repeats',type=int,default=12)
    s.add_parser('model-info')
    args=p.parse_args()
    if args.command=='train':train()
    elif args.command=='adopt-validated':adopt_validated_model()
    elif args.command=='predict':predict(args.service)
    elif args.command=='status':print(json.dumps(status(args.service),indent=2))
    elif args.command=='lab-install':
        from rootwise.cross_lab import install_units
        install_units()
    elif args.command=='lab':
        from rootwise.cross_lab import set_scenario
        print(json.dumps(set_scenario(args.service,args.scenario,seed=args.seed),indent=2))
    elif args.command=='redis-install':
        from rootwise.redis_holdout import install
        install()
    elif args.command=='redis-scenario':
        from rootwise.redis_holdout import scenario
        print(json.dumps(scenario(args.scenario,seed=args.seed),indent=2))
    elif args.command=='redis-evaluate':
        from rootwise.redis_holdout import evaluate
        evaluate(repeats=args.repeats)
    elif args.command=='model-info':
        b,sha=load_model()
        print(json.dumps({'algorithm':b['algorithm'],'training_services':b['training_services'],
                          'features':b['feature_inputs'],'model_sha256':sha},indent=2))

if __name__=='__main__':main()
