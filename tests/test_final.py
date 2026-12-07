"""Offline checks. Live Redis and Debian systemd tests run on user's VM."""
import inspect
import pandas as pd
import numpy as np
from rootwise.final import diagnose_dataframe, make_model, choose_model, split_known, TRAIN_SERVICES
from rootwise import redis_holdout


def test_only_approved_training_services():
    assert TRAIN_SERVICES == ('nginx', 'apache')
    assert 'redis' not in TRAIN_SERVICES and 'ssh' not in TRAIN_SERVICES


def test_gate_is_separate_from_ml():
    class Dummy:
        def predict(self, rows):
            return ['port_conflict' if 'bind' in t else 'config_fault' for t in rows.log_text]
    x = pd.DataFrame({'service_active': [1, 0, 0],
                      'log_text': ['ready', 'bad directive', 'bind failed']})
    assert list(diagnose_dataframe(Dummy(), x)) == ['normal','config_fault','port_conflict']


def test_final_classifier_uses_only_text():
    model = make_model()
    pre=model.named_steps['pre']
    assert pre.transformers[0][2] == 'log_text'
    assert pre.remainder == 'drop'
    x = pd.DataFrame({'log_text': ['unknown directive', 'bind failed',
                                     'invalid parameter','address already in use'],
                      'memory_used_pct': [1,2,3,4],
                      'root_cause': ['config_fault','port_conflict']*2})
    model.fit(x,x.root_cause)
    a=x.copy(); b=x.copy(); b['memory_used_pct']=[99]*4
    assert list(model.predict(a)) == list(model.predict(b))
    assert np.array_equal(model.named_steps['pre'].transform(a).toarray(),
                          model.named_steps['pre'].transform(b).toarray())


def test_incident_grouping_keeps_windows_together():
    rows=[]
    for service in ('nginx','apache'):
        for cls in ('normal','config_fault','port_conflict'):
            for idx in range(8):
                for window in range(3):
                    rows.append({'run_id':f'{service}-{cls}-{idx}',
                                 'service_source':service, 'root_cause':cls,
                                 'window_index':window, 'log_text':f'{cls} example',
                                 'service_active':int(cls=='normal')})
    dev,hold=split_known(pd.DataFrame(rows))
    assert not set(dev.run_id) & set(hold.run_id)
    assert dev.groupby('run_id').size().eq(3).all()
    assert hold.groupby('run_id').size().eq(3).all()


def test_redis_isolated_configs(tmp_path):
    for scenario in redis_holdout.SCENARIOS:
        for variant in range(3):
            cfg=redis_holdout._config(tmp_path,19660,scenario,variant)
            assert 'bind 127.0.0.1' in cfg
            assert 'daemonize no' in cfg and 'supervised no' in cfg
            assert 'save ""' in cfg and 'appendonly no' in cfg
            if scenario == 'config_fault':
                assert ('RootWiseRedisUnknownOption' in cfg or
                        'port notaport' in cfg or
                        'maxmemory definitely_not_a_number' in cfg)
    assert redis_holdout.PORT_MIN > 1024


def test_no_fit_in_redis_evaluator():
    src=inspect.getsource(redis_holdout)
    assert 'model.fit(' not in src
    assert 'LogisticRegression(' not in src
    assert 'rootwise_final.joblib' not in src  # imported from final, never constructed


def test_end_to_end_training_from_synthetic_incidents(tmp_path, monkeypatch):
    """Verifies file loading, grouped CV, serialization, and failure-only metrics.

    Synthetic fault patterns are NOT used or reported as real project results.
    """
    from rootwise import final
    import json
    import joblib

    def path_fn(service):
        d=tmp_path/'data'/service
        d.mkdir(parents=True,exist_ok=True)
        return d/'observations.csv',d/'ground_truth.csv'
    monkeypatch.setattr(final,'paths',path_fn)
    monkeypatch.setattr(final,'MODELS',tmp_path/'models')
    monkeypatch.setattr(final,'REPORTS',tmp_path/'reports')
    monkeypatch.setattr(final,'ARTIFACT',tmp_path/'models'/'rootwise_final.joblib')

    for service in ('nginx','apache'):
        observations, labels = [], []
        for label, text in [('normal','server started successfully'),
                            ('config_fault','unknown directive invalid option'),
                            ('port_conflict','bind address already in use')]:
            for i in range(8):
                run=f'{service}-{label}-{i}'
                labels.append({'run_id':run,'root_cause':label})
                for t in range(3):
                    observations.append({'run_id':run,'service_source':service,
                        'log_text':text,'service_active':1 if label=='normal' else 0,
                        'memory_used_pct':30+i*7,'window_index':t})
        a,b=path_fn(service)
        pd.DataFrame(observations).to_csv(a,index=False)
        pd.DataFrame(labels).to_csv(b,index=False)
    report=final.train()
    assert final.ARTIFACT.exists()
    assert report['known_end_to_end']['n_incidents']==12
    assert report['known_ml_faults_only']['n_incidents']==8
    assert report['known_end_to_end']['accuracy']==1.0
    assert 'redis' not in joblib.load(final.ARTIFACT)['training_services']


def test_adopt_rejects_model_with_host_memory(tmp_path,monkeypatch):
    from rootwise import final
    import joblib
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    models=tmp_path/'models'; models.mkdir()
    monkeypatch.setattr(final,'MODELS',models)
    monkeypatch.setattr(final,'ARTIFACT',models/'rootwise_final.joblib')
    monkeypatch.setattr(final,'REPORTS',tmp_path/'reports')
    pre=ColumnTransformer([('text',TfidfVectorizer(),'log_text'),
                           ('numbers',StandardScaler(),['memory_used_pct'])])
    pipe=Pipeline([('pre',pre),('clf',LogisticRegression())])
    x=pd.DataFrame({'log_text':['unknown option','bind failed',
                                  'wrong option','bind used'],
                    'memory_used_pct':[10,20,20,40]})
    pipe.fit(x,['config_fault','port_conflict']*2)
    joblib.dump({'pipeline':pipe,'training_services':['nginx','apache'],
                 'algorithm':'Logistic Regression'}, models/'rootwise_cross_two_stage.joblib')
    import pytest
    with pytest.raises(RuntimeError,match='host metrics'):
        final.adopt_validated_model()
    assert not final.ARTIFACT.exists()
