"""Offline unit tests for cross-service research design and real configs."""
from pathlib import Path
import pandas as pd
import pytest
from rootwise.cross_lab import (
    SERVICES, SCENARIOS, nginx_config, apache_config, ssh_config,
    get_command, unit_name, render_config,
)
from rootwise.cross_observe import normalize_log
from rootwise.cross_train import make_pipeline, evaluate, rule_predict, grouped_split, CLASSES


def test_service_lab_configuration_isolation():
    p = Path('/home/example/runtime/cross_service/nginx')
    configs = [nginx_config(p, 19301, 'normal', 0),
               apache_config(p, 19411, 'normal', 0),
               ssh_config(p, 19521, 'normal', 0)]
    assert '127.0.0.1:19301' in configs[0]
    assert '127.0.0.1:19411' in configs[1]
    assert 'ListenAddress 127.0.0.1' in configs[2]
    assert 'PermitRootLogin no' in configs[2]
    for name, config in zip(SERVICES, configs):
        assert ' /etc/' not in config
        assert '127.0.0.1' in config
        assert name in unit_name(name)


def test_real_fault_variants_change_configuration():
    p = Path('/tmp/rootwise-unit')
    for service in SERVICES:
        good = render_config(service, p, 19588, 'normal', 0)
        for variant in (0, 1, 2):
            bad = render_config(service, p, 19588, 'config_fault', variant)
            assert good != bad


def test_normalization_masks_identity_ports_paths_and_run_ids():
    text = normalize_log(['nginx: bind failed 127.0.0.1:19321 /home/test/a.conf at line 12'])
    assert 'nginx' not in text and '19321' not in text and '/home/' not in text
    assert 'bind failed' in text


def test_crossservice_models_do_not_use_source_labels_or_ids():
    pipe = make_pipeline('combined', 'Linear SVM', 1.)
    numeric = pipe.named_steps['pre'].transformers[1][2]
    assert not {'root_cause','run_id','service_source','window_index','sample_time'} & set(numeric)
    assert pipe.named_steps['pre'].transformers[0][2] == 'log_text'


def test_stratified_incident_split_keeps_independent_experiments():
    rows=[]
    for source in ('nginx','apache'):
        for label in CLASSES:
            for n in range(8):
                run=f'{source}_{label}_{n}'
                for k in range(3):
                    rows.append({'service_source':source, 'run_id':run,'root_cause':label,'log_text':label,'service_active':int(label=='normal')})
    frame=pd.DataFrame(rows)
    train,test=grouped_split(frame)
    assert not set(train.run_id)&set(test.run_id)
    assert set(train.service_source) == set(test.service_source) == {'nginx','apache'}
    assert set(train.root_cause) == set(test.root_cause) == set(CLASSES)


def test_evaluation_is_incident_level():
    frame = pd.DataFrame({'run_id':['a','a','b','b','c','c'],
        'root_cause':['normal','normal','port_conflict','port_conflict','config_fault','config_fault']})
    result, incident_rows = evaluate(frame, ['normal','normal','port_conflict','port_conflict','config_fault','normal'])
    assert result['incidents'] == 3
    assert incident_rows.run_id.nunique() == 3


def test_rule_baseline_crossservice_terms():
    assert rule_predict({'log_text':'Address already in use','service_active':0}) == 'port_conflict'
    assert rule_predict({'log_text':'unknown directive','service_active':0}) == 'config_fault'
    assert rule_predict({'log_text':'startup completed','service_active':1}) == 'normal'
