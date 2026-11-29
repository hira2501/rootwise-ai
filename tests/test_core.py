from rootwise.observe import extract_run_messages
from rootwise.train import rule_predict, incident_vote, pipeline_for
import pandas as pd


def test_extract_only_matching_journal_run():
    logs = 'run=abc startup completed\nrun=def secret\nrun=abc failed to bind\n'
    assert extract_run_messages(logs, 'abc') == ['startup completed', 'failed to bind']


def test_rules():
    row = pd.Series({'log_text': 'network socket startup failed: Address already in use',
                     'service_active': 0})
    assert rule_predict(row) == 'port_conflict'


def test_incident_vote():
    out = incident_vote(['normal','normal','port_conflict'],
                        ['normal','normal','port_conflict'],['r1','r1','r2'])
    assert len(out) == 2


def test_pipeline_can_fit_minimal_log_data():
    df = pd.DataFrame({'log_text': ['server started successfully','cannot parse listen port',
                                    'address already in use', 'file too large',
                                    'service started and running', 'invalid port entry',
                                    'cannot bind occupied socket', 'write failed file too large']})
    y = ['normal','config_fault','port_conflict','storage_limit'] * 2
    model = pipeline_for('logs','Logistic Regression')
    model.fit(df, y)
    assert len(model.predict(df)) == 8
