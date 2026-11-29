from rootwise.nginx_lab import render_config
from rootwise.nginx_train import nginx_rule
import pandas as pd


def test_nginx_valid_configuration_has_loopback_port():
    cfg = render_config(19080)
    assert 'listen 127.0.0.1:19080;' in cfg
    assert 'daemon off' not in cfg


def test_nginx_config_fault_variants():
    for variant in ('unknown_directive','bad_port','bad_arguments'):
        cfg = render_config(19081, 'config_fault', variant)
        assert cfg != render_config(19081)


def test_nginx_rules_baseline():
    assert nginx_rule(pd.Series({'log_text':'nginx: [emerg] unknown directive "notreal"', 'service_active':0})) == 'config_fault'
    assert nginx_rule(pd.Series({'log_text':'bind() to 127.0.0.1:19080 failed (98: Address already in use)', 'service_active':0})) == 'port_conflict'
    assert nginx_rule(pd.Series({'log_text':'service initialization','service_active':1})) == 'normal'
