"""Offline regression tests for stopped/masked/disabled/unknown state handling."""
import json
from unittest.mock import Mock

import pandas as pd
import pytest

from rootwise import final, redis_holdout, service_state


def state(active='inactive', result='success', file_state='enabled', load='loaded', sub='dead'):
    return {
        'LoadState': load, 'UnitFileState': file_state, 'ActiveState': active,
        'SubState': sub, 'Result': result, 'ExecMainStatus': '0', 'ExecMainCode': '1',
    }


@pytest.mark.parametrize('props,action,masked,disabled', [
    (state(active='active'), 'active', False, False),
    (state(active='active',file_state='disabled'), 'active', False, True),
    (state(active='inactive',file_state='disabled'), 'stopped', False, True),
    (state(active='inactive'), 'stopped', False, False),
    (state(active='inactive',file_state='masked',load='masked'), 'masked', True, False),
    (state(active='inactive',file_state='masked-runtime',load='masked'), 'masked', True, False),
    (state(active='active',file_state='masked'), 'active', True, False),
    (state(active='failed', result='exit-code'), 'diagnose', False, False),
    (state(active='failed', result='exit-code', file_state='disabled'), 'diagnose', False, True),
    (state(active='activating'), 'unknown', False, False),
    (state(active='inactive',result='exit-code'), 'unknown', False, False),
    (state(active='inactive',load='not-found'), 'unknown', False, False),
])
def test_state_gate(props, action, masked, disabled):
    got = service_state.assess_status(props)
    assert got['action'] == action
    assert got['masked'] is masked
    assert got['disabled'] is disabled


def test_clean_stop_not_claimed_intentional():
    result = service_state.assess_status(state())
    assert 'intentional' in result['state_reason']
    assert 'cannot' in result['state_reason']


def test_systemd_status_is_read_only_and_user_scoped(monkeypatch):
    text = '\n'.join(f'{k}={v}' for k,v in state(active='inactive',file_state='disabled').items())
    captured = {}
    def runner(cmd, **kwargs):
        captured['cmd'] = cmd
        return Mock(returncode=0, stdout=text, stderr='')
    monkeypatch.setattr(service_state.subprocess,'run',runner)
    values = service_state.systemd_status('nginx')
    assert values['ActiveState'] == 'inactive'
    assert captured['cmd'][:3] == ['systemctl','--user','show']
    assert 'stop' not in captured['cmd'] and 'enable' not in captured['cmd']


@pytest.mark.parametrize('active,result,file_state,expected', [
    ('inactive','success','disabled','stopped'),
    ('inactive','success','masked','masked'),
    ('inactive','success','enabled','stopped'),
    ('active','success','disabled','normal'),
    ('activating','success','enabled','unknown'),
])
def test_final_predict_skips_ml_for_nonfailures(monkeypatch,capsys,active,result,file_state,expected):
    props = state(active=active,result=result,file_state=file_state)
    monkeypatch.setattr(service_state,'systemd_status', lambda service: props)
    def forbidden(*args,**kwargs):
        raise AssertionError('ML or journal must NOT be invoked for nonfailed service')
    monkeypatch.setattr(final,'load_model',forbidden)
    from rootwise import cross_observe
    monkeypatch.setattr(cross_observe,'capture',forbidden)
    final.predict('nginx')
    out=json.loads(capsys.readouterr().out)
    assert out['predicted_cause']==expected
    assert out['ml_invoked'] is False
    assert out['disabled'] == (file_state=='disabled')


def test_failed_unit_uses_ml(monkeypatch, capsys):
    monkeypatch.setattr(service_state,'systemd_status',lambda service:state(active='failed',result='exit-code'))
    from rootwise import cross_observe
    monkeypatch.setattr(cross_observe,'capture', lambda svc:{'service_active':0,'log_text':'bind failed'})
    class FakeModel:
        def predict(self, frame):
            assert list(frame.log_text)==['bind failed']
            return ['port_conflict']
    monkeypatch.setattr(final,'load_model', lambda: ({'pipeline':FakeModel(),
                          'algorithm':'Logistic Regression', 'training_services':['nginx','apache']},'digest'))
    final.predict('ssh')
    out=json.loads(capsys.readouterr().out)
    assert out['predicted_cause']=='port_conflict'
    assert out['ml_invoked'] is True


def test_changed_state_abstains(monkeypatch,capsys):
    states=[state(active='failed',result='exit-code'),state(active='inactive',result='success')]
    monkeypatch.setattr(service_state,'systemd_status',lambda service:states.pop(0))
    from rootwise import cross_observe
    monkeypatch.setattr(cross_observe,'capture', lambda svc:{'service_active':0,'log_text':'bind failed'})
    monkeypatch.setattr(final,'load_model', lambda: (_ for _ in ()).throw(AssertionError('no model')))
    final.predict('ssh')
    out=json.loads(capsys.readouterr().out)
    assert out['predicted_cause']=='unknown'
    assert out['ml_invoked'] is False


def test_redis_masked_no_capture_or_model(monkeypatch):
    monkeypatch.setattr(service_state,'systemd_status',lambda service:state(active='inactive',file_state='masked',load='masked'))
    monkeypatch.setattr(redis_holdout,'capture',lambda: (_ for _ in ()).throw(AssertionError('no logs')))
    monkeypatch.setattr(redis_holdout,'_frozen_model',lambda: (_ for _ in ()).throw(AssertionError('no model')))
    report=redis_holdout.predict()
    assert report['predicted_cause']=='masked'
    assert report['ml_invoked'] is False


def test_redis_active_but_ping_fails_unknown(monkeypatch):
    monkeypatch.setattr(service_state,'systemd_status',lambda service:state(active='active'))
    monkeypatch.setattr(redis_holdout,'ping_current',lambda:False)
    report=redis_holdout.predict()
    assert report['predicted_cause']=='unknown'
    assert report['ml_invoked'] is False


def test_history_evaluator_unchanged():
    # Existing controlled dataset (normal/failed) evaluation remains comparable.
    class FakeModel:
        def predict(self,frame):return ['config_fault','port_conflict']
    frame=pd.DataFrame({'service_active':[1,0,0], 'log_text':['up','bad option','bind failed']})
    assert list(final.diagnose_dataframe(FakeModel(),frame))==['normal','config_fault','port_conflict']
