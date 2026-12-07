"""RootWise AI: isolated Redis fourth-service HOLDOUT for the frozen final two-stage model.

Redis never enters training, cross-validation, model selection, or tuning.
The active/inactive gate is based on systemd. ML predicts only config_fault vs
port_conflict for inactive services. Training model is never overwritten.

Requires: sudo apt install redis-server; a working systemctl --user manager.
Run as regular user inside RootWise project:
  python -m rootwise.redis_holdout install
  python -m rootwise.redis_holdout evaluate --repeats 12
  python -m rootwise.redis_holdout scenario --scenario normal
  python -m rootwise.redis_holdout predict
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import select
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

UNIT = 'rootwise-redis-holdout.service'
PORT_MIN, PORT_MAX = 19640, 19740
SCENARIOS = ('normal', 'config_fault', 'port_conflict')


def _paths():
    from rootwise.common import BASE, RUNTIME, REPORTS
    p = RUNTIME / 'redis_holdout'
    return BASE, p, REPORTS


def _check_user():
    if os.geteuid() == 0:
        raise SystemExit('Run the isolated Redis lab as your regular Debian user, not root.')


def _binary():
    p = shutil.which('redis-server')
    if not p:
        raise RuntimeError('redis-server not installed. Run: sudo apt install -y redis-server')
    return p


def _exec(cmd, *, timeout=15):
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)


def _systemctl(*args):
    return _exec(['systemctl', '--user', *args])


def install():
    _check_user()
    _binary()
    base, path, _ = _paths()
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    (path / 'db').mkdir(exist_ok=True)
    user_units = Path.home() / '.config/systemd/user'
    user_units.mkdir(parents=True, exist_ok=True)
    unit_file = user_units / UNIT
    if unit_file.exists() and 'rootwise.redis_holdout' not in unit_file.read_text():
        raise RuntimeError(f'Refusing to overwrite unrelated unit: {unit_file}')
    # No edits to system redis unit, /etc/redis, or privileged ports.
    unit_file.write_text(f'''[Unit]
Description=RootWise Redis isolated unseen-service test
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory={base}
ExecStart={sys.executable} -m rootwise.redis_holdout runner
Restart=no
StandardOutput=journal
StandardError=journal
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=default.target
''')
    r = _systemctl('daemon-reload')
    if r.returncode:
        raise RuntimeError('Cannot reload user systemd: ' + r.stderr.strip())
    print(json.dumps({'installed_user_unit': str(unit_file),
                      'redis_executable': _binary(),
                      'isolation': '127.0.0.1, high ports, user systemd, no changes to /etc/redis'}, indent=2))


def _choose_port(rng):
    ports = list(range(PORT_MIN, PORT_MAX))
    rng.shuffle(ports)
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                pass
    raise RuntimeError('No available test port; do not terminate unrelated processes.')


def _holder_path():
    return _paths()[1] / 'holder.pid'


def _release_holder():
    pidfile = _holder_path()
    if not pidfile.exists():
        return
    try:
        import psutil
        proc = psutil.Process(int(pidfile.read_text()))
        if 'rootwise.port_holder' in ' '.join(proc.cmdline()):
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except psutil.TimeoutExpired:
                proc.kill()
    except (psutil.Error, ValueError, OSError):
        pass
    finally:
        pidfile.unlink(missing_ok=True)


def _hold_port(port):
    base, _, _ = _paths()
    proc = subprocess.Popen([sys.executable, '-m', 'rootwise.port_holder', '--port', str(port)],
                            cwd=str(base), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        ready, _, _ = select.select([proc.stdout], [], [], 4)
        if not ready or proc.stdout.readline().strip() != 'READY':
            error = proc.stderr.read() if proc.poll() is not None else 'no ready signal'
            raise RuntimeError(f'Port holder failed: {error}')
        _holder_path().write_text(str(proc.pid))
    except Exception:
        proc.terminate()
        raise
    finally:
        proc.stdout.close()
        proc.stderr.close()


def _config(path: Path, port: int, scenario: str, variant: int):
    # Redis config is self-contained and has persistence disabled for the lab.
    # No fault class, service name, or scenario label is printed into the journal.
    settings = [
        'bind 127.0.0.1', f'port {port}', 'daemonize no', 'supervised no',
        f'dir {path / "db"}', 'logfile ""', 'loglevel notice',
        'save ""', 'appendonly no', 'protected-mode yes',
    ]
    if scenario == 'config_fault':
        if variant == 0:
            settings.append('RootWiseRedisUnknownOption yes')
        elif variant == 1:
            settings[1] = 'port notaport'
        else:
            settings.append('maxmemory definitely_not_a_number')
    return '\n'.join(settings) + '\n'


def _ping(port):
    try:
        with socket.create_connection(('127.0.0.1', int(port)), timeout=2) as sock:
            sock.settimeout(2)
            sock.sendall(b'*1\r\n$4\r\nPING\r\n')
            return sock.recv(64).startswith(b'+PONG\r\n')
    except (OSError, TimeoutError):
        return False


def scenario(scenario_name, seed=0):
    _check_user()
    if scenario_name not in SCENARIOS:
        raise ValueError('Unknown scenario')
    _binary()
    _, path, _ = _paths()
    path.mkdir(parents=True, exist_ok=True)
    (path / 'db').mkdir(exist_ok=True)
    stopped = _systemctl('stop', UNIT)
    if stopped.returncode:
        raise RuntimeError(f'User unit unavailable; run install first: {stopped.stderr.strip()}')
    _release_holder()
    rng = random.Random(seed)
    port = _choose_port(rng)
    variant = rng.randrange(3)
    run_id = uuid.uuid4().hex
    (path / 'redis.conf').write_text(_config(path, port, scenario_name, variant))
    (path / 'active.json').write_text(json.dumps({'run_id': run_id, 'port': port}))
    if scenario_name == 'port_conflict':
        _hold_port(port)
    _systemctl('reset-failed', UNIT)
    started = _systemctl('start', UNIT)
    # systemctl start can return nonzero when an intentionally faulty service
    # exits immediately; validate the actual state instead of rejecting the fault.
    time.sleep(1.3)
    detail = _systemctl('show', UNIT, '-p', 'LoadState', '-p', 'ActiveState', '-p', 'Result')
    if 'LoadState=loaded' not in detail.stdout:
        raise RuntimeError('Redis lab user unit missing or not loaded: ' + detail.stdout + detail.stderr)
    status = _systemctl('is-active', UNIT).stdout.strip()
    if scenario_name == 'normal' and (started.returncode or status != 'active' or not _ping(port)):
        raise RuntimeError(f'Redis normal scenario failed startup or PING; journalctl --user -u {UNIT} -n 60')
    if scenario_name != 'normal' and status == 'active':
        raise RuntimeError(f'Injected fault did not stop Redis; do not score this run. See journal: {UNIT}')
    return {'run_id': run_id, 'state': status, 'port': port,
            'responds_to_PING': _ping(port) if scenario_name == 'normal' else False}


def runner():
    # Executed by systemd as the same regular user.
    _, path, _ = _paths()
    cfg = json.loads((path / 'active.json').read_text())
    run_id = cfg['run_id']
    def emit(message):
        print(f'run={run_id} {message}', flush=True)
    emit('service startup attempt')
    proc = subprocess.Popen([_binary(), str(path / 'redis.conf')],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    try:
        for line in proc.stdout:
            if line.strip():
                emit(line.strip())
        return proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


def capture():
    from rootwise.observe import extract_run_messages
    from rootwise.cross_observe import normalize_log
    _, path, _ = _paths()
    cfg = json.loads((path / 'active.json').read_text())
    run_id = cfg['run_id']
    journal = None
    for _ in range(8):
        r = _exec(['journalctl', '--user', '-u', UNIT, '-n', '5000',
                   '--output=cat', '--no-pager'], timeout=20)
        if r.returncode:
            raise RuntimeError('Redis journal unavailable: ' + r.stderr.strip())
        journal = extract_run_messages(r.stdout, run_id)
        if len(journal) >= 2:
            break
        time.sleep(.3)
    if not journal or len(journal) < 2:
        raise RuntimeError('Redis run has inadequate journal evidence; reject this incident, do not count it.')
    show = _systemctl('show', UNIT, '-p', 'ActiveState')
    if show.returncode:
        raise RuntimeError('Cannot read Redis systemd ActiveState')
    active = 'ActiveState=active' in show.stdout.splitlines()
    return {'run_id': run_id, 'service_source': 'redis', 'service_active': int(active),
            'log_text': normalize_log(journal), 'journal_lines': len(journal),
            'ping_ok': _ping(cfg['port']) if active else False}


def _frozen_model():
    import joblib
    from rootwise.final import ARTIFACT
    if not ARTIFACT.is_file():
        raise FileNotFoundError('Train the Nginx+Apache two-stage model BEFORE creating Redis incidents.')
    raw = ARTIFACT.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    bundle = joblib.load(ARTIFACT)  # Trust models you trained locally only.
    if set(bundle['pipeline'].classes_) != {'config_fault', 'port_conflict'}:
        raise RuntimeError('Expected a binary failure-cause model, not a three-class or other model.')
    if set(bundle.get('training_services', [])) != {'nginx', 'apache'}:
        raise RuntimeError('Expected frozen model trained only on Nginx and Apache.')
    return bundle, sha


def ping_current():
    """Check current isolated Redis lab PING without assuming logs or run metadata exist."""
    try:
        config = json.loads((_paths()[1] / 'active.json').read_text())
        return bool(_ping(int(config['port'])))
    except (FileNotFoundError, ValueError, KeyError, OSError):
        return False


def predict():
    """Read-only Redis diagnosis; masked/clean-stop/unknown bypass ML and logs."""
    import pandas as pd
    from rootwise.service_state import snapshot, stable_state
    before = snapshot('redis')
    if before['action'] != 'diagnose':
        label = {'active': 'normal', 'stopped': 'stopped',
                 'masked': 'masked', 'unknown': 'unknown'}[before['action']]
        ping_ok = ping_current() if before['action'] == 'active' else None
        if before['action'] == 'active' and not ping_ok:
            label = 'unknown'  # service is running but not functionally healthy
        return {'service': 'redis', 'predicted_cause': label, 'decision_source': 'systemd status (NOT ML)',
                **before, 'ml_invoked': False, 'redis_ping_ok': ping_ok,
                'normalized_journal_evidence': None,
                'manual_recommendation': (
                    'Active Redis process did not respond to PING; investigate.'
                    if before['action'] == 'active' and not ping_ok else before['state_reason'])}
    obs = capture()
    after = snapshot('redis')
    if not stable_state(before, after) or bool(obs['service_active']):
        return {'service': 'redis', **before, 'predicted_cause': 'unknown', 'action': 'unknown',
                'decision_source': 'systemd consistency check (NOT ML)', 'ml_invoked': False,
                'manual_recommendation': 'State changed during observation; retry.'}
    bundle, sha = _frozen_model()
    label = str(bundle['pipeline'].predict(pd.DataFrame([obs]))[0])
    return {'service': 'redis', **before, 'predicted_cause': label,
            'decision_source': 'ML failed-service classifier (TF-IDF)', 'ml_invoked': True,
            'service_active': False, 'redis_ping_ok': False,
            'normalized_journal_evidence': obs['log_text'][:1400],
            'manual_recommendation': 'Review the isolated lab configuration and failure logs.',
            'model_sha256': sha,
            'training_services': bundle['training_services']}


def evaluate(repeats=12):
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
    from rootwise.final import diagnose_dataframe
    _check_user()
    bundle, original_sha = _frozen_model()
    if not 1 <= repeats <= 200:
        raise ValueError('repeats must be between 1 and 200')
    labels = SCENARIOS
    results = []
    try:
        for label in labels:
            for seed in range(repeats):
                info = scenario(label, seed=seed)
                obs = capture()
                pred = str(diagnose_dataframe(bundle['pipeline'], pd.DataFrame([obs]))[0])
                results.append({'run_id': obs['run_id'], 'actual': label, 'predicted': pred,
                                'service_active': bool(obs['service_active']),
                                'redis_ping_ok': bool(obs['ping_ok']),
                                'log_text': obs['log_text']})
                print(f'[{len(results):>3}/{repeats*3}] {label:>13} -> {pred}', flush=True)
    finally:
        # Restore the test service, even on interrupted evaluations.
        try:
            scenario('normal', seed=9001)
        except Exception as exc:
            print('WARNING: Could not restore healthy Redis lab:', exc, file=sys.stderr)
    from rootwise.final import ARTIFACT
    if hashlib.sha256(ARTIFACT.read_bytes()).hexdigest() != original_sha:
        raise RuntimeError('MODEL ARTIFACT CHANGED during Redis evaluation. Results rejected.')
    df = pd.DataFrame(results)
    if df.run_id.nunique() != len(df):
        raise RuntimeError('Duplicate run IDs found; results rejected.')
    failed = df[df.actual != 'normal']
    report = {
        'experiment': 'frozen-final-two-stage-model-redis-fourth-service',
        'independent_service': 'redis',
        'original_training_services': bundle['training_services'],
        'model_sha256': original_sha,
        'redis_incidents': int(len(df)),
        'incidents_per_class': int(repeats),
        'distinct_normalized_log_texts': int(df.log_text.nunique()),
        'distinct_log_texts_per_class': df.groupby('actual').log_text.nunique().to_dict(),
        'end_to_end_accuracy': float(accuracy_score(df.actual, df.predicted)),
        'end_to_end_macro_f1': float(f1_score(df.actual, df.predicted, labels=labels, average='macro', zero_division=0)),
        'end_to_end_confusion_matrix_labels': list(labels),
        'end_to_end_confusion_matrix': confusion_matrix(df.actual, df.predicted, labels=labels).tolist(),
        'end_to_end_classification_report': classification_report(df.actual, df.predicted,
                                                                 labels=labels, output_dict=True, zero_division=0),
        'ml_failed_only_n': int(len(failed)),
        'ml_failed_only_accuracy': float(accuracy_score(failed.actual, failed.predicted)),
        'ml_failed_only_macro_f1': float(f1_score(failed.actual, failed.predicted,
                                              labels=('config_fault', 'port_conflict'),
                                              average='macro', zero_division=0)),
        'ml_failed_only_confusion_matrix': confusion_matrix(failed.actual, failed.predicted,
                                            labels=('config_fault', 'port_conflict')).tolist(),
        'notes': ['Redis was not used for model selection or fitting.',
                  'Normal classified via systemd status; failure root causes via ML.',
                  'Fault templates are controlled, not naturally occurring incidents.',
                  'Accuracy does not establish applicability to unrecognized failure categories.'],
    }
    _, _, reports = _paths()
    reports.mkdir(parents=True, exist_ok=True)
    (reports / 'redis_holdout_results.json').write_text(json.dumps(report, indent=2))
    df.to_csv(reports / 'redis_holdout_incidents.csv', index=False)
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ('end_to_end_classification_report', 'notes')}, indent=2))
    print('Saved:', reports / 'redis_holdout_results.json')
    print('Saved:', reports / 'redis_holdout_incidents.csv')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('install')
    q = sub.add_parser('scenario')
    q.add_argument('--scenario', required=True, choices=SCENARIOS)
    q.add_argument('--seed', type=int, default=0)
    sub.add_parser('runner')
    sub.add_parser('predict')
    e = sub.add_parser('evaluate')
    e.add_argument('--repeats', type=int, default=12)
    a = p.parse_args()
    if a.cmd == 'install': install()
    elif a.cmd == 'scenario': print(json.dumps(scenario(a.scenario, seed=a.seed), indent=2))
    elif a.cmd == 'runner': sys.exit(runner())
    elif a.cmd == 'predict': print(json.dumps(predict(), indent=2))
    elif a.cmd == 'evaluate': evaluate(repeats=a.repeats)


if __name__ == '__main__':
    main()
