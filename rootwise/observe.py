"""Features computed from real host metrics, systemd state, and the journal."""
import json
import re
import subprocess
import time
import psutil

from rootwise.common import RUNTIME, UNIT, run_cmd, unit_cmd

NUMERIC = ['cpu_pct', 'memory_used_pct', 'host_disk_used_pct',
           'service_active', 'rss_mb']
LOG_NUMERIC = ['journal_lines', 'journal_failure_lines']


def extract_run_messages(journal_text, run_id):
    # Never include the run identifier, scenario label or injection settings in ML text.
    prefix = f'run={run_id} '
    messages = []
    for line in journal_text.splitlines():
        if prefix in line:
            messages.append(line.split(prefix, 1)[1].strip())
    return messages


def get_user_journal(run_id):
    cmd = ['journalctl', '--user', '-u', UNIT, '-n', '300',
           '--output=cat', '--no-pager']
    p = run_cmd(cmd, timeout=10)
    if p.returncode != 0:
        raise RuntimeError('Could not read user journal: ' + p.stderr.strip())
    messages = extract_run_messages(p.stdout, run_id)
    if not messages:
        raise RuntimeError('No new journal messages found for this run. Try: '
                           'journalctl --user -u rootwise-demo.service -n 30')
    return messages


def get_unit_properties():
    p = unit_cmd('show', UNIT, '-p', 'ActiveState', '-p', 'MainPID')
    if p.returncode != 0:
        raise RuntimeError('systemctl --user show failed: ' + p.stderr.strip())
    props = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    return props


def capture(run_id=None):
    cfg = json.loads((RUNTIME / 'active.json').read_text())
    run_id = run_id or cfg['run_id']
    properties = get_unit_properties()
    pid = int(properties.get('MainPID', '0'))
    rss = 0.
    if pid:
        try:
            rss = psutil.Process(pid).memory_info().rss / 1048576
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    messages = get_user_journal(run_id)
    failures = sum(bool(re.search(r'failed|error|invalid|cannot|refused', m, re.I))
                   for m in messages)
    return {
        'run_id': run_id,
        'sample_time': time.time(),
        'cpu_pct': psutil.cpu_percent(interval=0.08),
        'memory_used_pct': psutil.virtual_memory().percent,
        'host_disk_used_pct': psutil.disk_usage('/').percent,
        'service_active': int(properties.get('ActiveState') == 'active'),
        'rss_mb': round(rss, 3),
        'journal_lines': len(messages),
        'journal_failure_lines': failures,
        'log_text': ' '.join(messages),
    }

if __name__ == '__main__':
    print(json.dumps(capture(), indent=2))
