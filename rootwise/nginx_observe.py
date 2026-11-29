"""Capture real Nginx stdout/stderr routed through a user systemd journal unit.
The wrapper adds only an experiment identifier; it does not supply the cause label.
"""
import json
import re
import time
import psutil

from rootwise.common import run_cmd, unit_cmd
from rootwise.observe import extract_run_messages, NUMERIC, LOG_NUMERIC
from rootwise.nginx_lab import NGINX_ACTIVE, NGINX_UNIT


def capture_nginx(run_id=None):
    cfg = json.loads(NGINX_ACTIVE.read_text())
    run_id = run_id or cfg['run_id']
    result = run_cmd(['journalctl', '--user', '-u', NGINX_UNIT,
                      '-n', '2500', '--output=cat', '--no-pager'], timeout=15)
    if result.returncode:
        raise RuntimeError('Cannot read Nginx journal: ' + result.stderr.strip())
    messages = extract_run_messages(result.stdout, run_id)
    if not messages:
        raise RuntimeError(f'No Nginx logs found for current run {run_id[:8]}; inspect journalctl --user -u {NGINX_UNIT} -n 40')
    show = unit_cmd('show', NGINX_UNIT, '-p', 'ActiveState', '-p', 'MainPID')
    if show.returncode:
        raise RuntimeError('Cannot inspect Nginx lab unit: ' + show.stderr.strip())
    props = dict(line.split('=',1) for line in show.stdout.splitlines() if '=' in line)
    pid = int(props.get('MainPID', 0) or 0)
    rss = 0.0
    if pid:
        try:
            parent = psutil.Process(pid)
            all_procs = [parent] + parent.children(recursive=True)
            for p in all_procs:
                try:
                    rss += p.memory_info().rss / 1048576
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    # Same schema as the demo service; no service name, cause, or run ID in features.
    return {
        'run_id': run_id,
        'sample_time': time.time(),
        'cpu_pct': psutil.cpu_percent(interval=0.08),
        'memory_used_pct': psutil.virtual_memory().percent,
        'host_disk_used_pct': psutil.disk_usage('/').percent,
        'service_active': int(props.get('ActiveState') == 'active'),
        'rss_mb': round(rss, 3),
        'journal_lines': len(messages),
        'journal_failure_lines': sum(bool(re.search(r'failed|error|invalid|cannot|refused|emerg|bind|unknown', m, re.I)) for m in messages),
        'log_text': ' '.join(messages),
    }


if __name__ == '__main__':
    print(json.dumps(capture_nginx(), indent=2))
