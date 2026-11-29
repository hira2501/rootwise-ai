"""Common, model-ready journal and metric features for real Linux service labs.

Service identity, run ID, configuration, scenario, file paths and port numbers
are deliberately excluded from the model inputs. Labels live in separate CSVs.
"""
import json
import re
import time
import psutil

from rootwise.common import run_cmd, unit_cmd
from rootwise.cross_lab import service_dir, unit_name, check_service
from rootwise.observe import extract_run_messages, NUMERIC, LOG_NUMERIC

# Canonicalization may remove service-specific detail; the study measures the tradeoff.
LAB_TOKENS = re.compile(r'\b(?:nginxlabunknownparameter|apachelabmissingmodulesetting|sshlabunsupportedparameter)\b', re.I)
SERVICE_WORDS = re.compile(r'\b(?:nginx|apache2?|httpd|sshd|rootwise)\b', re.I)
PATHS = re.compile(r'(?<!\w)/(?:[\w.+-]+/)*[\w.+-]+')
NUMBERS = re.compile(r'\b\d+\b')


def normalize_log(messages):
    cleaned = []
    for raw in messages:
        line = raw.lower()
        line = LAB_TOKENS.sub(' LAB_SETTING ', line)
        line = PATHS.sub(' PATH ', line)
        line = SERVICE_WORDS.sub(' SERVICE ', line)
        line = re.sub(r'\b(?:[a-f0-9]{16,})\b', ' ID ', line)
        line = NUMBERS.sub(' NUM ', line)
        line = re.sub(r'\s+', ' ', line).strip()
        if line:
            cleaned.append(line)
    return ' '.join(cleaned)


def journal_for_run(service, run_id):
    unit = unit_name(service)
    for attempt in range(6):
        result = run_cmd(['journalctl', '--user', '-u', unit, '-n', '4000',
                          '--output=cat', '--no-pager'], timeout=20)
        if result.returncode:
            raise RuntimeError(f'Cannot read {unit} journal: {result.stderr.strip()}')
        messages = extract_run_messages(result.stdout, run_id)
        if messages:
            return messages
        time.sleep(0.25)  # Journald flush can lag behind a fast service failure.
    raise RuntimeError(f'No messages for run {run_id[:8]} in {unit}. Inspect the unit journal and systemd start-limit status.')


def capture(service, run_id=None):
    check_service(service)
    active = json.loads((service_dir(service) / 'active.json').read_text())
    run_id = run_id or active['run_id']
    messages = journal_for_run(service, run_id)
    res = unit_cmd('show', unit_name(service), '-p', 'ActiveState', '-p', 'MainPID')
    if res.returncode:
        raise RuntimeError('Cannot inspect systemd unit: ' + res.stderr.strip())
    props = dict(line.split('=', 1) for line in res.stdout.splitlines() if '=' in line)
    pid = int(props.get('MainPID', '0') or 0)
    rss = 0.0
    if pid:
        try:
            proc = psutil.Process(pid)
            for process in [proc] + proc.children(recursive=True):
                try:
                    rss += process.memory_info().rss / 1048576
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return {
        'run_id': run_id,
        'service_source': service,  # Metadata ONLY: never included in model feature columns.
        'sample_time': time.time(),
        'cpu_pct': psutil.cpu_percent(interval=0.08),
        'memory_used_pct': psutil.virtual_memory().percent,
        'host_disk_used_pct': psutil.disk_usage('/').percent,
        'service_active': int(props.get('ActiveState') == 'active'),
        'rss_mb': round(rss, 3),
        'journal_lines': len(messages),
        'journal_failure_lines': sum(bool(re.search(r'failed|error|invalid|cannot|refused|emerg|bind|unknown|fatal', m, re.I)) for m in messages),
        'log_text': normalize_log(messages),
    }


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--service', required=True, choices=('nginx', 'apache', 'ssh'))
    args = p.parse_args()
    print(json.dumps(capture(args.service), indent=2))


if __name__ == '__main__':
    main()
