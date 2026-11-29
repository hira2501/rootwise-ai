"""Isolated real-Nginx laboratory on Debian 12, without modifying /etc/nginx.

A user-level systemd service starts a genuine nginx executable using a dedicated
configuration, unique high loopback port and private project runtime directory.
Never run it via sudo. It does not alter the system nginx.service.
"""
import argparse
import json
import os
import random
import select
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path


from rootwise.common import BASE, RUNTIME, ensure_dirs, run_cmd, unit_cmd

NGINX_UNIT = 'rootwise-nginx-lab.service'
NGINX_DIR = RUNTIME / 'nginx_lab'
NGINX_CONFIG = NGINX_DIR / 'nginx.conf'
NGINX_ACTIVE = NGINX_DIR / 'active.json'
HOLDER_PID = NGINX_DIR / 'port_holder.pid'
SCENARIOS = ('normal', 'config_fault', 'port_conflict')


def _ensure_nginx_dir():
    ensure_dirs()
    NGINX_DIR.mkdir(parents=True, exist_ok=True)
    NGINX_DIR.chmod(0o700)
    for sub in ('client_temp', 'proxy_temp', 'fastcgi_temp', 'uwsgi_temp', 'scgi_temp'):
        (NGINX_DIR / sub).mkdir(exist_ok=True)


def install_nginx_unit():
    if os.geteuid() == 0:
        raise SystemExit('Run Nginx lab installation as your regular Debian user, not root.')
    _ensure_nginx_dir()
    binary = shutil.which('nginx') or ('/usr/sbin/nginx' if Path('/usr/sbin/nginx').exists() else None)
    if not binary:
        raise SystemExit('NGINX is missing. Install with: sudo apt install -y nginx')
    unit_dir = Path.home() / '.config' / 'systemd' / 'user'
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit = unit_dir / NGINX_UNIT
    unit.write_text(f'''[Unit]
Description=RootWise isolated real Nginx research laboratory
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory={BASE}
ExecStart=/usr/bin/python3 -m rootwise.nginx_lab --runner
Restart=no
StandardOutput=journal
StandardError=journal
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=default.target
''')
    res = unit_cmd('daemon-reload')
    if res.returncode:
        raise RuntimeError(f'Cannot reload user systemd: {res.stderr.strip()}')
    print(f'Installed {unit}; Nginx executable: {binary}')
    print('System nginx.service and /etc/nginx were not modified.')


def _choose_port(rng):
    ports = list(range(19040, 19150))
    rng.shuffle(ports)
    for port in ports:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', port))
            return port
        except OSError:
            continue
    raise RuntimeError('All lab port candidates are occupied; no unrelated listener will be stopped.')


def _release_holder():
    import psutil  # only the venv-driven control command needs this dependency
    if not HOLDER_PID.exists():
        return
    try:
        pid = int(HOLDER_PID.read_text())
        proc = psutil.Process(pid)
        args = ' '.join(proc.cmdline())
        if 'rootwise.port_holder' in args:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except psutil.TimeoutExpired:
                proc.kill()
    except (ValueError, psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    finally:
        HOLDER_PID.unlink(missing_ok=True)


def _start_holder(port):
    proc = subprocess.Popen(
        [sys.executable, '-m', 'rootwise.port_holder', '--port', str(port)],
        cwd=str(BASE), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    readable, _, _ = select.select([proc.stdout], [], [], 3)
    if not readable or proc.stdout.readline().strip() != 'READY':
        err = proc.stderr.read() if proc.poll() is not None else '(no READY message)'
        proc.terminate()
        raise RuntimeError(f'Nginx lab port holder did not start: {err}')
    HOLDER_PID.write_text(str(proc.pid))
    proc.stdout.close()
    proc.stderr.close()


def render_config(port, scenario='normal', config_variant='unknown_directive'):
    """Generate a genuine nginx configuration. Only private lab files are changed."""
    server_lines = [f'listen 127.0.0.1:{port};', 'location / { return 200 "RootWise real Nginx lab\\n"; }']
    if scenario == 'config_fault':
        if config_variant == 'unknown_directive':
            server_lines.insert(1, 'rootwise_nonexistent_directive on;')
        elif config_variant == 'bad_port':
            server_lines[0] = 'listen 127.0.0.1:not_a_port;'
        elif config_variant == 'bad_arguments':
            server_lines[0] = f'listen 127.0.0.1:{port} illegal_parameter;'
        else:
            raise ValueError(f'Unrecognized config variant: {config_variant}')
    server = '\n        '.join(server_lines)
    return f'''worker_processes 1;
pid {NGINX_DIR / 'nginx.pid'};
error_log stderr notice;
events {{ worker_connections 64; }}
http {{
    access_log off;
    client_body_temp_path {NGINX_DIR / 'client_temp'};
    proxy_temp_path {NGINX_DIR / 'proxy_temp'};
    fastcgi_temp_path {NGINX_DIR / 'fastcgi_temp'};
    uwsgi_temp_path {NGINX_DIR / 'uwsgi_temp'};
    scgi_temp_path {NGINX_DIR / 'scgi_temp'};
    server {{
        {server}
    }}
}}
'''


def set_scenario(scenario, run_id=None, seed=None, delay=None):
    if os.geteuid() == 0:
        raise SystemExit('Run Nginx lab experiments as your regular Debian user, not root.')
    if scenario not in SCENARIOS:
        raise ValueError(f'Unsupported Nginx lab scenario: {scenario}')
    _ensure_nginx_dir()
    rng = random.Random(seed)
    unit_cmd('stop', NGINX_UNIT)
    _release_holder()
    run_id = run_id or uuid.uuid4().hex
    port = _choose_port(rng)
    variant = rng.choice(['unknown_directive', 'bad_port', 'bad_arguments'])
    NGINX_CONFIG.write_text(render_config(port, scenario, variant))
    NGINX_ACTIVE.write_text(json.dumps({'run_id': run_id, 'port': port}, indent=2))
    if scenario == 'port_conflict':
        _start_holder(port)
    res = unit_cmd('start', NGINX_UNIT)
    if res.returncode:
        raise RuntimeError(f'Could not start lab unit: {res.stderr.strip()}')
    # Real nginx retries bind failures for several seconds; do not sample early.
    time.sleep((6.5 if scenario == 'port_conflict' else 0.9) if delay is None else delay)
    state = unit_cmd('is-active', NGINX_UNIT).stdout.strip()
    if scenario == 'normal' and state != 'active':
        raise RuntimeError('The healthy Nginx lab failed to start. Inspect journalctl --user -u rootwise-nginx-lab.service -n 40')
    if scenario != 'normal' and state == 'active':
        raise RuntimeError(f'The {scenario} incident did not fail as expected; aborting to protect dataset validity.')
    return {'run_id': run_id, 'service': NGINX_UNIT, 'state': state, 'port': port}


def runner():
    _ensure_nginx_dir()
    cfg = json.loads(NGINX_ACTIVE.read_text())
    rid = cfg['run_id']
    def emit(message):
        print(f'run={rid} {message}', flush=True)
    binary = shutil.which('nginx') or '/usr/sbin/nginx'
    emit('service initialization; launching nginx binary')
    try:
        proc = subprocess.Popen(
            [binary, '-p', str(NGINX_DIR) + '/', '-c', str(NGINX_CONFIG), '-g', 'daemon off;'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            emit('nginx: ' + line.rstrip())
        return proc.wait()
    except OSError as exc:
        emit(f'nginx binary launch error: {exc}')
        return 111


def main():
    parser = argparse.ArgumentParser(description='Real Nginx isolated user-service experiments (no /etc/nginx edits)')
    parser.add_argument('--install', action='store_true')
    parser.add_argument('--runner', action='store_true')
    parser.add_argument('--scenario', choices=SCENARIOS)
    args = parser.parse_args()
    if args.runner:
        sys.exit(runner())
    if args.install:
        install_nginx_unit()
    elif args.scenario:
        print(json.dumps(set_scenario(args.scenario), indent=2))
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
