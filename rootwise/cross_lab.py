"""Isolated, real-binary Debian service labs: nginx, apache2, sshd.

No edits to /etc, production units, or privileged ports. All ports bind
127.0.0.1; all service units are user-level systemd units. Do not run as root.
"""
import argparse
import json
import os
import random
import grp
import pwd
import select
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

from rootwise.common import BASE, RUNTIME, ensure_dirs, run_cmd, unit_cmd

SERVICES = ('nginx', 'apache', 'ssh')
TRAIN_SERVICES = ('nginx', 'apache')
TEST_SERVICE = 'ssh'
SCENARIOS = ('normal', 'config_fault', 'port_conflict')
LAB = RUNTIME / 'cross_service'
PORT_BANDS = {'nginx': (19300, 19400), 'apache': (19410, 19510), 'ssh': (19520, 19620)}
BINARIES = {'nginx': '/usr/sbin/nginx', 'apache': '/usr/sbin/apache2', 'ssh': '/usr/sbin/sshd'}


def unit_name(service):
    check_service(service)
    return f'rootwise-{service}-cross.service'


def check_service(service):
    if service not in SERVICES:
        raise ValueError(f'Unknown lab service: {service}')


def check_regular_user():
    if os.geteuid() == 0:
        raise SystemExit('Run all cross-service labs as the regular logged-in Debian user, never root.')


def service_dir(service):
    check_service(service)
    return LAB / service


def initialize(service):
    ensure_dirs()
    path = service_dir(service)
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    (path / 'www').mkdir(exist_ok=True)
    (path / 'www' / 'index.html').write_text('RootWise laboratory\n')
    for name in ('client_temp', 'proxy_temp', 'fastcgi_temp', 'uwsgi_temp', 'scgi_temp'):
        (path / name).mkdir(exist_ok=True)
    return path


def missing_executables():
    return [k for k, p in BINARIES.items() if not Path(p).is_file()]


def install_units():
    check_regular_user()
    missing = missing_executables()
    if missing:
        raise SystemExit('Missing binaries: ' + ', '.join(missing) + '. Install using: sudo apt install -y nginx apache2 openssh-server')
    units = Path.home() / '.config' / 'systemd' / 'user'
    units.mkdir(parents=True, exist_ok=True)
    for service in SERVICES:
        directory = initialize(service)
        if service == 'ssh':
            private_key = directory / 'ssh_host_ed25519_key'
            if not private_key.exists():
                result = run_cmd(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(private_key)], timeout=25)
                if result.returncode:
                    raise RuntimeError('SSH host key generation failed: ' + result.stderr)
            private_key.chmod(0o600)
        unit = units / unit_name(service)
        unit.write_text(f'''[Unit]
Description=RootWise isolated cross-service {service} lab
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory={BASE}
ExecStart=/usr/bin/python3 -m rootwise.cross_lab --runner --service {service}
Restart=no
StandardOutput=journal
StandardError=journal
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=default.target
''')
        print('Installed:', unit)
    result = unit_cmd('daemon-reload')
    if result.returncode:
        raise RuntimeError('Cannot reload systemd --user: ' + result.stderr.strip())
    print('Ready: isolated labs. System nginx.service, apache2.service and ssh.service were NOT modified.')
    print('IMPORTANT for SSH: if startup reports missing /run/sshd, see the PDF troubleshooting section.')


def choose_port(service, rng):
    a, b = PORT_BANDS[service]
    ports = list(range(a, b))
    rng.shuffle(ports)
    for port in ports:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', port))
            return port
        except OSError:
            continue
    raise RuntimeError('No available port in isolated lab range. Do not kill unrelated listeners.')


def release_holder(service):
    pidpath = service_dir(service) / 'port_holder.pid'
    if not pidpath.exists():
        return
    try:
        import psutil
        proc = psutil.Process(int(pidpath.read_text()))
        if 'rootwise.port_holder' in ' '.join(proc.cmdline()):
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except psutil.TimeoutExpired:
                proc.kill()
    except (ValueError, OSError, psutil.Error):
        pass
    finally:
        pidpath.unlink(missing_ok=True)


def occupy_port(service, port):
    proc = subprocess.Popen([sys.executable, '-m', 'rootwise.port_holder', '--port', str(port)],
                            cwd=str(BASE), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    ready, _, _ = select.select([proc.stdout], [], [], 4)
    if not ready or proc.stdout.readline().strip() != 'READY':
        reason = proc.stderr.read() if proc.poll() is not None else 'no READY signal'
        proc.terminate()
        raise RuntimeError('Port holder did not start: ' + reason)
    (service_dir(service) / 'port_holder.pid').write_text(str(proc.pid))
    proc.stdout.close()
    proc.stderr.close()


def nginx_config(path, port, scenario, variant):
    listen = f'listen 127.0.0.1:{port};'
    extra = ''
    if scenario == 'config_fault':
        if variant == 0:
            extra = 'rootwise_unknown_directive on;'
        elif variant == 1:
            listen = 'listen 127.0.0.1:badport;'
        else:
            listen = f'listen 127.0.0.1:{port} invalid_parameter;'
    return f'''worker_processes 1;
pid {path}/nginx.pid;
error_log stderr notice;
events {{ worker_connections 64; }}
http {{
  access_log off;
  client_body_temp_path {path}/client_temp;
  proxy_temp_path {path}/proxy_temp;
  fastcgi_temp_path {path}/fastcgi_temp;
  uwsgi_temp_path {path}/uwsgi_temp;
  scgi_temp_path {path}/scgi_temp;
  server {{
    {listen}
    {extra}
    location / {{ return 200 "RootWise lab\\n"; }}
  }}
}}
'''


def apache_config(path, port, scenario, variant):
    listen = f'Listen 127.0.0.1:{port}'
    extra = ''
    if scenario == 'config_fault':
        if variant == 0:
            extra = 'ApacheLabMissingModuleSetting yes'
        elif variant == 1:
            listen = 'Listen 127.0.0.1:badport'
        else:
            extra = 'ServerName'
    return f'''ServerRoot "{path}"
PidFile "{path}/apache.pid"
ServerName localhost
User {pwd.getpwuid(os.getuid()).pw_name}
Group {grp.getgrgid(os.getgid()).gr_name}
Listen 127.0.0.1:{port}
LoadModule mpm_event_module /usr/lib/apache2/modules/mod_mpm_event.so
LoadModule authz_core_module /usr/lib/apache2/modules/mod_authz_core.so
ErrorLog /dev/stderr
LogLevel notice
DocumentRoot "{path}/www"
<Directory "{path}/www">
Require all granted
</Directory>
{extra}
''' .replace(f'Listen 127.0.0.1:{port}', listen, 1)


def ssh_config(path, port, scenario, variant):
    listen = f'Port {port}'
    extra = ''
    if scenario == 'config_fault':
        if variant == 0:
            extra = 'SshLabUnsupportedParameter yes'
        elif variant == 1:
            listen = 'Port notaport'
        else:
            extra = 'BadOption true'
    return f'''ListenAddress 127.0.0.1
{listen}
HostKey {path}/ssh_host_ed25519_key
PidFile {path}/sshd.pid
UsePAM no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AuthorizedKeysFile none
PermitRootLogin no
LogLevel VERBOSE
{extra}
'''


def render_config(service, path, port, scenario, variant):
    return {'nginx': nginx_config, 'apache': apache_config, 'ssh': ssh_config}[service](path, port, scenario, variant)


def config_path(service):
    return service_dir(service) / ('sshd_config' if service == 'ssh' else ('apache.conf' if service == 'apache' else 'nginx.conf'))


def get_command(service):
    p = service_dir(service)
    config = config_path(service)
    if service == 'nginx':
        return [BINARIES[service], '-p', str(p) + '/', '-c', str(config), '-g', 'daemon off;']
    if service == 'apache':
        return [BINARIES[service], '-f', str(config), '-DFOREGROUND']
    return [BINARIES[service], '-D', '-e', '-f', str(config)]


def set_scenario(service, scenario, run_id=None, seed=None):
    check_regular_user()
    check_service(service)
    if scenario not in SCENARIOS:
        raise ValueError('Unknown scenario: ' + scenario)
    path = initialize(service)
    rng = random.Random(seed)
    result = unit_cmd('stop', unit_name(service))
    if result.returncode:
        raise RuntimeError('Cannot stop lab unit; install first: ' + result.stderr)
    release_holder(service)
    run_id = run_id or uuid.uuid4().hex
    port = choose_port(service, rng)
    variant = rng.randrange(3)
    config_path(service).write_text(render_config(service, path, port, scenario, variant))
    (path / 'active.json').write_text(json.dumps({'run_id': run_id, 'port': port}))
    if scenario == 'port_conflict':
        occupy_port(service, port)
    unit_cmd('reset-failed', unit_name(service))
    started = unit_cmd('start', unit_name(service))
    # Nginx retries failed binds for about 5 sec. Others usually fail rapidly.
    time.sleep(6.5 if service == 'nginx' and scenario == 'port_conflict' else 1.0)
    if started.returncode:
        raise RuntimeError(f'Service manager rejected the start: {started.stderr.strip()}')
    observed = unit_cmd('is-active', unit_name(service)).stdout.strip()
    if scenario == 'normal' and observed != 'active':
        raise RuntimeError(f'Healthy {service} service is not active. See: journalctl --user -u {unit_name(service)} -n 60')
    if scenario != 'normal' and observed == 'active':
        raise RuntimeError(f'{service}/{scenario} did not actually fail. Dataset collection aborted.')
    return {'service': service, 'run_id': run_id, 'state': observed, 'port': port}


def runner(service):
    path = service_dir(service)
    config = json.loads((path / 'active.json').read_text())
    run_id = config['run_id']
    def emit(line):
        print('run=' + run_id + ' ' + line, flush=True)
    emit('service startup attempt')
    try:
        proc = subprocess.Popen(get_command(service), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            emit(line.rstrip())
        return proc.wait()
    except OSError as exc:
        emit('service launch failed: ' + str(exc))
        return 111


def main():
    parser = argparse.ArgumentParser(description='RootWise real-service isolated laboratory')
    parser.add_argument('--install', action='store_true')
    parser.add_argument('--runner', action='store_true')
    parser.add_argument('--service', choices=SERVICES)
    parser.add_argument('--scenario', choices=SCENARIOS)
    args = parser.parse_args()
    if args.install:
        install_units()
    elif args.runner:
        if not args.service:
            parser.error('--runner requires --service')
        sys.exit(runner(args.service))
    elif args.service and args.scenario:
        print(json.dumps(set_scenario(args.service, args.scenario), indent=2))
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
