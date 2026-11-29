"""Controlled, reversible failure injection for the RootWise lab unit only."""
import argparse
import json
import os
from pathlib import Path
import random
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
import psutil

from rootwise.common import RUNTIME, UNIT, ensure_dirs, unit_cmd

SCENARIOS = ('normal', 'config_fault', 'port_conflict', 'storage_limit')


def _release_holder():
    pidfile = RUNTIME / 'port_holder.pid'
    if not pidfile.exists():
        return
    try:
        pid = int(pidfile.read_text())
        process = psutil.Process(pid)
        cmdline = ' '.join(process.cmdline())
        if 'rootwise.port_holder' in cmdline:
            process.terminate()
            try:
                process.wait(timeout=3)
            except psutil.TimeoutExpired:
                process.kill()
    except (ValueError, psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    finally:
        pidfile.unlink(missing_ok=True)


def _start_holder(port):
    p = subprocess.Popen([sys.executable, '-m', 'rootwise.port_holder', '--port', str(port)],
                         cwd=str(RUNTIME.parent), stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    ready, _, _ = select.select([p.stdout], [], [], 3)
    if not ready or p.stdout.readline().strip() != 'READY':
        err = p.stderr.read() if p.poll() is not None else '(no startup message)'
        p.terminate()
        raise RuntimeError(f'Port holder failed: {err}')
    (RUNTIME / 'port_holder.pid').write_text(str(p.pid))
    p.stdout.close()
    p.stderr.close()


def _choose_port(rng):
    ports = list(range(18760, 18810))
    rng.shuffle(ports)
    for port in ports:
        try:
            with socket.socket() as test:
                test.bind(('127.0.0.1', port))
            return port
        except OSError:
            pass
    raise RuntimeError('No unused demo port found; do not terminate unrelated services.')


def set_scenario(scenario, run_id=None, seed=None, delay=0.45):
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario: {scenario}')
    ensure_dirs()
    rng = random.Random(seed)
    unit_cmd('stop', UNIT)
    _release_holder()
    (RUNTIME / 'data.bin').unlink(missing_ok=True)
    run_id = run_id or uuid.uuid4().hex
    port = _choose_port(rng)
    cfg = {'run_id': run_id, 'listen_port': port, 'file_limit_bytes': None,
           'write_bytes': 0}
    if scenario == 'config_fault':
        cfg['listen_port'] = rng.choice(['invalid', 'tcp', 'none', 'eighty', 'port'])
    elif scenario == 'storage_limit':
        cfg['file_limit_bytes'] = rng.choice([1024, 2048, 3072, 4096])
        cfg['write_bytes'] = rng.choice([16384, 32768, 65536])
    elif scenario == 'port_conflict':
        _start_holder(port)
    (RUNTIME / 'active.json').write_text(json.dumps(cfg, indent=2))
    res = unit_cmd('start', UNIT)
    time.sleep(delay)
    return {'run_id': run_id, 'scenario': scenario, 'start_status': res.returncode,
            'start_error': res.stderr.strip()}


def main():
    p = argparse.ArgumentParser(description='Only modifies rootwise-demo.service and its runtime directory')
    p.add_argument('--scenario', choices=SCENARIOS, default='normal')
    a = p.parse_args()
    info = set_scenario(a.scenario)
    print(json.dumps(info, indent=2))
    print('Inspect: systemctl --user status rootwise-demo.service')
    print('Inspect: journalctl --user -u rootwise-demo.service -n 20 --no-pager')

if __name__ == '__main__':
    main()
