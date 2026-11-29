"""Bounded, disposable Linux service used for genuine journald fault experiments.
No privileged writes, no SSH changes, no host-disk filling.
"""
import json
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import time

from rootwise.common import RUNTIME

def main():
    cfg = json.loads((RUNTIME / 'active.json').read_text())
    rid = cfg['run_id']

    def emit(message):
        print(f'run={rid} {message}', flush=True)

    emit('process initialized; reading runtime settings')
    try:
        port = int(cfg['listen_port'])
        if not 1024 <= port <= 65000:
            raise ValueError('listen port outside allowed range')
    except (ValueError, TypeError) as exc:
        emit(f'cannot parse listen port: {exc}')
        return 2

    if cfg.get('file_limit_bytes') is not None:
        limit = int(cfg['file_limit_bytes'])
        payload_size = int(cfg['write_bytes'])
        # Only this child process is limited. It does not exhaust host storage.
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
        try:
            with (RUNTIME / 'data.bin').open('wb') as fh:
                fh.write(os.urandom(payload_size))
                fh.flush()
        except OSError as exc:
            emit(f'write operation failed: {exc.__class__.__name__}: {exc}')
            return 3

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
            sock.listen(8)
            sock.settimeout(0.5)
            emit('server listening on loopback; startup completed')
            while True:
                try:
                    conn, _ = sock.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK')
    except OSError as exc:
        emit(f'network socket startup failed: {exc.__class__.__name__}: {exc}')
        return 4

if __name__ == '__main__':
    sys.exit(main())
