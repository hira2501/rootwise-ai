"""Hold one nonprivileged loopback port for the isolated port-conflict scenario."""
import argparse
import socket
import time

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, required=True)
a = p.parse_args()
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(('127.0.0.1', a.port))
    s.listen(5)
    print('READY', flush=True)
    while True:
        time.sleep(5)
