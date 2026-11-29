"""Paths and safe bounded shell interactions for the isolated RootWise lab."""
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent.parent
RUNTIME = BASE / 'runtime'
RAW = BASE / 'data' / 'raw'
PRIVATE = BASE / 'data' / 'private'
MODELS = BASE / 'models'
REPORTS = BASE / 'reports'
UNIT = 'rootwise-demo.service'

def ensure_dirs():
    for p in (RUNTIME, RAW, PRIVATE, MODELS, REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    RUNTIME.chmod(0o700)

def run_cmd(args, timeout=8):
    return subprocess.run(args, text=True, capture_output=True, timeout=timeout, check=False)

def unit_cmd(*args):
    return run_cmd(['systemctl', '--user', *args], timeout=12)
