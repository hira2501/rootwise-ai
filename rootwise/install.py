"""Install an isolated systemd *user* service without sudo."""
from pathlib import Path
from rootwise.common import BASE, RUNTIME, ensure_dirs, run_cmd, unit_cmd, UNIT


def main():
    ensure_dirs()
    if ' ' in str(BASE):
        raise SystemExit('Move repository to a path without spaces (for example ~/rootwise-ai-ml).')
    # The test service needs only the standard Python 3 installation.
    user_unit_dir = Path.home() / '.config' / 'systemd' / 'user'
    user_unit_dir.mkdir(parents=True, exist_ok=True)
    unit = user_unit_dir / UNIT
    unit.write_text(f'''[Unit]
Description=RootWise AI isolated Linux diagnostic lab service
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory={BASE}
ExecStart=/usr/bin/python3 -m rootwise.lab_service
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
        raise SystemExit(f'Cannot access systemd user manager: {res.stderr.strip()}')
    print(f'Installed {unit}')
    print('Use: python -m rootwise.demo --scenario normal')
    print('Then: journalctl --user -u rootwise-demo.service -n 20 --no-pager')

if __name__ == '__main__':
    main()
