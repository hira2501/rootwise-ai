"""Read-only systemd status gate for RootWise's *isolated user services*.

Running vs stopped vs masked vs failed are operational states, not ML labels.
Disabled is an enablement policy, NOT a fault/operational state. No sudo and
no systemctl mutation here. Never infer that a clean stop was intentional.
"""
from __future__ import annotations

import subprocess

PROPERTIES = (
    'LoadState', 'UnitFileState', 'ActiveState', 'SubState',
    'Result', 'ExecMainCode', 'ExecMainStatus',
)
MASKED_STATES = frozenset({'masked', 'masked-runtime'})
DISABLED_STATES = frozenset({'disabled', 'disabled-runtime'})


def service_unit(service: str) -> str:
    """Allow only the existing RootWise *user-level lab* units."""
    if service == 'redis':
        from rootwise.redis_holdout import UNIT
        return UNIT
    if service in {'nginx', 'apache', 'ssh'}:
        from rootwise.cross_lab import unit_name
        return unit_name(service)
    raise ValueError(f'Unsupported RootWise lab service: {service!r}')


def systemd_status(service: str) -> dict:
    """Query systemd manager without collecting journal evidence or loading ML."""
    unit = service_unit(service)
    cmd = ['systemctl', '--user', 'show', unit, '--no-pager']
    for prop in PROPERTIES:
        cmd.extend(['-p', prop])
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=12)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'Could not query user systemd for {unit}: {exc}') from exc
    if proc.returncode != 0:
        raise RuntimeError(f'Could not query user systemd for {unit}: {proc.stderr.strip()}')
    parsed = dict(line.split('=', 1) for line in proc.stdout.splitlines() if '=' in line)
    if not parsed.get('ActiveState') or not parsed.get('LoadState'):
        raise RuntimeError(f'Incomplete systemd status for {unit}: {proc.stdout!r}')
    return parsed


def assess_status(props: dict) -> dict:
    """Return an action from: active, stopped, masked, diagnose, unknown.

    Active can coexist with disabled/masked unit-file state. A cleanly inactive
    unit may be intentionally stopped OR never started; do not infer intent.
    Only an actual ActiveState=failed goes to the ML fault classifier.
    """
    load = str(props.get('LoadState', '')).strip()
    file_state = str(props.get('UnitFileState', '')).strip()
    active = str(props.get('ActiveState', '')).strip()
    sub = str(props.get('SubState', '')).strip()
    result = str(props.get('Result', '')).strip()

    masked = load == 'masked' or file_state in MASKED_STATES
    disabled = file_state in DISABLED_STATES
    base = {
        'active_state': active,
        'sub_state': sub,
        'load_state': load,
        'unit_file_state': file_state or 'unknown',
        'result': result or 'unknown',
        'exec_main_status': str(props.get('ExecMainStatus', '')).strip(),
        'masked': masked,
        'disabled': disabled,
        'enabled_for_autostart': file_state in {'enabled', 'enabled-runtime'},
    }

    if active == 'active':
        action = 'active'
        if masked:
            reason = ('Service is currently active, but its unit is masked; '
                      'future starts may be blocked. Active is not proof of functional health.')
        elif disabled:
            reason = ('Service is active although automatic enablement is disabled. '
                      'Disabled is not a running-state fault.')
        else:
            reason = 'systemd reports the service active; verify functionality separately.'
    elif masked:
        action = 'masked'
        reason = ('Unit is masked; do not attempt ML root-cause classification. '
                  'Masking blocks activation but does not establish who masked it.')
    elif load in {'not-found', 'bad-setting', 'error'}:
        action = 'unknown'
        reason = f'Unit could not be loaded reliably (LoadState={load}); investigate manually.'
    elif active == 'failed':
        action = 'diagnose'
        reason = 'systemd confirms failed state; ML may classify the known fault causes.'
    elif active == 'inactive' and result == 'success':
        action = 'stopped'
        reason = ('Unit is inactive with a successful result: cleanly stopped or never started. '
                  'Whether this was intentional cannot be determined from systemd alone.')
    else:
        action = 'unknown'
        reason = ('No confirmed failed state; do not force a config/port prediction. '
                  f'ActiveState={active or "?"}, Result={result or "?"}.')

    base.update(action=action, state_reason=reason)
    return base


def snapshot(service: str) -> dict:
    return assess_status(systemd_status(service))


def stable_state(before: dict, after: dict) -> bool:
    """Basic protection against state changes while collecting journal evidence."""
    keys = ('active_state', 'load_state', 'unit_file_state', 'result')
    return all(before.get(k) == after.get(k) for k in keys)
