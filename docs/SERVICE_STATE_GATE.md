# RootWise AI — Read-only systemd state gate (final release patch)

This patch addresses an important live-diagnosis flaw in the final two-stage version: **inactive does not necessarily mean failed**. The decision gate now reads `LoadState`, `UnitFileState`, `ActiveState`, `SubState`, `Result`, `ExecMainCode` and `ExecMainStatus` from **the isolated user-level RootWise service units** before invoking the classifier. There is no `sudo`, `mask`, `enable`, `disable`, `start` or `stop` operation in the new state-querying code.

## Interpretation

| Service observations | Live decision | Is ML invoked? |
| --- | --- | --- |
| `ActiveState=active`, enabled | `normal` / running *per systemd* | No |
| `ActiveState=active`, `UnitFileState=disabled` | `normal`; `disabled=true` | No |
| `ActiveState=inactive`, `Result=success` | `stopped` (cleanly inactive, may never have started) | No |
| `UnitFileState=masked` / `masked-runtime` or `LoadState=masked`, inactive | `masked` | No |
| `ActiveState=failed`, unmasked, loadable | ML classifies `config_fault` or `port_conflict` | **Yes** |
| `ActiveState=failed`, `UnitFileState=disabled` | Same ML diagnosis, with `disabled=true` metadata | **Yes** |
| Unknown, loading, transitioning, missing unit, contradictory state during capture | `unknown` | No |

**Caveats**: A clean stop may be deliberate or may simply mean the unit was never started; systemd status alone cannot determine the administrator's intent. A masked unit can still be running if it was already active at the time of masking: we show `normal`/running with `masked=true` and a warning that future activation may be blocked. Disabling a service controls enablement/automatic starting, not whether it can be manually started. A unit can be active while disabled. `ActiveState=active` is not an application-level health check. For Redis, an active process that does not respond to PING is returned as `unknown`.

## Commands

```bash
# These query ONLY RootWise's isolated user-level lab units
python -m rootwise.final status --service nginx
python -m rootwise.final status --service ssh
python -m rootwise.final status --service redis

# Predict without diagnosing an intentionally cleanly stopped unit
python -m rootwise.final predict --service ssh

# Examine detailed state directly (not the production ssh.service)
systemctl --user show rootwise-ssh-cross.service \
  -p LoadState -p UnitFileState -p ActiveState -p SubState \
  -p Result -p ExecMainCode -p ExecMainStatus
```

To test clean-stop handling without breaking your machine's SSH access, stop **only the isolated RootWise SSH lab unit**:

```bash
systemctl --user stop rootwise-ssh-cross.service
python -m rootwise.final status --service ssh
python -m rootwise.final predict --service ssh
```

The expected `predicted_cause` is `stopped` and `ml_invoked=false`, provided systemd returns inactive/success. Restore only the *isolated lab* using:

```bash
python -m rootwise.final lab --service ssh --scenario normal
```

For a disabled unit, use `status --service ssh` and inspect `unit_file_state`/`disabled` rather than assuming failure from disabled state. The test suite simulates masked units without changing real service files. **Do not mask or disable `ssh.service`, `sshd.service`, `nginx.service` or other production units** for this demo. If you choose to experiment with actual user-unit masking, do it only on an isolated disposable unit and verify that the mask operation can be reversed; units installed directly into `~/.config/systemd/user` may not accept an in-place mask.

## Model and evaluation integrity

- The saved model `models/rootwise_final.joblib` is **not retrained or overwritten** by this patch.
- The existing Redis 36-incident evaluation was performed on three injected scenarios. It did **not** test clean stops, masking, or disabling. Preserve those scores as the historical benchmark; don't claim the new cases were evaluated in it.
- The existing `diagnose_dataframe` helper remains for the **controlled incident benchmark**, where `service_active=0` means a deliberately injected failure. It is **not** used for live state gating.
- `final.predict` and `redis_holdout.predict` use the read-only status gate before collecting journal evidence. During observation they recheck status to avoid diagnosing a unit whose state changed.
- Unknown failure causes can still be forced into `config_fault` or `port_conflict` if the service is definitively failed. Open-set recognition remains future work.

Test with `python -m pytest -q tests/test_final.py tests/test_service_state.py` then manually verify using your Debian VM. These offline tests do not prove every systemd edge case is handled in production.
