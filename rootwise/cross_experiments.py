"""Generate real-service incidents with separate labels and strict provenance."""
import argparse
import csv
import random
import time
import uuid
from pathlib import Path

from rootwise.common import BASE
from rootwise.cross_lab import SERVICES, SCENARIOS, set_scenario
from rootwise.cross_observe import capture


def paths(service):
    d = BASE / 'data' / 'cross_service' / service
    return d / 'raw' / 'observations.csv', d / 'private' / 'ground_truth.csv'


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def collect(service, repeats, samples, interval, seed, fresh):
    if service not in SERVICES:
        raise ValueError(service)
    if repeats < 4 or samples < 2 or interval < 0:
        raise ValueError('Require repeats >=4, samples >=2, interval >=0')
    observations_path, labels_path = paths(service)
    if fresh:
        observations_path.unlink(missing_ok=True)
        labels_path.unlink(missing_ok=True)
    elif observations_path.exists() or labels_path.exists():
        raise FileExistsError('Existing dataset found. Back it up before using --fresh.')
    rng = random.Random(seed)
    schedule = list(SCENARIOS) * repeats
    rng.shuffle(schedule)
    try:
        for i, scenario in enumerate(schedule, 1):
            run_id = uuid.uuid4().hex
            set_scenario(service, scenario, run_id=run_id, seed=rng.randint(0, 999999999))
            # Only commit label after validated scenario and all observation windows exist.
            rows = []
            for window_index in range(samples):
                obs = capture(service, run_id)
                obs['window_index'] = window_index
                rows.append(obs)
                if window_index + 1 < samples:
                    time.sleep(interval)
            for row in rows:
                append_csv(observations_path, row)
            append_csv(labels_path, {'run_id': run_id, 'service_source': service, 'root_cause': scenario})
            print(f'{i}/{len(schedule)} {service}/{scenario} {run_id[:8]}', flush=True)
    finally:
        # Restore only the chosen lab, not the production service.
        set_scenario(service, 'normal')
    print('Observations:', observations_path)
    print('Private labels:', labels_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--service', choices=SERVICES, required=True)
    p.add_argument('--repeats', type=int, default=8)
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--interval', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fresh', action='store_true')
    a = p.parse_args()
    collect(a.service, a.repeats, a.samples, a.interval, a.seed, a.fresh)


if __name__ == '__main__':
    main()
