"""Generate incident-grouped Debian 12 data. Labels are stored separately."""
import argparse
import csv
import json
import random
import time
import uuid
from pathlib import Path
from rootwise.common import RAW, PRIVATE, ensure_dirs
from rootwise.demo import set_scenario, SCENARIOS
from rootwise.observe import capture


def append_csv(path, row):
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repeats', type=int, default=30,
                   help='Independent experiments per class (30 recommended for final study)')
    p.add_argument('--samples', type=int, default=3,
                   help='Windows per experiment; use 3 for grouped CV')
    p.add_argument('--interval', type=float, default=0.25)
    p.add_argument('--fresh', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.repeats < 4 or a.samples < 2 or a.interval < 0:
        p.error('Require --repeats >= 4, --samples >= 2, --interval >= 0')
    ensure_dirs()
    data_path = RAW / 'observations.csv'
    labels_path = PRIVATE / 'ground_truth.csv'
    if a.fresh:
        data_path.unlink(missing_ok=True)
        labels_path.unlink(missing_ok=True)
    elif data_path.exists() or labels_path.exists():
        p.error('Data already exist. Use --fresh to replace, or move old files first.')
    rng = random.Random(a.seed)
    schedule = SCENARIOS * a.repeats
    schedule = list(schedule)
    rng.shuffle(schedule)
    try:
        for index, scenario in enumerate(schedule, 1):
            incident_id = uuid.uuid4().hex
            set_scenario(scenario, run_id=incident_id,
                         seed=rng.randint(1, 999999))
            # Ground truth is never read by the online prediction function.
            append_csv(labels_path, {'run_id': incident_id, 'root_cause': scenario})
            for sample in range(a.samples):
                row = capture(incident_id)
                row['window_index'] = sample
                append_csv(data_path, row)
                time.sleep(a.interval)
            print(f'{index}/{len(schedule)} {scenario}: {incident_id[:8]}')
    finally:
        set_scenario('normal')  # restore lab to a healthy instance
    print('Observed metrics+logs:', data_path)
    print('Private experiment labels:', labels_path)
    print('Next: python -m rootwise.train')

if __name__ == '__main__':
    main()
