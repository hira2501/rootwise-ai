"""Generate independent, labeled Nginx incidents in separate files.
Does not touch the original demo service dataset or its trained model.
"""
import argparse
import random
import time
import uuid

from rootwise.common import BASE
from rootwise.nginx_lab import SCENARIOS, set_scenario
from rootwise.nginx_observe import capture_nginx
from rootwise.experiments import append_csv

NG_RAW = BASE / 'data' / 'nginx' / 'raw' / 'observations.csv'
NG_LABELS = BASE / 'data' / 'nginx' / 'private' / 'ground_truth.csv'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--interval', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=91)
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    if args.repeats < 4 or args.samples < 2 or args.interval < 0:
        parser.error('Require at least 4 independent incidents per class and at least 2 samples per incident.')
    NG_RAW.parent.mkdir(parents=True, exist_ok=True)
    NG_LABELS.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        NG_RAW.unlink(missing_ok=True)
        NG_LABELS.unlink(missing_ok=True)
    elif NG_RAW.exists() or NG_LABELS.exists():
        parser.error('Nginx dataset already exists. Use --fresh to replace it, or back it up first.')
    rng = random.Random(args.seed)
    order = list(SCENARIOS) * args.repeats
    rng.shuffle(order)
    try:
        for index, scenario in enumerate(order, 1):
            run_id = uuid.uuid4().hex
            set_scenario(scenario, run_id=run_id, seed=rng.randint(1, 999999))
            append_csv(NG_LABELS, {'run_id': run_id, 'root_cause': scenario})
            for sample_index in range(args.samples):
                row = capture_nginx(run_id)
                row['window_index'] = sample_index
                append_csv(NG_RAW, row)
                time.sleep(args.interval)
            print(f'{index}/{len(order)} nginx/{scenario}: {run_id[:8]}', flush=True)
    finally:
        # Restore a healthy Nginx lab when complete or interrupted.
        set_scenario('normal')
    print('Saved Nginx observations to:', NG_RAW)
    print('Saved private ground truth to:', NG_LABELS)
    print('Next: python -m rootwise.nginx_train')


if __name__ == '__main__':
    main()
