"""Predict directly from a fresh real-service systemd journal observation."""
import argparse
import json
import joblib
import pandas as pd
from rootwise.common import MODELS
from rootwise.cross_observe import capture
from rootwise.cross_train import CLASSES

GUIDANCE = {
    'normal': 'Service appears healthy. Confirm the expected function with a local connection test.',
    'config_fault': 'Inspect the lab configuration and use the corresponding syntax checker (nginx -t, apache2 -t, or sshd -t). Do not change production settings.',
    'port_conflict': 'Inspect loopback port listeners using ss -ltnp, then choose an unused lab port. Never terminate unrelated processes.',
}


def classify(service):
    model_file = MODELS / 'rootwise_cross_service.joblib'
    if not model_file.exists():
        raise FileNotFoundError('First run: python -m rootwise.cross_train')
    bundle = joblib.load(model_file)  # Load only artifacts generated locally by this trusted project.
    obs = capture(service)
    label = str(bundle['pipeline'].predict(pd.DataFrame([obs]))[0])
    return obs, label, GUIDANCE[label], bundle


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--service', required=True, choices=('nginx','apache','ssh'))
    args = p.parse_args()
    obs, label, guidance, bundle = classify(args.service)
    print(json.dumps({'service':args.service, 'predicted_cause': label,
         'trained_on':bundle['training_services'], 'service_active':bool(obs['service_active']),
         'normalized_journal_evidence':obs['log_text'][:1200],
         'manual_recommendation':guidance, 'limitation':'Research lab prediction; not a verified cause.'}, indent=2))


if __name__ == '__main__':
    main()
