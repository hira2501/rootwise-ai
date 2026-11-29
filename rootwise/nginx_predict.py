"""Run the deployed adapted ML model on fresh REAL Nginx lab journal evidence."""
import argparse
import json
import joblib
import pandas as pd

from rootwise.common import MODELS
from rootwise.nginx_observe import capture_nginx
from rootwise.explain import top_contributions

RECOMMENDATIONS = {
    'normal': 'Nginx lab is operating normally; verify with an HTTP probe.',
    'config_fault': 'Inspect the Nginx lab configuration; verify with nginx -t -c runtime/nginx_lab/nginx.conf.',
    'port_conflict': 'Use ss -ltnp to locate the listener on the reported test port. Do not stop unrelated services.',
    'storage_limit': 'This class is outside the supported Nginx lab scenarios; diagnosis is unverified.',
}


def classify_nginx_current(demo_only=False):
    name = 'rootwise_model.joblib' if demo_only else 'rootwise_nginx_model.joblib'
    model_path = MODELS / name
    if not model_path.exists():
        raise FileNotFoundError(f'Model missing: {model_path}; train it first.')
    bundle = joblib.load(model_path)
    observation = capture_nginx()
    label = str(bundle['pipeline'].predict(pd.DataFrame([observation]))[0])
    return observation, label, RECOMMENDATIONS.get(label, 'Inspect journal evidence manually.'), bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo-only', action='store_true', help='Use original demo-only model for transfer comparison')
    args = parser.parse_args()
    observation, label, recommendation, bundle = classify_nginx_current(args.demo_only)
    print(json.dumps({
        'source': 'real nginx binary in isolated user service',
        'predicted_cause': label,
        'model': bundle['name'],
        'service_active': bool(observation['service_active']),
        'observed_evidence': observation['log_text'][:1000],
        'feature_evidence': top_contributions(bundle['pipeline'], observation, label),
        'suggested_action': recommendation,
        'limitation': 'A learned prediction, not verified root cause. The model covers 4 fixed categories.',
    }, indent=2))


if __name__ == '__main__':
    main()
