"""Run trained ML inference on current real Debian user-service logs and metrics."""
import argparse
import json
import joblib
import pandas as pd
from rootwise.common import MODELS
from rootwise.observe import capture
from rootwise.explain import top_contributions

RECOMMENDATIONS = {
    'normal': 'No incident found. Continue monitoring.',
    'config_fault': 'Review the application listen-port setting and validate it before restarting.',
    'port_conflict': 'Inspect listeners using ss -ltnp; adjust the lab service port after verifying the owner.',
    'storage_limit': 'Inspect the affected application file-size/resource limit; do not clear unrelated files.'
}


def classify_current():
    path = MODELS / 'rootwise_model.joblib'
    if not path.exists():
        raise FileNotFoundError('Train your model first: python -m rootwise.train')
    # Load only a model file produced in this trusted project. Never load an untrusted pickle.
    bundle = joblib.load(path)
    observed = capture()
    prediction = str(bundle['pipeline'].predict(pd.DataFrame([observed]))[0])
    return observed, prediction, RECOMMENDATIONS[prediction], bundle


def main():
    obs, label, recommendation, bundle = classify_current()
    print(json.dumps({'predicted_cause': label,
                      'model': bundle['name'],
                      'service_active': bool(obs['service_active']),
                      'journal_evidence': obs['log_text'][:650],
                      'recommended_action': recommendation,
                      'model_evidence': top_contributions(bundle['pipeline'],obs,label)}, indent=2))

if __name__ == '__main__':
    main()
