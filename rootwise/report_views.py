"""Visual, read-only ML evaluation report for RootWise AI.

Reads artifacts already written by rootwise.cross_train. Never retrains, changes
service configuration, or uses OpenSSH data to fit a model.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rootwise.common import REPORTS

EXPECTED_CLASSES = ('normal', 'config_fault', 'port_conflict')

REPORT_LABELS = {
    'known_metrics': 'Known services · metrics only',
    'known_logs': 'Known services · logs only',
    'known_combined': 'Known services · logs + metrics',
    'known_rules': 'Known services · keyword baseline',
    'ssh_external_ml': 'Unseen OpenSSH · frozen ML model',
    'ssh_external_rules': 'Unseen OpenSSH · keyword baseline',
}

PREDICTION_FILES = {
    'known_metrics': 'cross_known_metrics.csv',
    'known_logs': 'cross_known_logs.csv',
    'known_combined': 'cross_known_combined.csv',
    'known_rules': 'cross_known_rules.csv',
    'ssh_external_ml': 'cross_ssh_unseen_ml.csv',
    'ssh_external_rules': 'cross_ssh_unseen_rules.csv',
}


def read_reports(report_dir: Path = REPORTS):
    """Return comparison dataframe and result dictionary, or clear errors."""
    comparison_file = report_dir / 'cross_service_comparison.csv'
    details_file = report_dir / 'cross_service_results.json'
    if not comparison_file.exists() or not details_file.exists():
        raise FileNotFoundError(
            'The comparison results do not exist yet. Complete data collection and run: '
            'python -m rootwise.cross_train'
        )
    comparison = pd.read_csv(comparison_file)
    data = json.loads(details_file.read_text(encoding='utf-8'))
    if not isinstance(data.get('results'), dict):
        raise ValueError(f'{details_file} has no results dictionary')
    required = {'dataset', 'features', 'algorithm', 'macro_f1', 'n_incidents'}
    if not required.issubset(comparison.columns):
        raise ValueError(f'{comparison_file} missing columns: {required - set(comparison.columns)}')
    return comparison, data


def pretty_table(comparison: pd.DataFrame, dataset: str) -> pd.DataFrame:
    subset = comparison.loc[comparison['dataset'].eq(dataset)].copy()
    if subset.empty:
        return pd.DataFrame()
    subset['Approach'] = subset['features'].map({
        'metrics': 'Metrics only', 'logs': 'Logs only',
        'combined': 'Logs + metrics', 'rules': 'Keyword rules'
    }).fillna(subset['features'])
    subset['Algorithm'] = subset['algorithm']
    subset['Macro F1 (%)'] = pd.to_numeric(subset['macro_f1'], errors='coerce').mul(100).round(1)
    subset['Incidents'] = subset['n_incidents'].astype(int)
    if 'cv_macro_f1' in subset:
        subset['Training CV F1 (%)'] = pd.to_numeric(subset['cv_macro_f1'], errors='coerce').mul(100).round(1)
    else:
        subset['Training CV F1 (%)'] = float('nan')
    return subset[['Approach', 'Algorithm', 'Macro F1 (%)', 'Training CV F1 (%)', 'Incidents']]


def class_metrics(outcome: dict) -> pd.DataFrame:
    cr = outcome.get('classification_report', {})
    records = []
    for label in EXPECTED_CLASSES:
        scores = cr.get(label)
        if not isinstance(scores, dict):
            continue
        records.append({
            'Class': label.replace('_', ' ').title(),
            'Precision (%)': round(float(scores.get('precision', 0)) * 100, 1),
            'Recall (%)': round(float(scores.get('recall', 0)) * 100, 1),
            'F1 (%)': round(float(scores.get('f1-score', 0)) * 100, 1),
            'True incidents': int(scores.get('support', 0))
        })
    return pd.DataFrame(records)


def confusion_table(outcome: dict) -> pd.DataFrame:
    labels = outcome.get('labels', [])
    values = outcome.get('confusion_matrix', [])
    if not labels or len(values) != len(labels) or any(len(row) != len(labels) for row in values):
        raise ValueError('Malformed confusion-matrix data in results JSON')
    names = [str(l).replace('_', ' ').title() for l in labels]
    table = pd.DataFrame(values, index=names, columns=names, dtype=int)
    table.index.name = 'Actual \\ Predicted'
    return table


def incident_predictions(key: str, report_dir: Path = REPORTS) -> pd.DataFrame:
    filename = PREDICTION_FILES.get(key)
    if not filename:
        return pd.DataFrame()
    path = report_dir / filename
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_csv(path)
    if not {'run_id', 'true', 'pred'}.issubset(data.columns):
        return pd.DataFrame()
    data['Correct'] = data['true'].eq(data['pred'])
    return data.rename(columns={'run_id': 'Incident ID', 'true': 'Actual', 'pred': 'Predicted'})


def render_report():
    """Render this report inside the RootWise Streamlit application."""
    import streamlit as st

    st.header('ML Model Comparison')
    st.caption('Read-only view of the results produced by cross_train.py. No model is retrained here.')
    try:
        comparison, details = read_reports()
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.warning(str(exc))
        st.code('python -m rootwise.cross_train', language='bash')
        return

    known = 'known_services_heldout'
    external = 'unseen_ssh_NO_RETRAIN'
    known_table = pretty_table(comparison, known)
    unseen_table = pretty_table(comparison, external)
    tabs = st.tabs(['Overview', 'Class-by-class', 'Confusion matrices', 'Wrong predictions', 'Export'])

    with tabs[0]:
        st.subheader('1. Held-out Nginx + Apache incidents')
        st.caption('Same service types as training, but different incident runs.')
        st.dataframe(known_table, use_container_width=True, hide_index=True)
        if not known_table.empty:
            bar = known_table.set_index('Approach')[['Macro F1 (%)']]
            st.bar_chart(bar, height=285)
            st.caption('Training CV F1 is model-selection performance, not an independent final test score.')

        st.subheader('2. OpenSSH — previously unseen service')
        if unseen_table.empty:
            st.info('No OpenSSH evaluation is present yet. Run the SSH experiments and then cross_train without --skip-ssh.')
        else:
            st.dataframe(unseen_table, use_container_width=True, hide_index=True)
            st.bar_chart(unseen_table.set_index('Approach')[['Macro F1 (%)']],
                         height=220)
            st.caption('OpenSSH is a separate test set. Compare ML vs rules *within* OpenSSH; '
                       'do not interpret the Nginx/Apache versus SSH score difference as a controlled model comparison.')

        st.info('Macro F1 gives each class equal importance. 100% means the model correctly '
                'classified every held-out incident in this particular test—not that it will '
                'diagnose arbitrary Linux failures.')

    outcomes = details['results']
    available = [(key, title) for key, title in REPORT_LABELS.items() if key in outcomes]
    if not available:
        st.error('No per-model evaluation results were found in cross_service_results.json.')
        return
    keys = [key for key, _ in available]
    label_by_key = dict(available)

    with tabs[1]:
        chosen = st.selectbox('Select evaluation', keys, format_func=lambda x: label_by_key[x], key='class_selection')
        st.subheader('Precision, recall, and F1 by fault category')
        table = class_metrics(outcomes[chosen])
        st.dataframe(table, use_container_width=True, hide_index=True)
        if not table.empty:
            st.bar_chart(table.set_index('Class')[['Precision (%)', 'Recall (%)', 'F1 (%)']],
                         height=310)
        st.caption('Recall answers: of the actual incidents in each category, how many were classified correctly?')

    with tabs[2]:
        chosen = st.selectbox('Select evaluation', keys, format_func=lambda x: label_by_key[x], key='matrix_selection')
        matrix = confusion_table(outcomes[chosen])
        st.subheader('Confusion matrix — counts of independent incidents')
        st.dataframe(matrix.style.background_gradient(axis=None), use_container_width=True)
        st.caption('Rows are the actual faults; columns are the model predictions. '
                   'Correct classifications are on the diagonal. A predicted “Unknown” may occur with keyword rules.')

    with tabs[3]:
        chosen = st.selectbox('Select evaluation', keys, format_func=lambda x: label_by_key[x], key='mistake_selection')
        predictions = incident_predictions(chosen)
        if predictions.empty:
            st.info('Detailed incident predictions are unavailable for this evaluation.')
        else:
            wrong = predictions.loc[~predictions['Correct']]
            a, b, c = st.columns(3)
            a.metric('Total incidents', len(predictions))
            b.metric('Correct', int(predictions['Correct'].sum()))
            c.metric('Incorrect', len(wrong))
            st.subheader('Misclassified incidents')
            if wrong.empty:
                st.success('No errors on the recorded held-out incidents.')
            else:
                st.dataframe(wrong[['Incident ID', 'Actual', 'Predicted']],
                             use_container_width=True, hide_index=True)
            st.download_button('Download incident predictions (CSV)',
                               data=predictions.to_csv(index=False),
                               file_name=f'{chosen}_incidents.csv', mime='text/csv')

    with tabs[4]:
        st.subheader('Data to reuse in your MS AI presentation')
        st.download_button('Download model comparison (CSV)',
                           data=comparison.to_csv(index=False),
                           file_name='rootwise_model_comparison.csv', mime='text/csv')
        st.download_button('Download detailed metrics (JSON)',
                           data=json.dumps(details, indent=2),
                           file_name='rootwise_detailed_results.json', mime='application/json')
        st.markdown('**Suggested presentation:** one comparison table, one OpenSSH ML-versus-rules '
                    'bar chart, one confusion matrix, and two examples of misclassified incidents.')
        st.caption('These values come from your own measured incidents. Do not use synthetic smoke-test scores as findings.')
