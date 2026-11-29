"""RootWise AI: live diagnosis plus visual, independent incident evaluation."""
import pandas as pd
import streamlit as st

from rootwise.cross_predict import classify
from rootwise.explain import top_contributions
from rootwise.report_views import render_report

st.set_page_config(page_title='RootWise AI | Cross-service ML', page_icon='🧠', layout='wide')
st.title('RootWise AI — Linux Fault Diagnosis')
st.caption('Debian 12 · ONE ML model trained on Nginx + Apache · OpenSSH held out for external testing')

live_tab, report_tab = st.tabs(['Live diagnosis', 'ML evaluation reports'])

with live_tab:
    service = st.selectbox('Analyze an isolated real-service laboratory',
                           options=['nginx', 'apache', 'ssh'],
                           format_func=lambda x: {'nginx':'Nginx','apache':'Apache HTTP Server',
                              'ssh':'OpenSSH (unseen-service test)'}[x])
    if st.button('Analyze current lab service', type='primary'):
        try:
            st.session_state['current'] = classify(service)
            st.session_state['selected'] = service
        except Exception as exc:
            st.error(str(exc))

    if 'current' in st.session_state:
        obs, label, recommendation, bundle = st.session_state['current']
        st.subheader(f'Diagnosis: {st.session_state["selected"]}')
        a, b, c = st.columns(3)
        a.metric('ML-predicted cause', label.replace('_', ' ').title())
        b.metric('Service active', 'Yes' if obs['service_active'] else 'No')
        c.metric('RAM used', f'{obs["memory_used_pct"]:.1f}%')
        st.info('Recommended manual check: ' + recommendation)
        st.caption('Prediction ≠ verified root cause. No repair is executed.')
        st.subheader('Actual evidence (sanitized)')
        st.code(obs['log_text'][:3000], language='text')
        st.subheader('ML feature influence')
        try:
            contrib = top_contributions(bundle['pipeline'], obs, label)
            if contrib:
                st.dataframe(pd.DataFrame(contrib), use_container_width=True, hide_index=True)
            else:
                st.caption('Feature contribution extraction unavailable for this model.')
        except Exception as e:
            st.caption(f'Feature interpretation unavailable: {e}')
    else:
        st.caption('Choose a service and select Analyze to run the frozen trained model.')

with report_tab:
    render_report()
