import json

import pandas as pd

from rootwise.report_views import (
    pretty_table, class_metrics, confusion_table, incident_predictions, read_reports
)


def test_report_tables_and_files(tmp_path):
    rows = [
        {'dataset':'known_services_heldout','features':'logs','algorithm':'Linear SVM',
         'C':1.0,'cv_macro_f1':.82,'macro_f1':.75,'n_incidents':12},
        {'dataset':'unseen_ssh_NO_RETRAIN','features':'combined','algorithm':'Linear SVM',
         'C':1.0,'cv_macro_f1':None,'macro_f1':.42,'n_incidents':6},
    ]
    pd.DataFrame(rows).to_csv(tmp_path/'cross_service_comparison.csv', index=False)
    outcome = {
        'incidents':12, 'macro_f1':.75,'accuracy':.75,
        'labels':['normal','config_fault','port_conflict'],
        'confusion_matrix':[[3,1,0],[0,3,1],[0,1,3]],
        'classification_report':{
            'normal':{'precision':1.,'recall':.75,'f1-score':.857,'support':4},
            'config_fault':{'precision':.6,'recall':.75,'f1-score':.667,'support':4},
            'port_conflict':{'precision':.75,'recall':.75,'f1-score':.75,'support':4},
        }
    }
    data = {'results':{'known_logs':outcome}}
    (tmp_path/'cross_service_results.json').write_text(json.dumps(data))
    comparison, result = read_reports(tmp_path)
    known = pretty_table(comparison,'known_services_heldout')
    assert known['Macro F1 (%)'].iloc[0] == 75.0
    assert known['Training CV F1 (%)'].iloc[0] == 82.0
    assert len(class_metrics(outcome)) == 3
    assert confusion_table(outcome).values.sum() == 12
    assert result['results']['known_logs']['incidents'] == 12

    pd.DataFrame({'run_id':['a','b'],'true':['normal','normal'],
                  'pred':['normal','port_conflict']}).to_csv(
        tmp_path/'cross_known_logs.csv', index=False)
    predictions=incident_predictions('known_logs',tmp_path)
    assert predictions['Correct'].tolist() == [True,False]
