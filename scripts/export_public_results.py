"""Export measured aggregate results only; no raw logs, private labels or paths."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent.parent
reports=root/'reports'
out=root/'docs'/'results'
out.mkdir(parents=True,exist_ok=True)

known=reports/'final_known_evaluation.json'
legacy=reports/'cross_two_stage_results.json'
if known.is_file():
    entry=json.loads(known.read_text())
    allow=('model_version','model_sha256','selected_model','development_incidents',
           'known_holdout_incidents','known_end_to_end','known_ml_faults_only','notes')
    minimal={key:entry[key] for key in allow if key in entry}
    (out/'known_evaluation.json').write_text(json.dumps(minimal,indent=2)+'\n')
    print('Exported known-service results from final training run.')
elif legacy.is_file():
    # This is the adopted model's original reported known-service evaluation.
    entry=json.loads(legacy.read_text())
    minimal={
        'model_version':'adopted-existing-two-stage-model',
        'training_services':entry.get('training_services',['nginx','apache']),
        'development_incidents':entry.get('development_incidents'),
        'known_holdout_incidents':entry.get('known_holdout_incidents'),
        'selected_model':entry.get('fault_classifier_selected'),
        'known_end_to_end':entry.get('known_end_to_end_three_class'),
        'known_ml_faults_only':entry.get('known_failure_cause_two_class'),
        'notes':['Historical report generated when this model was fitted; no refit during adoption.']
    }
    (out/'known_evaluation.json').write_text(json.dumps(minimal,indent=2)+'\n')
    print('Exported known-service results from the existing two-stage model report.')
else:
    print('No known-service report found; leaving known evaluation unclaimed.')

external=reports/'redis_holdout_results.json'
if external.is_file():
    raw=json.loads(external.read_text())
    allow=('experiment','independent_service','original_training_services','model_sha256',
           'redis_incidents','incidents_per_class','distinct_normalized_log_texts',
           'distinct_log_texts_per_class','end_to_end_accuracy','end_to_end_macro_f1',
           'end_to_end_confusion_matrix_labels','end_to_end_confusion_matrix',
           'ml_failed_only_n','ml_failed_only_accuracy','ml_failed_only_macro_f1',
           'ml_failed_only_confusion_matrix','notes')
    (out/'redis_evaluation.json').write_text(json.dumps({k:raw[k] for k in allow if k in raw},indent=2)+'\n')
    print('Exported measured Redis aggregate results.')
else:
    print('Redis results not yet measured; not publishing a placeholder score.')
print('Public aggregate files in:',out)
