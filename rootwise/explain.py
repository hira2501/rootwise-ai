"""Explain linear classifier contributions to a *single* prediction.
These are model-associated signals, not established causal explanations.
"""
import numpy as np
import pandas as pd


def top_contributions(pipeline, observation, predicted, limit=6):
    try:
        pre = pipeline.named_steps['pre']
        clf = pipeline.named_steps['clf']
        transformed = pre.transform(pd.DataFrame([observation]))
        values = transformed.toarray().ravel() if hasattr(transformed, 'toarray') else np.asarray(transformed).ravel()
        names = pre.get_feature_names_out()
        class_index = list(clf.classes_).index(predicted)
        weights = clf.coef_[class_index]
        if len(weights) != len(values):
            return []
        contributions = values * weights
        indices = np.argsort(-contributions)
        return [{'feature': str(names[i]), 'contribution': round(float(contributions[i]),4)}
                for i in indices if contributions[i] > 1e-8][:limit]
    except (AttributeError, ValueError, IndexError):
        return []
