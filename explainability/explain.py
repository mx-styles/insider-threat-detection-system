import pandas as pd
import numpy as np
import joblib
import shap
from lime.lime_tabular import LimeTabularExplainer
import os

DATA_DIR = 'data'
MODEL_DIR = 'models'

# Load data
features = pd.read_csv(os.path.join(DATA_DIR, 'merged_features.csv'))
scores = pd.read_csv(os.path.join(DATA_DIR, 'anomaly_scores.csv'))
df = pd.merge(features, scores, on='user')
X = features.drop(['user', 'is_red_team'], axis=1).values

# Select top anomaly
top_user = df.sort_values('isolation_forest', ascending=False).iloc[0]['user']
user_idx = df.index[df['user'] == top_user][0]
print(f'Explaining anomaly for user: {top_user}')

# Load model
iso = joblib.load(os.path.join(MODEL_DIR, 'isolation_forest.pkl'))

# LIME explanation - wrapper function for Isolation Forest
def iso_predict(X):
    """Wrapper that returns anomaly scores for LIME"""
    return -iso.score_samples(X)

try:
    # Create a LimeTabularExplainer
    explainer = LimeTabularExplainer(
        X, 
        feature_names=list(features.columns[1:-1]), 
        discretize_continuous=True,
        mode='regression'  # Treat as regression since we're explaining continuous anomaly scores
    )
    exp = explainer.explain_instance(X[user_idx], iso_predict, num_features=12)
    print('\nLIME Explanation (feature contributions to anomaly score):')
    for f, w in exp.as_list():
        print(f'{f}: {w:.4f}')
except Exception as e:
    print(f'\nLIME Explanation skipped: {str(e).__class__.__name__}: {str(e)}')

# SHAP explanation
try:
    explainer_shap = shap.Explainer(iso, X)
    shap_values = explainer_shap(X[user_idx:user_idx+1])
    print('\nSHAP Explanation (feature contributions to anomaly score):')
    for name, value in zip(features.columns[1:-1], shap_values.values[0]):
        print(f'{name}: {value:.3f}')
except Exception as e:
    print(f'\nSHAP Explanation skipped: {str(e)}') 