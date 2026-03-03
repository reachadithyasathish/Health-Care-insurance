"""
Healthcare Insurance Claims Fraud Detection System
Streamlit Deployment Version
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
import streamlit as st

warnings.filterwarnings('ignore')

# ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    precision_recall_curve, f1_score,
    classification_report,
    average_precision_score,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Healthcare Fraud Detection", layout="wide")
st.title("Healthcare Insurance Claims Fraud Detection System")
st.markdown("Machine Learning + Explainable AI (XGBoost + SHAP)")

# ==============================
# SYNTHETIC DATA GENERATION
# ==============================
def generate_synthetic_claims(n_claims=50000, fraud_rate=0.05):
    np.random.seed(42)

    n_providers = 500
    n_patients = 10000

    icd10_codes = {
        'high_cost': ['C34.90', 'I21.3', 'J96.00', 'N17.9', 'G93.40'],
        'medium_cost': ['J18.9', 'K80.20', 'M54.5', 'I10', 'E11.9'],
        'low_cost': ['J06.9', 'R51', 'Z00.00', 'R10.9', 'M79.3']
    }

    cpt_codes = ['99213', '99214', '99215', '99223', '99232', '99291', '36415', '71046']

    claims = pd.DataFrame({
        'claim_id': range(1, n_claims + 1),
        'provider_id': np.random.randint(1, n_providers + 1, n_claims),
        'patient_id': np.random.randint(1, n_patients + 1, n_claims),
        'claim_date': [datetime(2024,1,1) + timedelta(days=np.random.randint(0,365))
                       for _ in range(n_claims)],
        'cpt_code': np.random.choice(cpt_codes, n_claims)
    })

    all_icd10 = icd10_codes['high_cost'] + icd10_codes['medium_cost'] + icd10_codes['low_cost']
    icd10_weights = [0.05]*5 + [0.15]*5 + [0.30]*5
    icd10_weights = np.array(icd10_weights) / sum(icd10_weights)

    claims['icd10_code'] = np.random.choice(all_icd10, n_claims, p=icd10_weights)

    cpt_base_amounts = {
        '99213': 75, '99214': 110, '99215': 150, '99223': 200,
        '99232': 80, '99291': 300, '36415': 25, '71046': 45
    }

    claims['base_amount'] = claims['cpt_code'].map(cpt_base_amounts)
    claims['claim_amount'] = claims['base_amount'] * np.random.uniform(0.9, 1.3, n_claims)

    claims['is_fraud'] = 0
    fraud_indices = np.random.choice(claims.index,
                                      int(n_claims * fraud_rate),
                                      replace=False)
    claims.loc[fraud_indices, 'is_fraud'] = 1

    claims['patient_age'] = np.random.randint(18, 90, n_claims)
    claims['days_to_payment'] = np.random.randint(5, 90, n_claims)

    return claims


# ==============================
# FEATURE ENGINEERING
# ==============================
def engineer_features(df):
    df = df.copy()

    provider_stats = df.groupby('provider_id')['claim_amount'].agg(['mean','count'])
    provider_stats.columns = ['avg_claim_amount','total_claims']
    provider_stats['provider_patient_ratio'] = provider_stats['total_claims'] / 10
    df = df.merge(provider_stats, on='provider_id')

    df['day_of_week'] = pd.to_datetime(df['claim_date']).dt.dayofweek
    df['month'] = pd.to_datetime(df['claim_date']).dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    return df


# ==============================
# MODEL TRAINING
# ==============================
@st.cache_data
def train_model():

    claims_df = generate_synthetic_claims()
    df = engineer_features(claims_df)

    le = LabelEncoder()
    df['cpt_encoded'] = le.fit_transform(df['cpt_code'])

    features = [
        'claim_amount', 'avg_claim_amount',
        'provider_patient_ratio',
        'patient_age', 'days_to_payment',
        'day_of_week', 'month', 'is_weekend',
        'cpt_encoded'
    ]

    X = df[features]
    y = df['is_fraud']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        eval_metric='aucpr',
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, X_test, y_test, features


# ==============================
# RUN TRAINING
# ==============================
with st.spinner("Training Model..."):
    model, X_test, y_test, feature_cols = train_model()

st.success("Model Training Complete!")

# ==============================
# EVALUATION
# ==============================
st.header("Model Evaluation")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

f1 = f1_score(y_test, y_pred)
ap = average_precision_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

col1, col2, col3 = st.columns(3)
col1.metric("F1 Score", round(f1,4))
col2.metric("Average Precision", round(ap,4))
col3.metric("Fraud Detected", int(cm[1,1]))

st.subheader("Confusion Matrix")
st.write(pd.DataFrame(cm,
         columns=["Pred Legit","Pred Fraud"],
         index=["Actual Legit","Actual Fraud"]))

# ==============================
# PRECISION-RECALL CURVE
# ==============================
precision, recall, _ = precision_recall_curve(y_test, y_prob)

plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
st.pyplot(plt)
plt.close()

# ==============================
# FEATURE IMPORTANCE
# ==============================
st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

st.dataframe(importance)

plt.figure()
plt.barh(importance["Feature"], importance["Importance"])
plt.gca().invert_yaxis()
plt.title("Top Features")
st.pyplot(plt)
plt.close()

# ==============================
# SHAP ANALYSIS
# ==============================
st.header("SHAP Explainability")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test[:500])

plt.figure()
shap.summary_plot(shap_values, X_test[:500], show=False)
st.pyplot(plt)
plt.close()

st.success("App Loaded Successfully")
