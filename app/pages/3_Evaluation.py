"""Page 3: held-out evaluation + single-case inference."""
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             RocCurveDisplay)

st.set_page_config(page_title="Evaluation", layout="wide")
st.title("Evaluation + Inference")

COLS = ['id', 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean',
        'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
        'concavepoints_mean', 'symmetry_mean', 'fractaldim_mean', 'radius_se',
        'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
        'compactness_se', 'concavity_se', 'concavepoints_se', 'symmetry_se',
        'fractaldim_se', 'radius_worst', 'texture_worst', 'perimeter_worst',
        'area_worst', 'smoothness_worst', 'compactness_worst',
        'concavity_worst', 'concavepoints_worst', 'symmetry_worst',
        'fractaldim_worst']

bundle = joblib.load("app/best_model.pkl")
model, feats = bundle["model"], bundle["features"]

df = pd.read_csv("data/wdbc.data", header=None, names=COLS)
X = df.drop(columns=["id", "diagnosis"])
y = (df["diagnosis"] == "M").astype(int)
_, Xte, _, yte = train_test_split(X, y, test_size=0.2, random_state=42,
                                  stratify=y)
p, pr = model.predict(Xte), model.predict_proba(Xte)[:, 1]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accuracy", f"{accuracy_score(yte, p):.4f}")
c2.metric("Precision", f"{precision_score(yte, p):.4f}")
c3.metric("Recall", f"{recall_score(yte, p):.4f}")
c4.metric("F1", f"{f1_score(yte, p):.4f}")
c5.metric("ROC-AUC", f"{roc_auc_score(yte, pr):.4f}")
st.write("Confusion matrix [[TN FP] [FN TP]]:")
st.write(confusion_matrix(yte, p).tolist())
fig, ax = plt.subplots()
RocCurveDisplay.from_estimator(model, Xte, yte, ax=ax, name="SVM (saved)")
st.pyplot(fig)

st.subheader("Single-case inference (top-5 mean features)")
vals = {}
for f in ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
          'concavity_mean']:
    vals[f] = st.slider(f, float(X[f].min()), float(X[f].max()),
                       float(X[f].median()))
if st.button("Predict"):
    row = pd.DataFrame([{f: vals.get(f, X[f].median()) for f in feats}])
    proba = float(model.predict_proba(row)[0, 1])
    st.write(f"P(malignant) = {proba:.3f} -> "
             f"{'MALIGNANT' if proba >= 0.5 else 'BENIGN'}")
