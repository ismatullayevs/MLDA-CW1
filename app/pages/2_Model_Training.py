"""Page 2: preprocessing choices + model training with CV."""
import pandas as pd
import streamlit as st
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, cross_val_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

st.set_page_config(page_title="Model Training", layout="wide")
st.title("Model Training")

COLS = ['id', 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean',
        'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
        'concavepoints_mean', 'symmetry_mean', 'fractaldim_mean', 'radius_se',
        'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
        'compactness_se', 'concavity_se', 'concavepoints_se', 'symmetry_se',
        'fractaldim_se', 'radius_worst', 'texture_worst', 'perimeter_worst',
        'area_worst', 'smoothness_worst', 'compactness_worst',
        'concavity_worst', 'concavepoints_worst', 'symmetry_worst',
        'fractaldim_worst']


@st.cache_data
def load():
    df = pd.read_csv("data/wdbc.data", header=None, names=COLS)
    X = df.drop(columns=["id", "diagnosis"])
    y = (df["diagnosis"] == "M").astype(int)
    return X, y


X, y = load()
test_size = st.slider("Test size", 0.1, 0.3, 0.2, 0.05)
model_name = st.selectbox("Model", ["logreg", "rf", "svm"])
C = st.select_slider("C (logreg/svm)", [0.1, 0.5, 1.0, 2.0, 10.0], value=1.0)
n_est = st.select_slider("Trees (rf)", [100, 200, 400], value=200)

if st.button("Train with 5-fold CV"):
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=test_size,
                                      random_state=42, stratify=y)
    if model_name == "logreg":
        est = Pipeline([("sc", StandardScaler()),
                        ("clf", LogisticRegression(C=C, max_iter=5000))])
    elif model_name == "rf":
        est = RandomForestClassifier(n_estimators=n_est, random_state=42)
    else:
        est = Pipeline([("sc", StandardScaler()),
                        ("clf", SVC(C=C, kernel="rbf", probability=True))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(est, Xtr, ytr, cv=cv, scoring="roc_auc")
    st.write(f"CV ROC-AUC: mean={scores.mean():.4f} std={scores.std():.4f}")
    st.write({f"fold_{i+1}": round(float(s), 4)
              for i, s in enumerate(scores)})
    st.info("Full grid tuning lives in notebooks/02_modeling.ipynb; "
            "this page reruns your chosen config with CV.")
