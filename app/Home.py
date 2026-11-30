"""WDBC Breast Cancer Detection — Home dashboard."""
import streamlit as st

st.set_page_config(page_title="WDBC Breast Cancer Detection", layout="wide")
st.title("Breast Cancer Detection (WDBC)")
st.markdown(
    "Binary classification of fine-needle aspirate nuclei as "
    "**malignant (1)** vs **benign (0)**. Dataset: Wisconsin Diagnostic "
    "Breast Cancer, Wolberg / Street / Mangasarian (1995), via UCI ML "
    "Repository (569 cases, 30 numeric features)."
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cases", "569")
c2.metric("Malignant", "212 (37%)")
c3.metric("Benign", "357 (63%)")
c4.metric("Best test F1 (SVM)", "0.976")
st.markdown(
    "- **1_Data_Explorer**: class balance, distributions, correlations\n"
    "- **2_Model_Training**: preprocessing choices, tune 3 models with CV\n"
    "- **3_Evaluation**: held-out test metrics, ROC, single-case inference"
)
