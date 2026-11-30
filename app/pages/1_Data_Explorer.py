"""Page 1: data exploration."""
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Data Explorer", layout="wide")
st.title("Data Explorer")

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
    return df


df = load()
st.write(f"Shape: {df.shape[0]} rows x {df.shape[1]-2} features (+ id, target)")
st.dataframe(df.head(10))
st.bar_chart(df["diagnosis"].value_counts())

feat = st.selectbox("Histogram by class", [c for c in COLS if c not in ("id", "diagnosis")],
                    index=2)
fig, ax = plt.subplots()
for lab, sub in df.groupby("diagnosis"):
    ax.hist(sub[feat], bins=25, alpha=0.6, label=lab)
ax.legend()
ax.set_title(feat)
st.pyplot(fig)

if st.checkbox("Show correlation matrix (30x30)", value=True):
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    im = ax2.imshow(df.drop(columns=["id", "diagnosis"]).corr().values,
                    vmin=-1, vmax=1)
    ax2.set_title("Feature correlations")
    fig2.colorbar(im, ax=ax2, label="Pearson r")
    st.pyplot(fig2)
