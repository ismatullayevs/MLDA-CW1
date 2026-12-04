# Breast Cancer Detection — WDBC (MLDA CW1)

Binary classification of breast tumours (malignant vs benign) from
fine-needle aspirate nuclear features.

Dataset: Wisconsin Diagnostic Breast Cancer (WDBC), Wolberg / Street /
Mangasarian (1995), via UCI ML Repository (ID 17).
Raw files in `data/`: `wdbc.data`, `wdbc.names`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Notebook:

```bash
jupyter notebook notebooks/
```

App:

```bash
streamlit run app/Home.py
```

## Structure

- `data/` — raw UCI files (never edit; preprocessing happens in code)
- `notebooks/` — EDA, preparation, 3-model training and test evaluation
- `app/` — multi-page Streamlit app
- `report/` — written report draft

Streamlit app link: https://mlda-cw1.streamlit.app
