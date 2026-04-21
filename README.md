# Diabetes Risk Prediction with Explainable Machine Learning

## Project overview
This project predicts diabetes risk from health indicator data and compares an interpretable baseline against a stronger tree-based model. The workflow emphasizes:
- clean preprocessing
- stratified train/test splitting
- model comparison
- threshold-aware evaluation
- feature importance and SHAP interpretation

## Objective
Build a classification pipeline that estimates the probability of diabetes from clinical and behavioral indicators, while keeping the project readable, reproducible, and portfolio-ready.

## Dataset
Expected file path:
`data/raw/diabetes_binary_health_indicators_BRFSS2015.csv`

Target column:
`Diabetes_binary`

## Repository structure
```text
diabetes-risk-prediction/
├── data/
│   ├── raw/
│   │   └── diabetes_binary_health_indicators_BRFSS2015.csv
│   └── processed/
├── figures/
├── models/
├── notebooks/
│   ├── 1_eda.ipynb
│   ├── 2_modeling.ipynb
│   ├── 3_interpretability.ipynb
│   └── archive/
├── reports/
│   └── AI_Diabetes_Screening_Presentation.pptx
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Workflow
1. **EDA**
   - inspect shape, data types, class balance
   - review core distributions
   - detect potential outliers
   - summarize practical data issues

2. **Modeling**
   - create a logistic regression baseline
   - train a random forest model
   - compare ROC-AUC, PR-AUC, recall, precision, F1

3. **Interpretability**
   - rank feature importances
   - inspect SHAP values
   - translate model behavior into practical findings

## Why this project is strong
This project does not stop at accuracy. It includes threshold-aware evaluation and model interpretation, which makes it more realistic for healthcare-style classification problems where missed positive cases matter.

## How to run
1. Place the dataset in `data/raw/`
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run notebooks in order:
   - `notebooks/1_eda.ipynb`
   - `notebooks/2_modeling.ipynb`
   - `notebooks/3_interpretability.ipynb`

## Suggested talking points for interviews
- Framed the problem as a probability-based diabetes risk classification task.
- Built a reproducible pipeline instead of a single exploratory notebook.
- Compared a simple baseline with a stronger ensemble model.
- Evaluated the model with metrics beyond accuracy.
- Added interpretability to connect predictions to clinical intuition.

## Next upgrade options
- add threshold tuning
- add model calibration
- deploy with Streamlit
- package inference into a small API
