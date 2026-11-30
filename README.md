# Predictive Maintenance Intelligence

A Streamlit machine-learning website for predicting machine failure from AI4I 2020 sensor readings.

## Run in VS Code
1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open the extracted `predictive_maintenance_project` folder in VS Code.
4. Open Terminal > New Terminal.
5. Create and activate a virtual environment (recommended):
   - Windows: `python -m venv .venv`
   - Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
6. Install dependencies: `python -m pip install -r requirements.txt`
7. Start website: `python -m streamlit run app.py`
8. The browser opens the local website. If it does not, open the Local URL printed in the terminal.

The first run downloads `ai4i2020.csv` from the UCI repository into `data/`. Internet access is required only for the initial download.

## Features
- Overview of failure distribution and sensor data
- Three-model comparison: Logistic Regression, Random Forest, Gradient Boosting
- Precision, recall, F1-score, ROC-AUC and confusion matrix
- Interactive sensor input and failure probability estimate
- Training-only random oversampling to address class imbalance
- Identifier and failure-mode target columns excluded to avoid leakage

## Important
This is an educational prototype using a synthetic dataset. It is not a certified industrial safety or maintenance decision system. Validate with real plant data and qualified engineers before operational use.

## Dataset
Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
License: CC BY 4.0. Please retain attribution.
