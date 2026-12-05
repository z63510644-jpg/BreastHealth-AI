# Breast Health | AI Research

A bilingual (English/Arabic) Tkinter educational prototype using the UCI Breast Cancer Coimbra dataset.

## Features
- Separate patient-data and analysis-dashboard screens
- English/Arabic interface toggle and light/dark themes
- BMI calculated from height and weight
- Six classical ML models compared with stratified 5-fold cross-validation
- Model selection uses training-only cross-validation; final metrics are computed once on a held-out test split
- Accuracy, precision, recall, F1 and ROC-AUC reporting
- Input validation and a visible educational disclaimer

## Important limitations
This is **not** a clinical tool. The UCI Coimbra dataset is small (116 records) and was not designed to validate individual diagnosis or screening. The displayed model confidence is confidence in the selected class, not an individual's probability of having cancer. Do not use the app for medical decisions.

## Run
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

The first launch downloads dataset 451 from UCI, so an internet connection is required. Tkinter must be available in the Python installation.

## Dataset inputs
The model uses Age, BMI, Glucose, Insulin, HOMA, Leptin, Adiponectin, Resistin and MCP.1. Height and weight are collected only to calculate BMI; they are not separate model predictors.
