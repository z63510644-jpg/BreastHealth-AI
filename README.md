# BreastHealth AI

Bilingual Arabic/English Streamlit learning project using the **UCI Breast Cancer Coimbra** dataset.

> **Educational use only.** This is not a medical device, screening tool, diagnosis, or personal risk calculator. The dataset contains only 116 records and cannot validate decisions about an individual.

## Included
- Two-screen input and results dashboard, with Arabic/English switching.
- Local dataset at `data/coimbra.csv`; the web app does not download data at startup.
- Pre-trained pipeline at `models/coimbra_model.joblib`, loaded once using Streamlit's resource cache.
- Six classical ML pipelines compared with stratified 5-fold CV on the training split only.
- The model is selected by mean CV ROC-AUC, fitted on the training split, and the held-out test split (29 records) is evaluated once.
- Test-set confusion matrix, ROC curve, Accuracy, Precision, Recall, F1 and ROC-AUC.
- Dataset-based input sanity bounds for lab fields. These are software guards with a margin, not clinical reference intervals.
- Input values are preserved when returning from results; the Clear button resets them.

## Dataset attribution
Breast Cancer Coimbra, UCI Machine Learning Repository, 116 records (52 controls and 64 cases), DOI [10.24432/C52P59](https://doi.org/10.24432/C52P59). Licensed CC BY 4.0; attribution is required. The local CSV is included for offline startup.

## Run
Python 3.11 recommended:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run web_app.py
```

## Rebuild model
```bash
python train_model.py
```
This reads the local CSV, creates one stratified 75/25 split (87 train / 29 test), selects among six pipelines using 5-fold CV on training data only, then evaluates the selected pipeline on the held-out test set once. Seed: 42. Test results are never used for selection.

## Saved evaluation snapshot

Selected model: **SVM**. These metrics are calculated on the held-out test split of **29 records** after CV-only model selection:

| Metric | Test result |
|---|---:|
| Accuracy | 0.655 |
| Precision | 0.800 |
| Recall | 0.500 |
| F1 | 0.615 |
| ROC-AUC | 0.827 |

Confusion matrix (rows are actual labels 1 and 2; columns are predicted labels 1 and 2):

| | Predicted 1 | Predicted 2 |
|---|---:|---:|
| Actual 1 | 11 | 2 |
| Actual 2 | 8 | 8 |

This is one small educational experiment, not real-world diagnostic or screening performance.

## Tests
```bash
pytest -q tests.py
```
GitHub Actions runs these checks on pushes and pull requests to `main`.

## Legacy prototype
`app.py` is retained as an older Tkinter desktop prototype. The recommended web interface is `web_app.py`.
