"""Lightweight checks for the educational app's feature schema and model factory."""
from app import FEATURES, make_models

def test_expected_feature_schema():
    assert FEATURES == [
        "Age", "BMI", "Glucose", "Insulin", "HOMA", "Leptin",
        "Adiponectin", "Resistin", "MCP.1"
    ]

def test_six_estimators_are_available():
    models = make_models()
    assert len(models) == 6
    assert "Logistic Regression" in models
    assert "Gradient Boosting" in models
