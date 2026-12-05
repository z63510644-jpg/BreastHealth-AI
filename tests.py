"""Lightweight checks for the feature schema and model factory."""
from app import FEATURES, build_models

def test_expected_feature_schema():
    assert FEATURES == [
        "Age", "BMI", "Glucose", "Insulin", "HOMA", "Leptin",
        "Adiponectin", "Resistin", "MCP.1"
    ]

def test_six_estimators_are_available():
    models = build_models()
    assert len(models) == 6
    assert "Logistic Regression" in models
    assert "Gradient Boosting" in models
