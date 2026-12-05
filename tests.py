"""Unit and Streamlit interaction checks for BreastHealth AI."""
from pathlib import Path
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from validation import LAB_LIMITS, validate_lab_values

ROOT=Path(__file__).resolve().parent
FEATURES=["Age","BMI","Glucose","Insulin","HOMA","Leptin","Adiponectin","Resistin","MCP.1"]

def launch_app():
    return AppTest.from_file(str(ROOT/"web_app.py"),default_timeout=30).run()

def find_button(at,text):
    for button in at.button:
        if text in button.label:
            return button
    raise AssertionError(f"Button containing {text!r} was not rendered")

def test_all_laboratory_fields_have_dataset_based_bounds():
    assert set(LAB_LIMITS)=={"glucose","insulin","homa","leptin","adiponectin","resistin","mcp"}
    assert all(low>0 and high>low for low,high in LAB_LIMITS.values())

def test_extreme_and_missing_values_are_rejected():
    values={"glucose":90,"insulin":8,"homa":1.2,"leptin":20,"adiponectin":10,"resistin":12,"mcp":400}
    assert validate_lab_values(values)==[]
    values["glucose"]=10**12
    assert "glucose" in validate_lab_values(values)
    values["mcp"]=None
    assert "mcp" in validate_lab_values(values)

def test_saved_model_and_normal_sample_inference():
    bundle=joblib.load(ROOT/"models"/"coimbra_model.joblib")
    assert bundle["dataset_size"]==116
    assert bundle["test_size"]==29
    assert bundle["selected_by"].startswith("5-fold stratified CV")
    assert sum(sum(row) for row in bundle["confusion_matrix"])==29
    assert len(bundle["roc_fpr"])==len(bundle["roc_tpr"])
    assert len(bundle["comparison"])==6
    sample=pd.DataFrame([[42,61/1.62**2,86,6.4,1.36,8.2,18.1,6.7,310]],columns=FEATURES)
    probabilities=bundle["model"].predict_proba(sample)[0]
    assert int(bundle["model"].predict(sample)[0]) in {1,2}
    assert abs(float(probabilities.sum())-1.0)<1e-8

def test_app_starts_in_english_with_blank_fields_and_single_header():
    at=launch_app()
    assert not at.exception
    assert len(at.number_input)==10
    assert all(widget.value is None for widget in at.number_input)
    assert at.session_state["lang"] == "en"
    assert any("Breast" in item.value or "صحة" in item.value for item in at.markdown)
    source=(ROOT/"web_app.py").read_text(encoding="utf-8")
    assert "editorial-title" in source
    assert "breasthealth-language-switch-v2" in source
    assert "dashboard-segmented" not in source
    assert "@media(max-width:600px)" in source
    assert "prefers-reduced-motion:reduce" in source

def test_empty_form_shows_required_fields_message():
    at=launch_app()
    run_button=find_button(at,"Run analysis")
    assert run_button.disabled
    assert at.session_state["screen"]=="input"

def test_demo_buttons_fill_all_fields_with_dataset_examples():
    at=launch_app()
    find_button(at,"Sample: healthy-like").click().run()
    values={widget.key:widget.value for widget in at.number_input}
    assert values["age"]==48.0
    assert values["glucose"]==70.0
    assert values["insulin"]==2.707
    assert values["mcp"]==417.114
    assert values["height"]==170.0 and values["weight"]==67.915

    find_button(at,"Sample: patient-like").click().run()
    values={widget.key:widget.value for widget in at.number_input}
    assert values["age"]==45.0
    assert values["glucose"]==74.0
    assert values["insulin"]==4.56
    assert values["resistin"]==28.0323
    assert values["mcp"]==382.955
    assert values["height"]==170.0 and values["weight"]==59.7955292206

def test_language_switch_changes_input_heading():
    at=launch_app()
    find_button(at,"EN  |  عربي").click().run()
    assert any("Breast" in item.value or "صحة" in item.value for item in at.markdown)

def test_results_dashboard_and_back_keep_previous_values():
    at=AppTest.from_file(str(ROOT/"web_app.py"),default_timeout=30)
    bundle=joblib.load(ROOT/"models"/"coimbra_model.joblib")
    bundle["name"]=bundle["model_name"]
    bundle["comparison"]=pd.DataFrame(bundle["comparison"])
    at.session_state["screen"]="results"
    at.session_state["analysis"]={
        "data":bundle,"prediction":1,"confidence":72.0,
        "class2_probability":28.0,"bmi":61/(1.62**2)
    }
    previous={"age":42.0,"height":162.0,"weight":61.0,"glucose":86.0,
              "insulin":6.4,"homa":1.36,"leptin":8.2,"adiponectin":18.1,
              "resistin":6.7,"mcp":310.0}
    for key,value in previous.items():
        at.session_state[key]=value
    at.run()
    assert not at.exception
    assert any("Confusion matrix" in item.value or "مصفوفة الالتباس" in item.value for item in at.markdown)
    find_button(at,"← Back to input").click().run()
    assert at.session_state["screen"]=="input"
    for widget in at.number_input:
        if widget.key in previous:
            assert widget.value==previous[widget.key]


def test_out_of_range_input_is_rejected_without_navigation():
    at=launch_app()
    find_button(at,"Sample: healthy-like").click().run()
    next(widget for widget in at.number_input if widget.key=="glucose").set_value(5000.0).run()
    at.run()
    run_button=find_button(at,"Run analysis")
    assert at.session_state["screen"]=="input"
    assert run_button.disabled
    assert any("outside" in item.value.lower() for item in at.error)
