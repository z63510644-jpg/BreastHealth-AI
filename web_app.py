import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from validation import LAB_LIMITS, validate_lab_values
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

st.set_page_config(page_title="BreastHealth AI", page_icon="🧬", layout="wide")

FEATURES = ["Age", "BMI", "Glucose", "Insulin", "HOMA", "Leptin", "Adiponectin", "Resistin", "MCP.1"]
SEED = 42
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "coimbra_model.joblib"

TEXT = {
 "en": {
  "subtitle":"Educational machine-learning research • UCI Coimbra dataset",
  "input":"Patient data","results":"Model results","about":"About the project",
  "heading":"Start Analysis","intro":"Provide measurements to compare models.",
  "age":"Age (years)","height":"Height (cm)","weight":"Weight (kg)","glucose":"Glucose","insulin":"Insulin","homa":"HOMA","leptin":"Leptin","adiponectin":"Adiponectin","resistin":"Resistin","mcp":"MCP.1",
  "run":"Run analysis","clear":"Clear all fields","need":"Please complete every field using a valid positive number.",
  "loading":"Loading the saved model…",
  "prediction":"Model classification","confidence":"Confidence in predicted class","disease_probability":"Model output for dataset class 2",
  "control":"Control group (dataset label 1)","patient":"Case group (dataset label 2)","metrics":"Held-out test performance","test_context":"Final metrics are calculated once on the held-out test split ({test_size} records); model selection used training-only cross-validation. Dataset size: {dataset_size} records.","comparison":"Cross-validation model comparison","confusion_matrix":"Confusion matrix — test set","roc_curve":"ROC curve — test set","actual_1":"Actual 1","actual_2":"Actual 2","predicted_1":"Predicted 1","predicted_2":"Predicted 2","bounds_note":"Input limits use the dataset range plus a margin; they are not medical reference ranges.","range_error":"One or more laboratory values are outside the allowed dataset-based input bounds.","model_error":"The saved model could not be loaded. Please contact the project maintainer.",
  "model":"Selected model","bmi":"Calculated BMI","accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1 score","auc":"ROC-AUC",
  "probability_note":"This percentage is an uncalibrated model output from a small dataset (116 records), not a real medical probability or an individual diagnosis.",
  "notice":"Educational project only — not a medical device. The small Coimbra dataset does not validate screening, diagnosis, or an individual's disease risk. Never use this result to make healthcare decisions.",
  "about_text":"This project compares six classical machine-learning pipelines on the UCI Breast Cancer Coimbra dataset (116 records). Model selection uses stratified cross-validation on the training split; the held-out test split is reserved for final evaluation.",
  "dataset":"Dataset","features":"Input features","sample_note":"Sample values are illustrative interface examples, not real patient records or recommended clinical ranges.",
  "complete":"Analysis complete.","result_heading":"Analysis overview","sample_title":"Sample Data",
  "sample_caption":"Choose a sample profile to fill the fields.",
  "sample_placeholder":"Choose a sample profile…","sample_names":["Sample profile 01","Sample profile 02","Sample profile 03"],
  "core":"Personal measurements","lab":"Laboratory measurements","input_step":"PATIENT DATA","results_step":"MODEL RESULTS",
  "back":"Back to input","performance":"MODEL PERFORMANCE","empty_results":"Run an analysis from the input screen to see the results here.",
  "load_error":"The dataset or models could not be loaded. Please try again.","language":"العربية","brand_kicker":"BREAST HEALTH • AI RESEARCH",
  "table_model":"Model","table_accuracy":"CV Accuracy","table_f1":"CV F1","table_auc":"CV ROC-AUC"
 },
 "ar": {
  "subtitle":"مشروع تعليمي للتعلم الآلي • مجموعة بيانات UCI Coimbra",
  "input":"بيانات المريض","results":"نتائج النموذج","about":"عن المشروع",
  "heading":"ابدأ التحليل","intro":"أدخل البيانات المطلوبة لمقارنة النماذج.",
  "age":"العمر (بالسنوات)","height":"الطول (سم)","weight":"الوزن (كجم)","glucose":"الجلوكوز","insulin":"الإنسولين","homa":"مؤشر HOMA","leptin":"اللبتين","adiponectin":"أديبونيكتين","resistin":"ريزيستين","mcp":"MCP.1",
  "run":"ابدأ التحليل","clear":"مسح جميع الحقول","need":"من فضلك أدخل قيمة رقمية موجبة في كل الحقول.",
  "loading":"جارٍ تحميل النموذج المحفوظ…",
  "prediction":"تصنيف النموذج","confidence":"ثقة النموذج في التصنيف","disease_probability":"ناتج النموذج للفئة الثانية في مجموعة البيانات",
  "control":"مجموعة الضبط (التصنيف رقم 1)","patient":"مجموعة الحالات (التصنيف رقم 2)","metrics":"أداء النموذج على بيانات الاختبار","test_context":"المقاييس التالية محسوبة مرة واحدة على مجموعة الاختبار المنفصلة ({test_size} سجلًا)، بعد اختيار النموذج بالتحقق المتقاطع على بيانات التدريب فقط. حجم مجموعة البيانات: {dataset_size} سجلًا.","comparison":"مقارنة النماذج بالتحقق المتقاطع","confusion_matrix":"مصفوفة الالتباس — بيانات الاختبار","roc_curve":"منحنى ROC — بيانات الاختبار","actual_1":"الفئة الفعلية ١","actual_2":"الفئة الفعلية ٢","predicted_1":"الفئة المتوقعة ١","predicted_2":"الفئة المتوقعة ٢","bounds_note":"حدود الإدخال مبنية على نطاق مجموعة البيانات مع هامش إضافي، وليست نطاقات مرجعية طبية.","range_error":"هناك قيمة معملية واحدة أو أكثر خارج حدود الإدخال المسموح بها بناءً على مجموعة البيانات.","model_error":"تعذر تحميل النموذج المحفوظ. يرجى مراجعة مسؤول المشروع.",
  "model":"النموذج المختار","bmi":"مؤشر كتلة الجسم المحسوب","accuracy":"الدقة","precision":"الإحكام","recall":"الاستدعاء","f1":"درجة F1","auc":"المساحة تحت المنحنى",
  "probability_note":"هذه النسبة ناتج غير مُعاير لنموذج دُرّب على مجموعة صغيرة (116 سجلًا)، وليست احتمالًا طبيًا حقيقيًا أو تشخيصًا فرديًا.",
  "notice":"هذا مشروع تعليمي فقط وليس جهازًا طبيًا. مجموعة Coimbra صغيرة ولا تثبت صلاحية الفحص أو التشخيص أو تقدير خطر المرض لشخص بعينه. لا تستخدم النتيجة لاتخاذ قرارات صحية.",
  "about_text":"يقارن المشروع ستة نماذج تقليدية للتعلم الآلي باستخدام مجموعة بيانات UCI Breast Cancer Coimbra التي تضم 116 سجلًا. يتم اختيار النموذج بالتحقق المتقاطع الطبقي على بيانات التدريب، ثم تُستخدم بيانات الاختبار المنفصلة للتقييم النهائي فقط.",
  "dataset":"مجموعة البيانات","features":"الخصائص المدخلة","sample_note":"القيم التجريبية أمثلة لتجربة الواجهة فقط، وليست سجلات مرضى حقيقية أو نطاقات طبية موصى بها.",
  "complete":"اكتمل التحليل.","result_heading":"ملخص التحليل","sample_title":"البيانات التجريبية",
  "sample_caption":"اختر مجموعة لتعبئة الحقول تلقائيًا.",
  "sample_placeholder":"اختر مجموعة تجريبية…","sample_names":["المجموعة التجريبية ١","المجموعة التجريبية ٢","المجموعة التجريبية ٣"],
  "core":"القياسات الأساسية","lab":"القياسات المعملية","input_step":"بيانات المريض","results_step":"نتائج النموذج",
  "back":"العودة إلى الإدخال","performance":"أداء النماذج","empty_results":"ابدأ التحليل من شاشة إدخال البيانات لعرض النتائج هنا.",
  "load_error":"تعذر تحميل مجموعة البيانات أو تجهيز النماذج. حاول مرة أخرى.","language":"English","brand_kicker":"صحة الثدي • أبحاث الذكاء الاصطناعي",
  "table_model":"النموذج","table_accuracy":"دقة التحقق","table_f1":"درجة F1","table_auc":"المساحة تحت المنحنى"
 }
}

if "lang" not in st.session_state:
    st.session_state.lang = "ar"
if "analysis" not in st.session_state:
    st.session_state.analysis = None

lang = st.session_state.lang
t = TEXT[lang]

st.markdown("""
<style>
:root{
 --canvas:#FBFBFD;--surface:#FFFFFF;--hairline:#E5E5EA;--ink:#1D1D1F;
 --secondary:#6E6E73;--blue:#0071E3;--blue-soft:#EAF3FF;
 --red:#FF3B30;--green:#34C759;--field:#F5F5F7;
 --card-shadow:0 4px 24px rgba(0,0,0,.06);
}
html,body,[class*="css"]{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text",Inter,"Helvetica Neue",sans-serif;}
.stApp{background:var(--canvas);color:var(--ink);}
.block-container{max-width:980px;padding:2.2rem clamp(1rem,3vw,2rem) 4rem;}
#MainMenu,footer,[data-testid="stStatusWidget"]{visibility:hidden;}
[data-testid="stHeader"]{background:rgba(251,251,253,.78);backdrop-filter:blur(20px);}
.page-heading{text-align:center;padding:.35rem 0 1.25rem;animation:fade-rise .28s ease-out both;}
.page-heading h1{font-size:clamp(2rem,5vw,2.5rem);font-weight:600;letter-spacing:-.02em;line-height:1.12;color:var(--ink);margin:0 0 .5rem;}
.page-heading p{font-size:13px;color:var(--secondary);margin:0;line-height:1.5;}
.section-heading{font-size:24px;font-weight:600;letter-spacing:-.015em;color:var(--ink);margin:0 0 .35rem;}
.section-caption,.stCaption{font-size:13px!important;line-height:1.5;color:var(--secondary)!important;}
.stMarkdown p,.stText{font-size:17px;line-height:1.47;color:var(--ink);}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--surface);border:1px solid var(--hairline)!important;border-radius:20px!important;padding:0!important;box-shadow:var(--card-shadow);animation:fade-rise .26s ease-out both;}
[data-testid="stVerticalBlockBorderWrapper"]>div{padding:24px;}
[data-testid="stWidgetLabel"] p{font-size:15px;font-weight:500;color:var(--ink);margin-bottom:.35rem;}
[data-testid="stNumberInput"] input,[data-testid="stSelectbox"] input{background:var(--field)!important;border:1px solid transparent!important;border-radius:12px!important;min-height:46px;color:var(--ink);}
[data-testid="stNumberInput"] input:focus,[data-testid="stSelectbox"] input:focus{outline:3px solid rgba(0,113,227,.18)!important;border-color:var(--blue)!important;box-shadow:none!important;}
[data-testid="stNumberInput"] button{background:var(--field)!important;border:0!important;}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--hairline);border-radius:18px;padding:18px;min-height:112px;box-shadow:0 3px 16px rgba(0,0,0,.035);overflow-wrap:anywhere;transition:transform .22s ease,box-shadow .22s ease;}
[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:var(--card-shadow);}
[data-testid="stMetricLabel"]{font-size:13px;color:var(--secondary);white-space:normal;line-height:1.4;}
[data-testid="stMetricValue"]{font-size:25px;font-weight:600;color:var(--ink);letter-spacing:-.02em;}
.stButton>button{border-radius:980px;min-height:46px;padding:.55rem 1.25rem;font-size:16px;font-weight:500;background:#fff;color:var(--ink);border:1px solid var(--hairline);transition:transform .16s ease,background .16s ease,box-shadow .16s ease;}
.stButton>button:hover{border-color:#C8C8CE;background:#F7F7F9;box-shadow:0 3px 12px rgba(0,0,0,.05);}
.stButton>button:active{transform:scale(.98);}
.stButton>button:focus-visible,[data-testid="stNumberInput"] input:focus-visible{outline:3px solid rgba(0,113,227,.25);outline-offset:2px;}
.stButton>button[kind="primary"]{background:var(--blue)!important;color:#fff!important;border-color:var(--blue)!important;min-height:50px;font-size:17px;font-weight:500;}
.stButton>button[kind="primary"]:hover{background:#0066CC!important;}
div[data-testid="stAlert"]{border-radius:16px;border:1px solid rgba(255,59,48,.16);background:#FFF2F1;color:#8F211B;padding:1rem 1.1rem;}
div[data-testid="stAlert"] p{color:inherit;}
div[data-testid="stDataFrame"]{border:1px solid var(--hairline);border-radius:16px;overflow:hidden;}
hr{border-color:var(--hairline);}
.segmented-wrap{display:flex;justify-content:center;margin:0 auto 2.1rem;}
[data-testid="stRadio"]{display:flex;justify-content:center;}
[data-testid="stRadio"]>div{display:flex;justify-content:center;gap:3px;padding:4px;border:1px solid rgba(229,229,234,.9);border-radius:980px;background:rgba(245,245,247,.78);backdrop-filter:blur(20px);width:max-content;max-width:100%;margin:0 auto;}
[data-testid="stRadio"] label{padding:.42rem 1.15rem;border-radius:980px;color:var(--secondary);font-size:14px;font-weight:500;white-space:nowrap;}
[data-testid="stRadio"] label:has(input:checked){background:#fff;color:var(--ink);box-shadow:0 1px 4px rgba(0,0,0,.10);}
[data-testid="stRadio"] label p{font-size:14px;margin:0;}
[data-testid="stRadio"] input{display:none;}
.result-hero{display:flex;align-items:center;gap:28px;padding:28px;border:1px solid var(--hairline);border-radius:24px;background:#fff;box-shadow:var(--card-shadow);margin:.4rem 0 1.1rem;animation:fade-rise .28s ease-out both;}
.ring{width:154px;height:154px;flex:0 0 154px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(var(--blue) var(--score),#E9E9ED 0);position:relative;}
.ring:before{content:"";position:absolute;inset:9px;border-radius:50%;background:#fff;}
.ring-center{position:relative;z-index:1;text-align:center;}
.ring-value{font-size:35px;font-weight:600;letter-spacing:-.04em;line-height:1.1;color:var(--ink);}
.ring-label{font-size:12px;color:var(--secondary);margin-top:5px;}
.result-copy{min-width:0;flex:1;}
.result-copy h2{font-size:24px;font-weight:600;letter-spacing:-.02em;margin:0 0 7px;color:var(--ink);}
.result-copy p{font-size:15px;line-height:1.5;color:var(--secondary);margin:0;}
.result-note{margin-top:14px;padding:11px 14px;border-radius:12px;background:#F5F5F7;color:var(--secondary);font-size:13px;line-height:1.5;}
.bmi-live{padding:.8rem 1rem;border-radius:12px;background:var(--field);border:1px solid transparent;margin:.45rem 0 .25rem;}
.bmi-live .muted-note{font-size:13px;color:var(--secondary);}
.bmi-live strong{font-size:1.45rem;color:var(--ink);}
.chart-card{padding:16px;border:1px solid var(--hairline);border-radius:18px;background:#fff;}
@keyframes fade-rise{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:translateY(0)}}
@media(max-width:700px){
 .block-container{padding:1.2rem .85rem 2.5rem;}
 .page-heading{padding:.35rem 0 1rem;}
 .page-heading h1{font-size:32px;}
 [data-testid="stVerticalBlockBorderWrapper"]>div{padding:17px;}
 .stHorizontalBlock{flex-wrap:wrap;gap:12px!important;}
 .stHorizontalBlock>[data-testid="column"]{flex:1 1 100%!important;min-width:100%!important;width:100%!important;}
 .stHorizontalBlock:has([data-testid="stMetric"]){display:flex;flex-wrap:wrap;}
 .stHorizontalBlock:has([data-testid="stMetric"])>[data-testid="column"]{flex:1 1 calc(50% - 8px)!important;min-width:calc(50% - 8px)!important;width:calc(50% - 8px)!important;}
 [data-testid="stMetric"]{padding:13px;min-height:95px;}
 [data-testid="stMetricValue"]{font-size:21px;}
 .result-hero{flex-direction:column;align-items:center;text-align:center;padding:22px 16px;gap:18px;}
 .ring{width:138px;height:138px;flex-basis:138px;}
 .ring-value{font-size:32px;}
 .result-copy h2{font-size:21px;}
 [data-testid="stRadio"]>div{width:100%;justify-content:center;}
 [data-testid="stRadio"] label{flex:1 1 0;padding:.45rem .5rem;text-align:center;}
 .stButton>button{width:100%;}
}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.01ms!important;}
}
</style>
""", unsafe_allow_html=True)

if lang == "ar":
    st.markdown("""
    <style>
    html,body,[class*="css"]{font-family:"SF Arabic","IBM Plex Sans Arabic",Cairo,-apple-system,BlinkMacSystemFont,sans-serif!important;}
    [data-testid="stAppViewContainer"]{direction:rtl;}
    [data-testid="stAppViewContainer"] .stMarkdown,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] [data-testid="stMetric"]{text-align:right;}
    [data-testid="stAppViewContainer"] input{direction:rtl;text-align:right;}
    .page-heading{text-align:right;}
    .result-hero{direction:rtl;}
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    """Load the checked-in model and fixed test metadata once per process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing saved model: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    bundle["name"] = bundle["model_name"]
    bundle["comparison"] = pd.DataFrame(bundle["comparison"])
    return bundle


def render_result(result):
    data = result["data"]
    pred = result["prediction"]
    score = max(0.0, min(100.0, result["class2_probability"]))
    result_title = t["patient"] if pred == 2 else t["control"]
    st.markdown(
        "<div class='result-hero'><div class='ring' style='--score:" + f'{score:.1f}' + "'>"
        + "<div class='ring-center'><div class='ring-value'>" + f'{score:.1f}%' + "</div>"
        + "<div class='ring-label'>" + t["disease_probability"] + "</div></div></div>"
        + "<div class='result-copy'><h2>" + result_title + "</h2><p>" + t["prediction"] + "</p>"
        + "<div class='result-note'>" + t["probability_note"] + "</div></div></div>",
        unsafe_allow_html=True
    )
    a, b, c = st.columns(3)
    a.metric(t["confidence"], f'{result["confidence"]:.1f}%')
    b.metric(t["bmi"], f'{result["bmi"]:.1f}')
    c.metric(t["model"], data["name"])
    st.markdown("## " + t["metrics"])
    st.caption(t["test_context"].format(test_size=data["test_size"], dataset_size=data["dataset_size"]))
    labels = [("Accuracy","accuracy"),("Precision","precision"),("Recall","recall"),("F1","f1"),("ROC-AUC","auc")]
    cols = st.columns(5)
    for col,(key,label) in zip(cols,labels):
        col.metric(t[label],f'{data["metrics"][key]:.3f}')
    st.caption(str(data["test_size"]) + " " + ("test rows" if lang == "en" else "سجل اختبار"))
    with st.expander(t["confusion_matrix"], expanded=True):
        st.markdown("### " + t["confusion_matrix"])
        cm_values = data["confusion_matrix"]
        max_value = max(max(row) for row in cm_values) or 1
        headers = [t["predicted_1"], t["predicted_2"]]
        table_html = "<table style='width:100%;border-collapse:separate;border-spacing:6px;text-align:center'><thead><tr><th></th>"
        table_html += "".join("<th style='padding:10px;color:#6E6E73;font-size:13px'>" + str(label) + "</th>" for label in headers)
        table_html += "</tr></thead><tbody>"
        for row_index, row in enumerate(cm_values):
            actual_label = t["actual_1"] if row_index == 0 else t["actual_2"]
            table_html += "<tr><th style='padding:10px;text-align:start;color:#6E6E73;font-size:13px'>" + actual_label + "</th>"
            for value in row:
                alpha = 0.10 + (float(value) / max_value) * 0.48
                table_html += "<td style='padding:16px 10px;border-radius:10px;background:rgba(0,113,227," + f'{alpha:.2f}' + ");color:#12385F;font-weight:600'>" + str(value) + "</td>"
            table_html += "</tr>"
        table_html += "</tbody></table>"
        st.markdown(table_html, unsafe_allow_html=True)
    with st.expander(t["roc_curve"], expanded=True):
        roc_data = pd.DataFrame({"False Positive Rate":data["roc_fpr"],"True Positive Rate":data["roc_tpr"]})
        st.line_chart(roc_data, x="False Positive Rate", y="True Positive Rate", height=280, use_container_width=True, color="#0071E3")


# Two-screen flow: the app opens on a clean input screen and moves to results after Run.
if "screen" not in st.session_state:
    st.session_state.screen = "input"

SAMPLES = {
    "Sample 01": {"age": 42.0, "height": 162.0, "weight": 61.0, "glucose": 86.0, "insulin": 6.4, "homa": 1.36, "leptin": 8.2, "adiponectin": 18.1, "resistin": 6.7, "mcp": 310.0},
    "Sample 02": {"age": 56.0, "height": 168.0, "weight": 76.0, "glucose": 104.0, "insulin": 12.8, "homa": 3.29, "leptin": 21.5, "adiponectin": 9.4, "resistin": 12.6, "mcp": 520.0},
    "Sample 03": {"age": 64.0, "height": 157.0, "weight": 70.0, "glucose": 119.0, "insulin": 18.2, "homa": 5.34, "leptin": 31.0, "adiponectin": 5.8, "resistin": 19.3, "mcp": 690.0},
}
FIELD_KEYS = list(next(iter(SAMPLES.values())).keys())

def apply_sample():
    selected = st.session_state.get("sample_choice")
    if selected in SAMPLES:
        for key, value in SAMPLES[selected].items():
            st.session_state[key] = value

def reset_inputs():
    for key in FIELD_KEYS:
        st.session_state[key] = None
    st.session_state.sample_choice = None

for key in FIELD_KEYS:
    if key not in st.session_state:
        st.session_state[key] = None

try:
    MODEL_BUNDLE = load_model_bundle()
except Exception:
    MODEL_BUNDLE = None

# Minimal title area and centered iOS-style segmented dashboard switch.
lang_col, title_col, spacer_col = st.columns([1, 4, 1], vertical_alignment="center")
with lang_col:
    if st.button(t["language"], key="breasthealth-language-switch", use_container_width=True):
        st.session_state.lang = "ar" if lang == "en" else "en"
        st.rerun()
with title_col:
    st.markdown(
        "<div class='page-heading'><h1>BreastHealth AI</h1><p>" + t["subtitle"] + "</p></div>",
        unsafe_allow_html=True
    )
st.markdown("<div class='segmented-wrap'>", unsafe_allow_html=True)
if "dashboard_nav_version" not in st.session_state:
    st.session_state.dashboard_nav_version = 0

def sync_dashboard_tab():
    active_key = st.session_state.dashboard_widget_key
    st.session_state.screen = st.session_state[active_key]
    st.session_state.dashboard_nav_version += 1

tab_options = ["input", "results"]
dashboard_widget_key = "breasthealth-dashboard-segmented-" + str(st.session_state.dashboard_nav_version)
st.session_state.dashboard_widget_key = dashboard_widget_key
st.radio(
    "Dashboard tabs",
    options=tab_options,
    index=0 if st.session_state.screen == "input" else 1,
    format_func=lambda value: t["input"] if value == "input" else t["results"],
    horizontal=True,
    label_visibility="collapsed",
    key=dashboard_widget_key,
    on_change=sync_dashboard_tab
)
st.markdown("</div>", unsafe_allow_html=True)

if st.session_state.screen == "input":
    input_left, input_right = st.columns(2)
    with input_left.container(border=True):
        st.markdown("## " + ("Basics" if lang == "en" else "البيانات الأساسية"))
        st.caption(t["intro"])
        st.markdown("**" + t["sample_title"] + "**")
        st.caption(t["sample_caption"])
        st.selectbox(
            "Sample data" if lang == "en" else "البيانات التجريبية",
            options=list(SAMPLES.keys()),
            format_func=lambda value: t["sample_names"][list(SAMPLES.keys()).index(value)],
            index=None, placeholder=t["sample_placeholder"],
            key="sample_choice", on_change=apply_sample
        )
        age_col, height_col = st.columns(2)
        age = age_col.number_input(t["age"], min_value=1.0, max_value=110.0, value=None, step=1.0, key="age", placeholder="—", help="Years" if lang == "en" else "سنة")
        height = height_col.number_input(t["height"], min_value=80.0, max_value=230.0, value=None, step=1.0, key="height", placeholder="—", help="cm" if lang == "en" else "سم")
        weight_col, bmi_col = st.columns(2)
        weight = weight_col.number_input(t["weight"], min_value=10.0, max_value=300.0, value=None, step=1.0, key="weight", placeholder="—", help="kg" if lang == "en" else "كجم")
        bmi_live = weight / ((height / 100) ** 2) if height and weight else None
        with bmi_col:
            st.markdown("<div class='bmi-live'><div class='muted-note'>" + t["bmi"] + "</div><strong>" + (f"{bmi_live:.1f}" if bmi_live is not None else "—") + "</strong></div>", unsafe_allow_html=True)

    with input_right.container(border=True):
        st.markdown("## " + ("Blood markers" if lang == "en" else "مؤشرات الدم"))
        st.caption(t["bounds_note"])
        lab_a, lab_b = st.columns(2)
        glucose = lab_a.number_input(t["glucose"], min_value=32.0, max_value=230.0, value=None, key="glucose", placeholder="—", help=("mg/dL · dataset bounds 32–230; not a medical range" if lang == "en" else "ملجم/ديسيلتر · حدود البيانات 32–230 وليست نطاقًا طبيًا"))
        insulin = lab_b.number_input(t["insulin"], min_value=0.5, max_value=70.0, value=None, key="insulin", placeholder="—", help=("μU/mL · dataset bounds 0.5–70; not a medical range" if lang == "en" else "ميكرووحدة/مل · حدود البيانات 0.5–70 وليست نطاقًا طبيًا"))
        homa = st.number_input(t["homa"], min_value=0.1, max_value=30.0, value=None, key="homa", placeholder="—", help=("HOMA · dataset bounds 0.1–30; not a medical range" if lang == "en" else "مؤشر HOMA · حدود البيانات 0.1–30 وليست نطاقًا طبيًا"))

    with st.container(border=True):
        st.markdown("## " + ("Hormones" if lang == "en" else "الهرمونات"))
        hormone_a, hormone_b = st.columns(2)
        leptin = hormone_a.number_input(t["leptin"], min_value=0.5, max_value=110.0, value=None, key="leptin", placeholder="—", help=("ng/mL · dataset bounds 0.5–110; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–110 وليست نطاقًا طبيًا"))
        adiponectin = hormone_b.number_input(t["adiponectin"], min_value=0.2, max_value=46.0, value=None, key="adiponectin", placeholder="—", help=("μg/mL · dataset bounds 0.2–46; not a medical range" if lang == "en" else "ميكروغرام/مل · حدود البيانات 0.2–46 وليست نطاقًا طبيًا"))
        hormone_c, hormone_d = st.columns(2)
        resistin = hormone_c.number_input(t["resistin"], min_value=0.5, max_value=100.0, value=None, key="resistin", placeholder="—", help=("ng/mL · dataset bounds 0.5–100; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–100 وليست نطاقًا طبيًا"))
        mcp = hormone_d.number_input(t["mcp"], min_value=10.0, max_value=2050.0, value=None, key="mcp", placeholder="—", help=("pg/mL · dataset bounds 10–2050; not a medical range" if lang == "en" else "بيكوغرام/مل · حدود البيانات 10–2050 وليست نطاقًا طبيًا"))

    submitted = st.button(t["run"], type="primary", use_container_width=True, key="run-analysis")
    reset_col, hint_col = st.columns([1, 3])
    with reset_col:
        st.button(t["clear"], on_click=reset_inputs, use_container_width=True, key="clear-all-inputs")
    with hint_col:
        st.caption(t["sample_note"])

    if submitted:
        values = [age, height, weight, glucose, insulin, homa, leptin, adiponectin, resistin, mcp]
        if any(value is None for value in values):
            st.error(t["need"])
        else:
            invalid_lab = validate_lab_values({
                "glucose": glucose, "insulin": insulin, "homa": homa,
                "leptin": leptin, "adiponectin": adiponectin,
                "resistin": resistin, "mcp": mcp
            })
            if invalid_lab:
                st.error(t["range_error"])
            elif MODEL_BUNDLE is None:
                st.error(t["model_error"])
            else:
                data = MODEL_BUNDLE
                bmi = weight / ((height / 100) ** 2)
                row = pd.DataFrame([[age,bmi,glucose,insulin,homa,leptin,adiponectin,resistin,mcp]],columns=FEATURES)
                model = data["model"]
                pred = int(model.predict(row)[0])
                probs = model.predict_proba(row)[0]
                classes = list(model.classes_)
                confidence = float(probs[classes.index(pred)] * 100)
                class2_probability = float(probs[classes.index(2)] * 100)
                st.session_state.analysis = {
                    "data": data, "prediction": pred, "confidence": confidence,
                    "class2_probability": class2_probability, "bmi": bmi
                }
                st.session_state.screen = "results"
                st.session_state.dashboard_nav_version += 1
                st.rerun()

    st.info(t["notice"], icon="ℹ️")

else:
    if st.button("← " + t["back"], key="back-to-input"):
        st.session_state.screen = "input"
        st.session_state.dashboard_nav_version += 1
        st.rerun()
    result = st.session_state.analysis
    if result is None:
        st.info(t["empty_results"])
    else:
        render_result(result)
        with st.expander(t["comparison"], expanded=False):
            st.dataframe(
                result["data"]["comparison"].rename(columns={
                    "Model": t["table_model"], "CV Accuracy": t["table_accuracy"],
                    "CV F1": t["table_f1"], "CV ROC-AUC": t["table_auc"]
                }).style.format({
                    t["table_accuracy"]: "{:.3f}", t["table_f1"]: "{:.3f}", t["table_auc"]: "{:.3f}"
                }).set_properties(**{"border-bottom":"1px solid #E3EAE6"}),
                use_container_width=True, hide_index=True
            )
        st.warning(t["notice"], icon="ℹ️")
