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
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#F6F8F7;--surface:#fff;--line:#E3EAE6;--forest:#1F4D3F;--wine:#8E2A4A;--blue:#2B6CB0;--ink:#1D2A25;--muted:#5F6E67;}
html,body,[class*="css"]{font-family:'Inter','IBM Plex Sans Arabic',sans-serif;}
.stApp{background:var(--bg);color:var(--ink);}
.block-container{max-width:1240px;padding:1.25rem clamp(.85rem,3vw,2.2rem) 3rem;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stHeader"]{background:transparent;}
.compact-header{display:flex;align-items:center;gap:.65rem;padding:.2rem 0 .4rem;min-width:0;}
.compact-icon{display:inline-flex;align-items:center;justify-content:center;width:2.45rem;height:2.45rem;border-radius:13px;background:#E8F0EC;font-size:1.25rem;}
.compact-brand{font-size:1.35rem;font-weight:800;color:var(--forest);letter-spacing:-.03em;}
div.st-key-breasthealth-language-switch button{border:1px solid var(--line);border-radius:12px;background:#fff;color:var(--forest);min-height:42px;}
.hero{padding:1.6rem 1.8rem;border-radius:16px;background:linear-gradient(115deg,#1F4D3F,#326B58);color:#fff;margin:.7rem 0 1.35rem;box-shadow:0 8px 24px rgba(31,77,63,.12);}
.hero h1{font-size:clamp(1.65rem,3vw,2rem);font-weight:700;line-height:1.25;margin:0 0 .45rem;color:#fff;}
.hero p{font-size:14px;line-height:1.6;margin:0;color:#E7F0EB;}
.eyebrow{font-size:.75rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--forest);margin:.4rem 0 .55rem;}
.section-title{font-size:1.1rem;font-weight:700;color:var(--forest);margin:.1rem 0 .2rem;}
.section-help,.muted-note{font-size:14px;color:var(--muted);line-height:1.6;}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:16px!important;background:#fff;box-shadow:0 5px 18px rgba(29,42,37,.035);}
[data-testid="stWidgetLabel"] p{font-weight:600;color:var(--ink);font-size:14px;}
[data-testid="stNumberInput"] input{border-radius:10px;min-height:44px;}
[data-testid="stNumberInput"]>div{border-radius:10px;}
[data-testid="stMetric"]{height:100%;min-height:106px;padding:15px;border:1px solid var(--line);border-radius:14px;background:#fff;box-shadow:0 4px 14px rgba(29,42,37,.035);overflow-wrap:anywhere;}
[data-testid="stMetricLabel"]{color:var(--muted);white-space:normal;line-height:1.4;}
[data-testid="stMetricValue"]{color:var(--forest);font-weight:700;}
.stButton>button{border-radius:11px;min-height:44px;font-weight:650;border:1px solid var(--line);transition:transform .16s ease,box-shadow .16s ease;}
.stButton>button:hover{transform:translateY(-1px);box-shadow:0 5px 14px rgba(31,77,63,.12);}
.stButton>button:focus-visible,[data-testid="stNumberInput"] input:focus-visible{outline:3px solid rgba(142,42,74,.28);outline-offset:2px;}[data-testid="stNumberInput"] input[aria-invalid="true"]{border-color:#C65B63;background:#FFF7F7;}
.stButton>button[kind="primary"]{background:var(--wine);color:#fff;border:1px solid var(--wine);min-height:48px;}
div[data-testid="stAlert"]{border-radius:12px;}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:13px;overflow:hidden;}
hr{border-color:var(--line);}
[data-testid="stRadio"]>div{gap:.45rem;border-bottom:1px solid var(--line);padding-bottom:.65rem;}
[data-testid="stRadio"] label{background:#fff;border:1px solid var(--line);border-radius:10px;padding:.55rem 1rem;font-weight:650;color:var(--muted);}
[data-testid="stRadio"] label:has(input:checked){background:#EAF1ED;border-color:var(--forest);color:var(--forest);}
[data-testid="stRadio"] label p{font-size:15px;}
[data-testid="stRadio"] [role="radiogroup"]{display:flex;gap:.5rem;}
[data-testid="stRadio"] label{flex:0 1 auto;}
[data-testid="stRadio"] label:has(input:checked){box-shadow:inset 0 -3px 0 var(--wine);}
.result-card{padding:1.35rem;border:1px solid var(--line);border-radius:16px;background:#fff;box-shadow:0 5px 18px rgba(29,42,37,.04);margin:.5rem 0 1rem;}
.probability-value{font-size:clamp(2.5rem,6vw,3rem);line-height:1.1;font-weight:800;color:var(--forest);margin:.35rem 0 .6rem;}
.score-track{height:9px;background:#E7ECE9;border-radius:20px;overflow:hidden;margin:.4rem 0 .85rem;}
.score-fill{height:100%;background:var(--blue);border-radius:20px;}
.note-panel{background:#F0F3F1;border-radius:11px;padding:.75rem .9rem;color:var(--muted);font-size:13px;line-height:1.55;margin-top:.7rem;}
.bmi-live{padding:.7rem .9rem;border-radius:12px;background:#F0F5F2;border:1px solid var(--line);margin:.4rem 0 .3rem;}
@media (max-width:760px){
 .block-container{padding:.7rem .7rem 2rem;}
 .hero{padding:1.15rem;border-radius:14px;margin:.45rem 0 1rem;}
 .compact-brand{font-size:1.12rem;}
 .stHorizontalBlock{flex-wrap:wrap;gap:.55rem!important;}
 .stHorizontalBlock>[data-testid="column"]{flex:1 1 100%!important;min-width:100%!important;}
 .stHorizontalBlock:has(.compact-header){flex-wrap:nowrap!important;align-items:center!important;}
 .stHorizontalBlock:has(.compact-header)>[data-testid="column"]:first-child{flex:1 1 auto!important;min-width:0!important;}
 .stHorizontalBlock:has(.compact-header)>[data-testid="column"]:last-child{flex:0 0 auto!important;min-width:0!important;width:auto!important;}
 [data-testid="stMetric"]{min-height:unset;padding:11px;}
 [data-testid="stRadio"] [role="radiogroup"]{width:100%;display:flex;}
 [data-testid="stRadio"] label{flex:1 1 50%;padding:.5rem .35rem;text-align:center;}
 .stButton>button{width:100%;}
 .result-card{padding:1rem;}
}
</style>
<div class="rtl-marker"></div>
""", unsafe_allow_html=True)

if lang == "ar":
    st.markdown("""
    <style>
    body:has(.rtl-marker) [data-testid="stAppViewContainer"] {direction:rtl;}
    body:has(.rtl-marker) [data-testid="stAppViewContainer"] .stMarkdown,
    body:has(.rtl-marker) [data-testid="stAppViewContainer"] label,
    body:has(.rtl-marker) [data-testid="stAppViewContainer"] [data-testid="stMetric"] {text-align:right;}
    body:has(.rtl-marker) [data-testid="stAppViewContainer"] input {direction:rtl; text-align:right;}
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
        "<div class='result-card'><h3 style='margin:0 0 .45rem;color:#1F4D3F'>" + result_title + "</h3>"
        + "<div class='muted-note'>" + t["prediction"] + "</div>"
        + "<div class='probability-value'>" + f'{score:.1f}%' + "</div>"
        + "<div class='score-track'><div class='score-fill' style='width:" + f'{score:.1f}' + "%'></div></div>"
        + "<div class='muted-note'>" + t["disease_probability"] + "</div>"
        + "<div class='note-panel'>" + t["probability_note"] + "</div></div>",
        unsafe_allow_html=True
    )
    a, b, c = st.columns(3)
    a.metric(t["confidence"], f'{result["confidence"]:.1f}%')
    b.metric(t["bmi"], f'{result["bmi"]:.1f}')
    c.metric(t["model"], data["name"])
    st.markdown("### " + t["metrics"])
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
        table_html += "".join("<th style='padding:10px;color:#5F6E67'>" + str(label) + "</th>" for label in headers)
        table_html += "</tr></thead><tbody>"
        for row_index, row in enumerate(cm_values):
            actual_label = t["actual_1"] if row_index == 0 else t["actual_2"]
            table_html += "<tr><th style='padding:10px;text-align:start;color:#5F6E67'>" + actual_label + "</th>"
            for value in row:
                shade = int(244 - (float(value) / max_value) * 92)
                table_html += "<td style='padding:16px 10px;border-radius:9px;background:rgb(" + str(max(0,shade-13)) + "," + str(shade) + "," + str(max(0,shade-8)) + ");color:#1F4D3F;font-weight:700'>" + str(value) + "</td>"
            table_html += "</tr>"
        table_html += "</tbody></table>"
        st.markdown(table_html, unsafe_allow_html=True)
    with st.expander(t["roc_curve"], expanded=True):
        st.markdown("### " + t["roc_curve"])
        roc_data = pd.DataFrame({"False Positive Rate":data["roc_fpr"],"True Positive Rate":data["roc_tpr"]})
        st.line_chart(roc_data, x="False Positive Rate", y="True Positive Rate", height=280, use_container_width=True)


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

# Minimal compact header: brand identity and language switch only.
brand_col, lang_col = st.columns([5, 1], vertical_alignment="center")
with brand_col:
    st.markdown(
        "<div class='compact-header'>"
        "<span class='compact-icon'>🧬</span>"
        "<span class='compact-brand'>BreastHealth AI</span>"
        "</div>",
        unsafe_allow_html=True
    )
with lang_col:
    if st.button("🌐  " + t["language"], key="breasthealth-language-switch", use_container_width=True):
        st.session_state.lang = "ar" if lang == "en" else "en"
        st.rerun()

tab_options = ["input", "results"]
dashboard_tab = st.radio(
    "Dashboard tabs",
    options=tab_options,
    index=0 if st.session_state.screen == "input" else 1,
    format_func=lambda value: t["input"] if value == "input" else t["results"],
    horizontal=True,
    label_visibility="collapsed"
)
st.session_state.screen = dashboard_tab

if st.session_state.screen == "input":
    st.markdown("<div class='eyebrow'>" + t["input_step"] + "</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero'><h1>" + t["heading"] + "</h1><p>" + t["intro"] + " · " + ("Educational research, not a diagnosis" if lang == "en" else "بحث تعليمي وليس تشخيصًا") + "</p></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**" + t["sample_title"] + "**")
        st.caption(t["sample_caption"])
        st.selectbox(
            "Sample data" if lang == "en" else "البيانات التجريبية",
            options=list(SAMPLES.keys()),
            format_func=lambda value: t["sample_names"][list(SAMPLES.keys()).index(value)],
            index=None, placeholder=t["sample_placeholder"],
            key="sample_choice", on_change=apply_sample
        )

    with st.container(border=True):
        st.markdown("### 🧍 " + ("Basic" if lang == "en" else "البيانات الأساسية"))
        age_col, height_col = st.columns(2)
        age = age_col.number_input(t["age"], min_value=1.0, max_value=110.0, value=None, step=1.0, key="age", placeholder="—", help="Years" if lang == "en" else "سنة")
        height = height_col.number_input(t["height"], min_value=80.0, max_value=230.0, value=None, step=1.0, key="height", placeholder="—", help="cm" if lang == "en" else "سم")
        weight_col, bmi_col = st.columns(2)
        weight = weight_col.number_input(t["weight"], min_value=10.0, max_value=300.0, value=None, step=1.0, key="weight", placeholder="—", help="kg" if lang == "en" else "كجم")
        bmi_live = weight / ((height / 100) ** 2) if height and weight else None
        with bmi_col:
            st.markdown("<div class='bmi-live'><div class='muted-note'>" + t["bmi"] + "</div><strong style='font-size:1.45rem;color:#1F4D3F'>" + (f"{bmi_live:.1f}" if bmi_live is not None else "—") + "</strong></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("### 🩸 " + ("Blood markers" if lang == "en" else "مؤشرات الدم"))
        st.caption(t["bounds_note"])
        lab_a, lab_b = st.columns(2)
        glucose = lab_a.number_input(t["glucose"], min_value=32.0, max_value=230.0, value=None, key="glucose", placeholder="—", help=("mg/dL · dataset bounds 32–230; not a medical range" if lang == "en" else "ملجم/ديسيلتر · حدود البيانات 32–230 وليست نطاقًا طبيًا"))
        insulin = lab_b.number_input(t["insulin"], min_value=0.5, max_value=70.0, value=None, key="insulin", placeholder="—", help=("μU/mL · dataset bounds 0.5–70; not a medical range" if lang == "en" else "ميكرووحدة/مل · حدود البيانات 0.5–70 وليست نطاقًا طبيًا"))
        homa = st.number_input(t["homa"], min_value=0.1, max_value=30.0, value=None, key="homa", placeholder="—", help=("HOMA · dataset bounds 0.1–30; not a medical range" if lang == "en" else "مؤشر HOMA · حدود البيانات 0.1–30 وليست نطاقًا طبيًا"))

    with st.container(border=True):
        st.markdown("### 🧪 " + ("Hormones" if lang == "en" else "الهرمونات"))
        hormone_a, hormone_b = st.columns(2)
        leptin = hormone_a.number_input(t["leptin"], min_value=0.5, max_value=110.0, value=None, key="leptin", placeholder="—", help=("ng/mL · dataset bounds 0.5–110; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–110 وليست نطاقًا طبيًا"))
        adiponectin = hormone_b.number_input(t["adiponectin"], min_value=0.2, max_value=46.0, value=None, key="adiponectin", placeholder="—", help=("μg/mL · dataset bounds 0.2–46; not a medical range" if lang == "en" else "ميكروغرام/مل · حدود البيانات 0.2–46 وليست نطاقًا طبيًا"))
        hormone_c, hormone_d = st.columns(2)
        resistin = hormone_c.number_input(t["resistin"], min_value=0.5, max_value=100.0, value=None, key="resistin", placeholder="—", help=("ng/mL · dataset bounds 0.5–100; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–100 وليست نطاقًا طبيًا"))
        mcp = hormone_d.number_input(t["mcp"], min_value=10.0, max_value=2050.0, value=None, key="mcp", placeholder="—", help=("pg/mL · dataset bounds 10–2050; not a medical range" if lang == "en" else "بيكوغرام/مل · حدود البيانات 10–2050 وليست نطاقًا طبيًا"))

    submitted = st.button(t["run"], type="primary", use_container_width=True, key="run-analysis")
    reset_col, hint_col = st.columns([1, 3])
    with reset_col:
        st.button(t["clear"], on_click=reset_inputs, use_container_width=True)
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
                st.rerun()

    st.info(t["notice"])

else:
    if st.button("← " + t["back"], key="back-to-input"):
        st.session_state.screen = "input"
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
        st.warning(t["notice"])
