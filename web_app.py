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
  "sample_placeholder":"Choose a sample profile…","sample_names":["Healthy-like sample","Patient-like sample"],"demo_healthy":"Demo: healthy-like","demo_patient":"Demo: patient-like",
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
  "sample_placeholder":"اختر مجموعة تجريبية…","sample_names":["عينة مشابهة لمجموعة الضبط","عينة مشابهة لمجموعة الحالات"],"demo_healthy":"تجربة: عينة مشابهة للضبط","demo_patient":"تجربة: عينة مشابهة للحالات",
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
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;600;700&family=IBM+Plex+Sans+Arabic:wght@400;600;700&family=Cairo:wght@600;700&display=swap');
:root{--cream:#F4F1EA;--ink:#151519;--muted:#6B6B72;--blue:#2F6BFF;--orange:#FF6B3D;--purple:#7C4DFF;--yellow:#FFD23F;--green:#34C98A;--red:#E5484D}
.stApp{background:var(--cream)!important;color:var(--ink)}html,body,[class*=css]{font-family:Inter,"IBM Plex Sans Arabic",sans-serif}.block-container{max-width:1180px;padding:26px 3vw 52px;overflow-x:hidden}
#MainMenu,footer,[data-testid=stStatusWidget],[data-testid=stToolbar],.stDeployButton{display:none!important}
h1,h2,h3,.metric-value{font-family:"Instrument Serif",Georgia,serif!important}.editorial-title{font:clamp(44px,7vw,82px)/.92 "Instrument Serif",Georgia,serif;margin:12px 0}.editorial-title em,.result-title em{color:var(--red)}.editorial-sub,.result-sub{color:var(--muted);line-height:1.7;margin-bottom:22px}
[data-testid=stVerticalBlockBorderWrapper]{border:0!important;border-radius:28px!important;overflow:hidden;box-shadow:0 10px 30px #1515190d;animation:rise .4s ease-out both;transition:transform .24s,box-shadow .24s}[data-testid=stVerticalBlockBorderWrapper]:hover{transform:translateY(-3px);box-shadow:0 17px 36px #1515191a}
.stNumberInput label{font-size:12px!important;font-weight:700!important}.stNumberInput input{background:#ffffffb8!important;border:1px solid #15151912!important;border-radius:16px!important;font-weight:700!important}
.stButton button{border-radius:999px!important;min-height:46px;font-weight:700!important;transition:transform .18s!important}.stButton button:hover{transform:translateY(-1px)}
.sample-primary .stButton button{background:var(--ink)!important;color:white!important;border:1px solid var(--ink)!important}.sample-secondary .stButton button{background:transparent!important;color:var(--ink)!important;border:1px solid var(--ink)!important}.sample-clear .stButton button{background:transparent!important;border:1px solid #ccc7be!important}
.run-cta .stButton button{background:var(--ink)!important;color:white!important;border:0!important;border-radius:28px!important;min-height:66px!important;text-align:left!important;padding:0 25px!important;font-size:18px!important}
.result-title{font:clamp(44px,6vw,68px)/.95 "Instrument Serif",Georgia,serif}.result-top,.result-bottom{display:grid;grid-template-columns:.85fr 1.4fr;gap:16px;margin:16px 0}
.donut-card,.black-card,.metric-tile,.data-card{border-radius:28px;padding:24px;box-shadow:0 10px 28px #1515190f}.donut-card{background:white;display:flex;align-items:center;justify-content:center;flex-direction:column;min-height:250px}.donut{width:174px;height:174px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(#FF6B3D var(--target),#FFD23F var(--target),#eee9e0 0);position:relative;animation:rise .8s ease-out}.donut:before{content:"";position:absolute;inset:13px;border-radius:50%;background:white}.donut-inner{position:relative;text-align:center}.donut-number{font:58px "Instrument Serif",Georgia,serif}.class-pill{margin-top:16px;border-radius:999px;background:#ffe2d8;padding:8px 14px;font-size:12px;font-weight:700}
.black-card{background:var(--ink);color:white;display:flex;flex-direction:column;justify-content:center;min-height:250px}.black-card .statement{font:clamp(28px,3vw,42px)/1.12 "Instrument Serif",Georgia,serif}.highlight{color:var(--yellow)}
.metric-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:16px 0}.metric-tile{min-height:130px;display:flex;flex-direction:column;justify-content:space-between}.metric-value{font-size:42px}.metric-yellow{background:var(--yellow)}.metric-blue{background:var(--blue);color:white}.metric-orange{background:var(--orange);color:white}.metric-black{background:var(--ink);color:white}.metric-green{background:var(--green)}
.result-bottom{grid-template-columns:1fr 1.15fr}.data-card{background:white;min-width:0}.cm-grid{display:grid;grid-template-columns:1fr 1fr;gap:9px}.cm-cell{padding:14px;border-radius:18px;min-height:100px;display:flex;flex-direction:column;justify-content:space-between}.cm-cell strong{font:34px "Instrument Serif",Georgia,serif}.cm-blue{background:#d3e3ff}.cm-orange{background:#ffd5c8}.cm-black{background:#151519;color:white}.roc-wrap svg{width:100%;height:auto}.auc-pill{display:inline-block;background:var(--yellow);border-radius:999px;padding:8px 13px;font-weight:800;margin-top:8px}.notice-bento{background:#fff1c2;border:1px solid var(--ink);border-radius:24px;padding:18px 20px;display:flex;gap:12px;margin:18px 0;font-size:13px;line-height:1.65}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}@media(max-width:900px){.result-top,.result-bottom{grid-template-columns:1fr}.metric-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.block-container{padding:18px 14px 36px}.editorial-title{font-size:44px}.metric-grid{grid-template-columns:1fr}.donut-card,.black-card{min-height:220px;padding:20px}}
[dir=rtl] .stApp{font-family:"IBM Plex Sans Arabic",Cairo,sans-serif}[dir=rtl] .editorial-title,[dir=rtl] .result-title{font-family:Cairo,sans-serif!important;text-align:right}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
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
    data=result["data"]; pred=result["prediction"]
    score=max(0.0,min(100.0,result["class2_probability"]))
    st.markdown("<div class='result-title'>Your <em>result</em></div><div class='result-sub'>"+str(data["name"])+" model · BMI "+f'{result["bmi"]:.1f}'+"</div>",unsafe_allow_html=True)
    pill="Predicted class 2 · patient-like" if pred==2 else "Predicted class 1 · control-like"
    stat="The model assigns <span class='highlight'>"+f'{score:.1f}%'+"</span> to dataset class 2."
    st.markdown("<div class='result-top'><div class='donut-card'><div class='donut' style='--target:"+f'{score:.1f}'+"%'><div class='donut-inner'><div class='donut-number'>"+f'{score:.1f}%'+"</div><small>Model output</small></div></div><div class='class-pill'>"+pill+"</div></div><div class='black-card'><div class='statement'>"+stat+"</div><p>Statistical model output from 9 routine markers. It is not a diagnosis.</p></div></div>",unsafe_allow_html=True)
    labels=[("Accuracy","accuracy","metric-yellow"),("Precision","precision","metric-blue"),("Recall","recall","metric-orange"),("F1","f1","metric-black"),("ROC-AUC","auc","metric-green")]
    tiles="<div class='metric-grid'>"
    for key,label,cls in labels: tiles+="<div class='metric-tile "+cls+"'><small>"+t[label]+"</small><div class='metric-value'>"+f'{data["metrics"][key]:.3f}'+"</div></div>"
    st.markdown(tiles+"</div>",unsafe_allow_html=True)
    cm=data["confusion_matrix"]; n=data["test_size"]
    names=["True negative","False positive","False negative","True positive"]; colors=["cm-blue","cm-orange","cm-orange","cm-black"]; vals=[cm[0][0],cm[0][1],cm[1][0],cm[1][1]]
    cells="".join("<div class='cm-cell "+c+"'><strong>"+str(v)+"</strong><b>"+nm+"</b><small>"+str(n)+" test rows</small></div>" for c,v,nm in zip(colors,vals,names))
    coords=[(40+float(x)*520,300-float(y)*260) for x,y in zip(data["roc_fpr"],data["roc_tpr"])]
    path="M "+" L ".join(f"{x:.2f} {y:.2f}" for x,y in coords); auc=float(data["metrics"]["ROC-AUC"])
    roc="<div class='roc-wrap'><svg viewBox='0 0 600 340'><defs><linearGradient id='rocFill'><stop stop-color='#2F6BFF' stop-opacity='.02'/><stop offset='1' stop-color='#7C4DFF' stop-opacity='.25'/></linearGradient></defs><path d='M40 300 L560 40' stroke='#aaa' stroke-dasharray='7 7' fill='none'/><path d='"+path+" L560 300 L40 300 Z' fill='url(#rocFill)'/><path d='"+path+"' stroke='#2F6BFF' stroke-width='5' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg></div>"
    st.markdown("<div class='result-bottom'><div class='data-card'><h3>Confusion matrix</h3><div class='cm-grid'>"+cells+"</div></div><div class='data-card'><h3>ROC curve</h3>"+roc+"<span class='auc-pill'>AUC "+f'{auc:.3f}'+"</span></div></div>",unsafe_allow_html=True)
    st.markdown("<div class='notice-bento'>🛡️ Uncalibrated probabilities. The model was trained on only 116 records and its probabilities are not calibrated. For education only, not for diagnosis or treatment decisions.</div>",unsafe_allow_html=True)


# Two-screen flow: the app opens on a clean input screen and moves to results after Run.
if "screen" not in st.session_state:
    st.session_state.screen = "input"

SAMPLES = {
    # Exact feature rows from data/coimbra.csv; height and weight reproduce the recorded BMI.
    "Sample 01": {"age": 48.0, "height": 170.0, "weight": 67.915, "glucose": 70.0, "insulin": 2.707, "homa": 0.467408667, "leptin": 8.8071, "adiponectin": 9.7024, "resistin": 7.99585, "mcp": 417.114},
    "Sample 02": {"age": 45.0, "height": 170.0, "weight": 59.7955292206, "glucose": 74.0, "insulin": 4.56, "homa": 0.832352, "leptin": 7.7529, "adiponectin": 8.237405, "resistin": 28.0323, "mcp": 382.955},
}
FIELD_KEYS = list(next(iter(SAMPLES.values())).keys())

def apply_sample():
    selected = st.session_state.get("sample_choice")
    if selected in SAMPLES:
        for key, value in SAMPLES[selected].items():
            st.session_state[key] = value

def apply_demo_sample(profile):
    if profile in SAMPLES:
        for key, value in SAMPLES[profile].items():
            st.session_state[key] = value
        st.session_state.sample_choice = profile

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

# Minimal language pill; navigation is controlled only by Run analysis / Back.
if st.button("EN  |  عربي" if lang=="en" else "عربي  |  EN",key="breasthealth-language-switch-v2"):
    st.session_state.lang="ar" if lang=="en" else "en"
    st.rerun()

if st.session_state.screen == "input":
    st.markdown("<div class='editorial-title'>Breast <em>Health</em><br>AI</div><div class='editorial-sub'>A friendly, educational look at routine blood markers. Fill the form or try a sample.</div>",unsafe_allow_html=True)
    sa,sb,sc=st.columns([1,1,.55])
    with sa:
        st.markdown("<div class='sample-primary'>",unsafe_allow_html=True)
        st.button("Sample: healthy-like",on_click=apply_demo_sample,args=("Sample 01",),key="sample-healthy-bento",use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    with sb:
        st.markdown("<div class='sample-secondary'>",unsafe_allow_html=True)
        st.button("Sample: patient-like",on_click=apply_demo_sample,args=("Sample 02",),key="sample-patient-bento",use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    with sc:
        st.markdown("<div class='sample-clear'>",unsafe_allow_html=True)
        st.button("Clear",on_click=reset_inputs,key="clear-bento",use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    input_left,input_right,input_hormones=st.columns(3)
    with input_left.container(border=True):
        st.markdown("<div class='section-head'>🔵 Basics</div>",unsafe_allow_html=True)
        age_col, height_col = st.columns(2)
        age = age_col.number_input(t["age"], min_value=1.0, max_value=110.0, value=None, step=1.0, key="age", placeholder="—", help="Years" if lang == "en" else "سنة")
        height = height_col.number_input(t["height"], min_value=80.0, max_value=230.0, value=None, step=1.0, key="height", placeholder="—", help="cm" if lang == "en" else "سم")
        weight_col, bmi_col = st.columns(2)
        weight = weight_col.number_input(t["weight"], min_value=10.0, max_value=300.0, value=None, step=1.0, key="weight", placeholder="—", help="kg" if lang == "en" else "كجم")
        bmi_live = weight / ((height / 100) ** 2) if height and weight else None
        with bmi_col:
            st.markdown("<div class='bmi-live'><div class='muted-note'>" + t["bmi"] + "</div><strong>" + (f"{bmi_live:.1f}" if bmi_live is not None else "—") + "</strong></div>", unsafe_allow_html=True)

    with input_right.container(border=True):
        st.markdown("<div class='section-head'>🟠 Blood markers</div>",unsafe_allow_html=True)
        st.caption(t["bounds_note"])
        lab_a, lab_b = st.columns(2)
        glucose = lab_a.number_input(t["glucose"], min_value=32.0, max_value=230.0, value=None, key="glucose", placeholder="—", help=("mg/dL · dataset bounds 32–230; not a medical range" if lang == "en" else "ملجم/ديسيلتر · حدود البيانات 32–230 وليست نطاقًا طبيًا"))
        insulin = lab_b.number_input(t["insulin"], min_value=0.5, max_value=70.0, value=None, key="insulin", placeholder="—", help=("μU/mL · dataset bounds 0.5–70; not a medical range" if lang == "en" else "ميكرووحدة/مل · حدود البيانات 0.5–70 وليست نطاقًا طبيًا"))
        homa = st.number_input(t["homa"], min_value=0.1, max_value=30.0, value=None, key="homa", placeholder="—", help=("HOMA · dataset bounds 0.1–30; not a medical range" if lang == "en" else "مؤشر HOMA · حدود البيانات 0.1–30 وليست نطاقًا طبيًا"))

    with input_hormones.container(border=True):
        st.markdown("<div class='section-head'>🟣 Hormones</div>",unsafe_allow_html=True)
        hormone_a, hormone_b = st.columns(2)
        leptin = hormone_a.number_input(t["leptin"], min_value=0.5, max_value=110.0, value=None, key="leptin", placeholder="—", help=("ng/mL · dataset bounds 0.5–110; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–110 وليست نطاقًا طبيًا"))
        adiponectin = hormone_b.number_input(t["adiponectin"], min_value=0.2, max_value=46.0, value=None, key="adiponectin", placeholder="—", help=("μg/mL · dataset bounds 0.2–46; not a medical range" if lang == "en" else "ميكروغرام/مل · حدود البيانات 0.2–46 وليست نطاقًا طبيًا"))
        hormone_c, hormone_d = st.columns(2)
        resistin = hormone_c.number_input(t["resistin"], min_value=0.5, max_value=100.0, value=None, key="resistin", placeholder="—", help=("ng/mL · dataset bounds 0.5–100; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–100 وليست نطاقًا طبيًا"))
        mcp = hormone_d.number_input(t["mcp"], min_value=10.0, max_value=2050.0, value=None, key="mcp", placeholder="—", help=("pg/mL · dataset bounds 10–2050; not a medical range" if lang == "en" else "بيكوغرام/مل · حدود البيانات 10–2050 وليست نطاقًا طبيًا"))

    st.markdown("<div class='run-cta'>",unsafe_allow_html=True)
    submitted=st.button("Run analysis  →" if lang=="en" else "ابدأ التحليل ←",type="primary",use_container_width=True,key="run-analysis-bento")
    st.markdown("</div>",unsafe_allow_html=True)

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

    st.info(t["notice"], icon="ℹ️")

else:
    if st.button("← Back to input" if lang=="en" else "العودة إلى الإدخال ←",key="back-to-input-bento"):
        st.session_state.screen="input"
        st.rerun()
    result = st.session_state.analysis
    if result is None:
        st.info(t["empty_results"])
    else:
        render_result(result)
        with st.expander(t["comparison"], expanded=False):
            comparison_df = result["data"]["comparison"].copy()
            best_specs = [("CV Accuracy", t["table_accuracy"]), ("CV F1", t["table_f1"]), ("CV ROC-AUC", t["table_auc"])]
            badge_html = "<div class='best-badges'>"
            for metric_key, metric_label in best_specs:
                if metric_key in comparison_df.columns and len(comparison_df):
                    best_row = comparison_df.loc[comparison_df[metric_key].idxmax()]
                    badge_html += "<span class='best-badge'>✦ " + metric_label + ": " + str(best_row["Model"]) + "</span>"
            badge_html += "</div>"
            st.markdown(badge_html, unsafe_allow_html=True)
            st.dataframe(
                comparison_df.rename(columns={
                    "Model": t["table_model"], "CV Accuracy": t["table_accuracy"],
                    "CV F1": t["table_f1"], "CV ROC-AUC": t["table_auc"]
                }).style.format({
                    t["table_accuracy"]: "{:.3f}", t["table_f1"]: "{:.3f}", t["table_auc"]: "{:.3f}"
                }).highlight_max(
                    subset=[t["table_accuracy"], t["table_f1"], t["table_auc"]], color="#DDF7E8"
                ).set_properties(**{"border-bottom":"1px solid #E3EAE6"}),
                use_container_width=True, hide_index=True
            )
        st.warning(t["notice"], icon="ℹ️")
