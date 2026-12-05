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
@property --score{syntax:"<percentage>";inherits:false;initial-value:0%}
@property --counter{syntax:"<integer>";inherits:true;initial-value:0}
@property --decimal{syntax:"<integer>";inherits:true;initial-value:0}
:root{--canvas:#F5F7FF;--surface:#fff;--hairline:#DFE8F5;--ink:#1D1D1F;--secondary:#667085;--blue:#0A84FF;--green:#30D158;--purple:#BF5AF2;--orange:#FF9F0A;--cyan:#64D2FF;--field:#F4F7FC;--card-shadow:0 8px 28px rgba(35,57,105,.08)}
html,body,[class*="css"]{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text",Inter,sans-serif}
.stApp{background:linear-gradient(135deg,#F5F7FF 0%,#EEF9F4 100%) fixed;color:var(--ink)}
.block-container{max-width:980px;padding:2.2rem clamp(1rem,3vw,2rem) 4rem;overflow-x:hidden}
#MainMenu,footer,[data-testid="stStatusWidget"],[data-testid="stToolbar"],.stDeployButton{display:none!important}
[data-testid="stHeader"]{background:transparent}
.page-heading{text-align:center;padding:.35rem 0 1.25rem;animation:fade-rise .4s ease-out both}
.page-heading h1{font-size:clamp(2rem,5vw,2.5rem);font-weight:650;letter-spacing:-.02em;line-height:1.12;color:var(--ink);margin:0 0 .5rem}
.page-heading p{font-size:13px;color:var(--secondary);margin:0;line-height:1.5}
.section-caption,.stCaption{font-size:13px!important;line-height:1.5;color:var(--secondary)!important}
.stMarkdown p,.stText{font-size:16px;line-height:1.47;color:var(--ink)}
[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(255,255,255,.96);border:1px solid #DDE7F8!important;border-radius:22px!important;padding:0!important;box-shadow:var(--card-shadow);animation:fade-rise .5s cubic-bezier(.2,.75,.25,1) both;transition:transform .24s ease,box-shadow .24s ease}
[data-testid="stVerticalBlockBorderWrapper"]:hover{transform:translateY(-3px);box-shadow:0 14px 34px rgba(35,57,105,.13)}
[data-testid="stVerticalBlockBorderWrapper"]:nth-of-type(1){animation-delay:.04s}
[data-testid="stVerticalBlockBorderWrapper"]:nth-of-type(2){animation-delay:.10s}
[data-testid="stVerticalBlockBorderWrapper"]:nth-of-type(3){animation-delay:.16s}
[data-testid="stVerticalBlockBorderWrapper"]:nth-of-type(4){animation-delay:.22s}
[data-testid="stVerticalBlockBorderWrapper"]:nth-of-type(5){animation-delay:.28s}
[data-testid="stVerticalBlockBorderWrapper"]>div{padding:24px}
[data-testid="stVerticalBlockBorderWrapper"]:has(.section-accent.basics){border-inline-start:4px solid #0A84FF!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(.section-accent.blood){border-inline-start:4px solid #30D158!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(.section-accent.hormones){border-inline-start:4px solid #BF5AF2!important}
.section-accent{display:flex;align-items:center;gap:9px;font-size:21px;font-weight:650;margin:0 0 .5rem}
.section-accent span:first-child{display:grid;place-items:center;width:32px;height:32px;border-radius:10px;font-size:18px}
.section-accent.basics{color:#0A84FF}.section-accent.basics span:first-child{background:#E8F3FF}
.section-accent.blood{color:#20A84A}.section-accent.blood span:first-child{background:#E9FBEF}
.section-accent.hormones{color:#A843D9}.section-accent.hormones span:first-child{background:#F6EAFE}
[data-testid="stWidgetLabel"] p{font-size:14px;font-weight:550;color:var(--ink);margin-bottom:.35rem}
[data-testid="stNumberInput"] input,[data-testid="stSelectbox"] input{background:var(--field)!important;border:1px solid #E7ECF5!important;border-radius:12px!important;min-height:46px;color:var(--ink)}
[data-testid="stNumberInput"] input:focus,[data-testid="stSelectbox"] input:focus{outline:3px solid rgba(10,132,255,.16)!important;border-color:var(--blue)!important}
[data-testid="stNumberInput"] button{background:var(--field)!important;border:0!important}
[data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#FAFCFF);border:1px solid #E2EAF7;border-radius:18px;padding:16px;min-height:108px;box-shadow:0 4px 16px rgba(31,55,100,.045);overflow-wrap:anywhere;transition:transform .22s ease,box-shadow .22s ease}
[data-testid="stMetric"]:hover{transform:translateY(-3px);box-shadow:0 10px 24px rgba(31,55,100,.12)}
[data-testid="stMetricLabel"]{font-size:13px;color:var(--secondary);white-space:normal;line-height:1.4}
[data-testid="stMetricValue"]{font-size:24px;font-weight:650;color:var(--ink)}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="column"]:nth-child(1) [data-testid="stMetric"]{border-top:3px solid #0A84FF}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="column"]:nth-child(2) [data-testid="stMetric"]{border-top:3px solid #30D158}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="column"]:nth-child(3) [data-testid="stMetric"]{border-top:3px solid #FF9F0A}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="column"]:nth-child(4) [data-testid="stMetric"]{border-top:3px solid #BF5AF2}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="column"]:nth-child(5) [data-testid="stMetric"]{border-top:3px solid #64D2FF}
.stButton>button{border-radius:980px;min-height:46px;padding:.55rem 1rem;font-size:14px;font-weight:600;background:#fff;color:#344054;border:1px solid #D8E2F1;transition:transform .16s ease,background .16s ease,box-shadow .16s ease}
.stButton>button:hover{border-color:#AFC8EE;background:#F7FAFF;box-shadow:0 5px 14px rgba(10,132,255,.10);transform:translateY(-1px)}
.stButton>button:active{transform:scale(.975) translateY(1px)}
.stButton>button:focus-visible,[data-testid="stNumberInput"] input:focus-visible{outline:3px solid rgba(10,132,255,.24);outline-offset:2px}
.stButton>button[kind="primary"]{background:linear-gradient(105deg,#0A84FF 0%,#5E5CE6 100%)!important;color:#fff!important;border:0!important;min-height:50px;font-size:16px;font-weight:650;box-shadow:0 7px 18px rgba(64,105,235,.22)}
.stButton>button[kind="primary"]:hover{box-shadow:0 10px 23px rgba(64,105,235,.3);filter:saturate(1.08)}
div[data-testid="stAlert"]{border-radius:16px;border:1px solid rgba(10,132,255,.16);background:rgba(255,255,255,.76);color:#344054;padding:1rem 1.1rem}
div[data-testid="stAlert"] p{color:inherit}
div[data-testid="stDataFrame"]{border:1px solid #DDE7F5;border-radius:16px;overflow:hidden}
hr{border-color:#DDE7F5}
.segmented-wrap{display:flex;justify-content:center;margin:0 auto 2.1rem}
[data-testid="stRadio"]{display:flex;justify-content:center}
[data-testid="stRadio"]>div{display:flex;justify-content:center;gap:3px;padding:4px;border:1px solid rgba(210,222,240,.95);border-radius:980px;background:rgba(255,255,255,.72);backdrop-filter:blur(20px);width:max-content;max-width:100%;margin:0 auto}
[data-testid="stRadio"] label{padding:.42rem 1.15rem;border-radius:980px;color:var(--secondary);font-size:14px;font-weight:550;white-space:nowrap}
[data-testid="stRadio"] label:has(input:checked){background:#fff;color:#1D1D1F;box-shadow:0 2px 8px rgba(35,57,105,.12)}
[data-testid="stRadio"] label p{font-size:14px;margin:0}
[data-testid="stRadio"] input{display:none}
.result-hero{display:flex;align-items:center;gap:28px;padding:28px;border:1px solid #DCE7F7;border-radius:24px;background:linear-gradient(120deg,#fff,#F8FBFF 65%,#F8F5FF);box-shadow:var(--card-shadow);margin:.4rem 0 1.1rem;animation:fade-rise .5s ease-out both}
.ring{width:154px;height:154px;flex:0 0 154px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(from -90deg,#0A84FF 0%,#5E5CE6 var(--score),#E8EDF6 var(--score) 100%);position:relative;animation:ring-fill 1.25s cubic-bezier(.2,.75,.25,1) both}
.ring:before{content:"";position:absolute;inset:9px;border-radius:50%;background:#fff}
.ring-center{position:relative;z-index:1;text-align:center}
.ring-value{font-size:35px;font-weight:700;line-height:1.1;color:transparent;background:linear-gradient(100deg,#0A84FF,#5E5CE6);background-clip:text;-webkit-background-clip:text;--counter:0;--decimal:0;animation:count-up 1.2s ease-out .1s both,count-decimal 1.2s ease-out .1s both}
.ring-value:before{content:counter(pct) "." counter(decimal) "%";counter-reset:pct var(--counter) decimal var(--decimal)}
.ring-label{font-size:12px;color:var(--secondary);margin-top:5px}
.result-copy{min-width:0;flex:1}
.result-copy h2{font-size:24px;font-weight:650;margin:0 0 7px;color:var(--ink)}
.result-copy p{font-size:15px;line-height:1.5;color:var(--secondary);margin:0}
.result-note{margin-top:14px;padding:11px 14px;border-radius:12px;background:#F0F5FF;color:#596579;font-size:13px;line-height:1.5}
.bmi-live{padding:.8rem 1rem;border-radius:12px;background:linear-gradient(120deg,#EFF6FF,#F4F0FF);border:1px solid #DCE8FA;margin:.45rem 0 .25rem}
.bmi-live .muted-note{font-size:13px;color:var(--secondary)}
.bmi-live strong{font-size:1.45rem;color:var(--ink)}
.best-badges{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px}
.best-badge{display:inline-flex;align-items:center;gap:6px;padding:7px 11px;border-radius:999px;font-size:12px;font-weight:650;background:#EAF3FF;color:#176BC0;border:1px solid #CFE4FF}
.best-badge:nth-child(2){background:#EAFBF0;color:#16833A;border-color:#C9F1D5}
.best-badge:nth-child(3){background:#F5EAFF;color:#8E3DB8;border-color:#E8D1FA}
.roc-wrap{width:100%;overflow:hidden;border:1px solid #DFE8F5;border-radius:18px;background:#fff;padding:12px}
.roc-wrap svg{display:block;width:100%;height:auto}
@keyframes fade-rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
@keyframes ring-fill{from{--score:0%}to{--score:var(--target-score)}}
@keyframes count-up{from{--counter:0}to{--counter:var(--target-count)}}
@keyframes count-decimal{from{--decimal:0}to{--decimal:var(--target-decimal)}}
@media(max-width:700px){
.block-container{padding:1.2rem .7rem 2.5rem}.page-heading{padding:.35rem 0 1rem}.page-heading h1{font-size:31px}
[data-testid="stVerticalBlockBorderWrapper"]>div{padding:16px}
.stHorizontalBlock{flex-wrap:wrap;gap:11px!important}.stHorizontalBlock>[data-testid="column"]{min-width:0!important}
.stHorizontalBlock:has([data-testid="stMetric"]){display:flex;flex-wrap:wrap}
.stHorizontalBlock:has([data-testid="stMetric"])>[data-testid="column"]{flex:1 1 calc(50% - 7px)!important;min-width:calc(50% - 7px)!important;width:calc(50% - 7px)!important}
[data-testid="stMetric"]{padding:12px;min-height:92px}[data-testid="stMetricValue"]{font-size:20px}
.result-hero{flex-direction:column;align-items:center;text-align:center;padding:20px 14px;gap:17px}.ring{width:136px;height:136px;flex-basis:136px}
.ring-value{font-size:31px}.result-copy h2{font-size:20px}
[data-testid="stRadio"]>div{width:100%;justify-content:center}[data-testid="stRadio"] label{flex:1 1 0;padding:.45rem .35rem;text-align:center}
.stButton>button{width:100%;white-space:normal;min-height:44px;padding:.5rem .65rem}.section-accent{font-size:19px}
}
@media(max-width:390px){.block-container{padding-left:.55rem;padding-right:.55rem}.result-note{font-size:12px}.stMarkdown p{overflow-wrap:anywhere}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.01ms!important}}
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
        "<div class='result-hero'><div class='ring' style='--score:0%;--target-score:" + f'{score:.1f}' + "%'>"
        + "<div class='ring-center'><div class='ring-value' style='--target-count:" + str(int(score)) + ";--target-decimal:" + str(int(round((score % 1) * 10))) + "'></div>"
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
                table_html += "<td style='padding:16px 10px;border-radius:10px;background:linear-gradient(135deg,rgba(10,132,255," + f'{alpha:.2f}' + "),rgba(94,92,230," + f'{(alpha * .72):.2f}' + "));color:#17365D;font-weight:700'>" + str(value) + "</td>"
            table_html += "</tr>"
        table_html += "</tbody></table>"
        st.markdown(table_html, unsafe_allow_html=True)
    with st.expander(t["roc_curve"], expanded=True):
        coords = [(40 + float(x) * 520, 300 - float(y) * 260) for x, y in zip(data["roc_fpr"], data["roc_tpr"])]
        path = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in coords)
        roc_svg = (
            "<div class='roc-wrap'><svg viewBox='0 0 600 340' role='img' aria-label='ROC curve'>"
            "<defs><linearGradient id='rocGradient' x1='0' y1='1' x2='1' y2='0'><stop offset='0%' stop-color='#0A84FF'/><stop offset='100%' stop-color='#BF5AF2'/></linearGradient></defs>"
            "<path d='M40 300 L560 40' stroke='#CBD5E1' stroke-width='2' stroke-dasharray='7 7' fill='none'/>"
            "<path d='" + path + "' stroke='url(#rocGradient)' stroke-width='5' stroke-linecap='round' stroke-linejoin='round' fill='none'/>"
            "<path d='" + path + " L560 300 L40 300 Z' fill='url(#rocGradient)' opacity='.10'/>"
            "<path d='M40 300 H560 M40 300 V40' stroke='#98A6B9' stroke-width='1.5' fill='none'/>"
            "<text x='300' y='332' text-anchor='middle' fill='#667085' font-size='12'>False Positive Rate</text>"
            "<text x='16' y='170' transform='rotate(-90 16 170)' text-anchor='middle' fill='#667085' font-size='12'>True Positive Rate</text></svg></div>"
        )
        st.markdown(roc_svg, unsafe_allow_html=True)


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
        st.markdown("<div class='section-accent basics'><span>⌘</span><span>" + ("Basics" if lang == "en" else "البيانات الأساسية") + "</span></div>", unsafe_allow_html=True)
        st.caption(t["intro"])
        st.markdown("<div class='section-caption'>" + t["sample_note"] + "</div>", unsafe_allow_html=True)
        age_col, height_col = st.columns(2)
        age = age_col.number_input(t["age"], min_value=1.0, max_value=110.0, value=None, step=1.0, key="age", placeholder="—", help="Years" if lang == "en" else "سنة")
        height = height_col.number_input(t["height"], min_value=80.0, max_value=230.0, value=None, step=1.0, key="height", placeholder="—", help="cm" if lang == "en" else "سم")
        weight_col, bmi_col = st.columns(2)
        weight = weight_col.number_input(t["weight"], min_value=10.0, max_value=300.0, value=None, step=1.0, key="weight", placeholder="—", help="kg" if lang == "en" else "كجم")
        bmi_live = weight / ((height / 100) ** 2) if height and weight else None
        with bmi_col:
            st.markdown("<div class='bmi-live'><div class='muted-note'>" + t["bmi"] + "</div><strong>" + (f"{bmi_live:.1f}" if bmi_live is not None else "—") + "</strong></div>", unsafe_allow_html=True)

    with input_right.container(border=True):
        st.markdown("<div class='section-accent blood'><span>✚</span><span>" + ("Blood markers" if lang == "en" else "مؤشرات الدم") + "</span></div>", unsafe_allow_html=True)
        st.caption(t["bounds_note"])
        lab_a, lab_b = st.columns(2)
        glucose = lab_a.number_input(t["glucose"], min_value=32.0, max_value=230.0, value=None, key="glucose", placeholder="—", help=("mg/dL · dataset bounds 32–230; not a medical range" if lang == "en" else "ملجم/ديسيلتر · حدود البيانات 32–230 وليست نطاقًا طبيًا"))
        insulin = lab_b.number_input(t["insulin"], min_value=0.5, max_value=70.0, value=None, key="insulin", placeholder="—", help=("μU/mL · dataset bounds 0.5–70; not a medical range" if lang == "en" else "ميكرووحدة/مل · حدود البيانات 0.5–70 وليست نطاقًا طبيًا"))
        homa = st.number_input(t["homa"], min_value=0.1, max_value=30.0, value=None, key="homa", placeholder="—", help=("HOMA · dataset bounds 0.1–30; not a medical range" if lang == "en" else "مؤشر HOMA · حدود البيانات 0.1–30 وليست نطاقًا طبيًا"))

    with st.container(border=True):
        st.markdown("<div class='section-accent hormones'><span>✧</span><span>" + ("Hormones" if lang == "en" else "الهرمونات") + "</span></div>", unsafe_allow_html=True)
        hormone_a, hormone_b = st.columns(2)
        leptin = hormone_a.number_input(t["leptin"], min_value=0.5, max_value=110.0, value=None, key="leptin", placeholder="—", help=("ng/mL · dataset bounds 0.5–110; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–110 وليست نطاقًا طبيًا"))
        adiponectin = hormone_b.number_input(t["adiponectin"], min_value=0.2, max_value=46.0, value=None, key="adiponectin", placeholder="—", help=("μg/mL · dataset bounds 0.2–46; not a medical range" if lang == "en" else "ميكروغرام/مل · حدود البيانات 0.2–46 وليست نطاقًا طبيًا"))
        hormone_c, hormone_d = st.columns(2)
        resistin = hormone_c.number_input(t["resistin"], min_value=0.5, max_value=100.0, value=None, key="resistin", placeholder="—", help=("ng/mL · dataset bounds 0.5–100; not a medical range" if lang == "en" else "نانوغرام/مل · حدود البيانات 0.5–100 وليست نطاقًا طبيًا"))
        mcp = hormone_d.number_input(t["mcp"], min_value=10.0, max_value=2050.0, value=None, key="mcp", placeholder="—", help=("pg/mL · dataset bounds 10–2050; not a medical range" if lang == "en" else "بيكوغرام/مل · حدود البيانات 10–2050 وليست نطاقًا طبيًا"))

    action_run, action_healthy, action_patient = st.columns([1.35, 1, 1])
    submitted = action_run.button(t["run"], type="primary", use_container_width=True, key="run-analysis")
    action_healthy.button(t["demo_healthy"], on_click=apply_demo_sample, args=("Sample 01",), use_container_width=True, key="demo-healthy-like")
    action_patient.button(t["demo_patient"], on_click=apply_demo_sample, args=("Sample 02",), use_container_width=True, key="demo-patient-like")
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
