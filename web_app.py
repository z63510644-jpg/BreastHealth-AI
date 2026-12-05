import streamlit as st
import pandas as pd
import numpy as np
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
from ucimlrepo import fetch_ucirepo

st.set_page_config(page_title="BreastHealth AI", page_icon="🧬", layout="wide")

FEATURES = ["Age", "BMI", "Glucose", "Insulin", "HOMA", "Leptin", "Adiponectin", "Resistin", "MCP.1"]
SEED = 42

TEXT = {
 "en": {
  "subtitle":"Educational machine-learning research • UCI Coimbra dataset",
  "input":"Patient measurements","results":"Analysis results","about":"About the project",
  "heading":"Start Analysis","intro":"Provide measurements to compare models.",
  "age":"Age (years)","height":"Height (cm)","weight":"Weight (kg)","glucose":"Glucose","insulin":"Insulin","homa":"HOMA","leptin":"Leptin","adiponectin":"Adiponectin","resistin":"Resistin","mcp":"MCP.1",
  "run":"Run analysis","clear":"Clear all fields","need":"Please complete every field using a valid positive number.",
  "loading":"Preparing the dataset and evaluating the models… the first run may take a little longer.",
  "prediction":"Model classification","confidence":"Confidence in predicted class","disease_probability":"Model output for dataset class 2",
  "control":"Control group (dataset label 1)","patient":"Case group (dataset label 2)","metrics":"Held-out test performance","comparison":"Cross-validation model comparison",
  "model":"Selected model","bmi":"Calculated BMI","accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1 score","auc":"ROC-AUC",
  "probability_note":"This percentage is an uncalibrated model output from a small dataset (116 records), not a real medical probability or an individual diagnosis.",
  "notice":"Educational project only — not a medical device. The small Coimbra dataset does not validate screening, diagnosis, or an individual's disease risk. Never use this result to make healthcare decisions.",
  "about_text":"This project compares six classical machine-learning pipelines on the UCI Breast Cancer Coimbra dataset (116 records). Model selection uses stratified cross-validation on the training split; the held-out test split is reserved for final evaluation.",
  "dataset":"Dataset","features":"Input features","sample_note":"Sample values are illustrative interface examples, not real patient records or recommended clinical ranges.",
  "complete":"Analysis complete.","result_heading":"Analysis overview","sample_title":"Sample Data",
  "sample_caption":"Choose a sample profile to fill the fields.",
  "sample_placeholder":"Choose a sample profile…","sample_names":["Sample profile 01","Sample profile 02","Sample profile 03"],
  "core":"Personal measurements","lab":"Laboratory measurements","input_step":"01 / INPUT WORKSPACE","results_step":"02 / ANALYSIS DASHBOARD",
  "back":"Back to input","performance":"MODEL PERFORMANCE","empty_results":"Run an analysis from the input screen to see the results here.",
  "load_error":"The dataset or models could not be loaded. Please try again.","language":"العربية","brand_kicker":"BREAST HEALTH • AI RESEARCH",
  "table_model":"Model","table_accuracy":"CV Accuracy","table_f1":"CV F1","table_auc":"CV ROC-AUC"
 },
 "ar": {
  "subtitle":"مشروع تعليمي للتعلم الآلي • مجموعة بيانات UCI Coimbra",
  "input":"إدخال البيانات","results":"نتائج التحليل","about":"عن المشروع",
  "heading":"ابدأ التحليل","intro":"أدخل البيانات المطلوبة لمقارنة النماذج.",
  "age":"العمر (بالسنوات)","height":"الطول (سم)","weight":"الوزن (كجم)","glucose":"الجلوكوز","insulin":"الإنسولين","homa":"مؤشر HOMA","leptin":"اللبتين","adiponectin":"أديبونيكتين","resistin":"ريزيستين","mcp":"MCP.1",
  "run":"ابدأ التحليل","clear":"مسح جميع الحقول","need":"من فضلك أدخل قيمة رقمية موجبة في كل الحقول.",
  "loading":"جارٍ تجهيز البيانات وتقييم النماذج… قد يستغرق التشغيل الأول وقتًا أطول.",
  "prediction":"تصنيف النموذج","confidence":"ثقة النموذج في التصنيف","disease_probability":"ناتج النموذج للفئة الثانية في مجموعة البيانات",
  "control":"مجموعة الضبط (التصنيف رقم 1)","patient":"مجموعة الحالات (التصنيف رقم 2)","metrics":"أداء النموذج على بيانات الاختبار","comparison":"مقارنة النماذج بالتحقق المتقاطع",
  "model":"النموذج المختار","bmi":"مؤشر كتلة الجسم المحسوب","accuracy":"الدقة","precision":"الإحكام","recall":"الاستدعاء","f1":"درجة F1","auc":"المساحة تحت المنحنى",
  "probability_note":"هذه النسبة ناتج غير مُعاير لنموذج دُرّب على مجموعة صغيرة (116 سجلًا)، وليست احتمالًا طبيًا حقيقيًا أو تشخيصًا فرديًا.",
  "notice":"هذا مشروع تعليمي فقط وليس جهازًا طبيًا. مجموعة Coimbra صغيرة ولا تثبت صلاحية الفحص أو التشخيص أو تقدير خطر المرض لشخص بعينه. لا تستخدم النتيجة لاتخاذ قرارات صحية.",
  "about_text":"يقارن المشروع ستة نماذج تقليدية للتعلم الآلي باستخدام مجموعة بيانات UCI Breast Cancer Coimbra التي تضم 116 سجلًا. يتم اختيار النموذج بالتحقق المتقاطع الطبقي على بيانات التدريب، ثم تُستخدم بيانات الاختبار المنفصلة للتقييم النهائي فقط.",
  "dataset":"مجموعة البيانات","features":"الخصائص المدخلة","sample_note":"القيم التجريبية أمثلة لتجربة الواجهة فقط، وليست سجلات مرضى حقيقية أو نطاقات طبية موصى بها.",
  "complete":"اكتمل التحليل.","result_heading":"ملخص التحليل","sample_title":"البيانات التجريبية",
  "sample_caption":"اختر مجموعة لتعبئة الحقول تلقائيًا.",
  "sample_placeholder":"اختر مجموعة تجريبية…","sample_names":["المجموعة التجريبية ١","المجموعة التجريبية ٢","المجموعة التجريبية ٣"],
  "core":"القياسات الأساسية","lab":"القياسات المعملية","input_step":"٠١ / إدخال البيانات","results_step":"٠٢ / لوحة التحليل",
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
:root { --forest:#183c32; --mint:#b8d9c5; --ink:#20352e; --line:#dce8df; }
.stApp {background:linear-gradient(180deg,#f8faf8 0%,#eef4ef 100%);color:var(--ink);}
.block-container {max-width:1240px;padding:1.35rem clamp(1rem,3vw,2.25rem) 3.2rem;}
.hero {padding:clamp(1.15rem,2.5vw,1.8rem);border-radius:22px;background:linear-gradient(120deg,#17392f 0%,#315e4c 65%,#527b64 100%);color:#fff;margin:.35rem 0 1.45rem;box-shadow:0 12px 30px rgba(24,60,50,.12);}
.hero h1 {margin:0 0 .4rem;font-size:clamp(1.65rem,3.8vw,2.5rem);letter-spacing:-.035em;line-height:1.15;}
.hero p {margin:0;color:#e1eee5;opacity:.96;line-height:1.55;}
.compact-header {display:flex;align-items:center;gap:.65rem;min-width:0;padding:.12rem 0 .2rem;}
.compact-icon {display:inline-flex;align-items:center;justify-content:center;flex:0 0 2.45rem;width:2.45rem;height:2.45rem;border-radius:.85rem;background:#e5f0e8;font-size:1.35rem;line-height:1;}
.compact-brand {font-size:clamp(1.15rem,2.2vw,1.5rem);font-weight:800;letter-spacing:-.035em;line-height:1.2;color:var(--forest);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
div.st-key-language-switch button {white-space:normal;line-height:1.25;min-height:2.55rem;}

.eyebrow {color:#638674;font-size:.75rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;margin:.2rem 0 .55rem;}
.section-card {padding:clamp(1rem,2vw,1.45rem);border:1px solid var(--line);border-radius:20px;background:#fff;margin:.8rem 0 1.15rem;box-shadow:0 8px 24px rgba(25,61,47,.045);}
.result-card {padding:clamp(1rem,2.2vw,1.5rem);border:1px solid #d7e7dc;border-radius:22px;background:linear-gradient(135deg,#f2f8f3,#fff);margin:1rem 0 1.2rem;}
.probability-value {font-size:clamp(2rem,6vw,3.1rem);line-height:1.15;font-weight:800;color:#347451;margin:.2rem 0 .55rem;}
.muted-note {font-size:.88rem;color:#64786d;line-height:1.7;}
[data-testid="stMetric"] {min-height:108px;height:100%;padding:15px 16px;border-radius:16px;border:1px solid var(--line);background:#fff;box-shadow:0 5px 16px rgba(25,61,47,.035);overflow-wrap:anywhere;}
[data-testid="stMetricLabel"] {line-height:1.4;white-space:normal;}
[data-testid="stForm"] {border:1px solid var(--line);border-radius:20px;padding:clamp(1rem,2vw,1.45rem);background:#fff;box-shadow:0 8px 24px rgba(25,61,47,.04);}
.stButton>button,[data-testid="stFormSubmitButton"] button {border-radius:14px;min-height:2.9rem;padding:.55rem 1rem;font-weight:700;transition:all .18s ease;border:1px solid #d6e5da;}
.stButton>button:hover,[data-testid="stFormSubmitButton"] button:hover {transform:translateY(-1px);box-shadow:0 7px 16px rgba(24,60,50,.12);}
[data-testid="stFormSubmitButton"] button[kind="primary"],.stButton>button[kind="primary"] {background:linear-gradient(110deg,#214b3d,#397456);color:white;border:0;}
div.st-key-language-switch button {border-radius:999px;min-height:2.45rem;padding:.35rem 1.05rem;background:#fff;color:#244f42;border:1px solid #d6e5da;box-shadow:0 3px 12px rgba(24,60,50,.06);font-size:.9rem;}
[data-testid="stSelectbox"]>div,[data-testid="stNumberInput"]>div {border-radius:12px;}
[data-testid="stSelectbox"] [role="combobox"] {min-height:2.8rem;border-radius:13px;}
[data-testid="stNumberInput"] input {min-height:2.65rem;}
[data-testid="stWidgetLabel"] p {font-weight:650;color:#29483c;}
[data-testid="stForm"] [data-testid="stMarkdown"] strong {color:#214b3d;font-size:1.02rem;}
div[data-testid="stDataFrame"] {border-radius:15px;overflow:hidden;}
hr {border-color:var(--line);}
@media (min-width:761px) and (max-width:1050px) {.block-container{padding-left:1.1rem;padding-right:1.1rem;}[data-testid="stMetric"]{padding:12px;min-height:100px;}}
@media (max-width:760px) {
 .block-container{padding:.75rem .75rem 2rem;}
 .hero{padding:1.05rem;border-radius:17px;margin-bottom:1rem;}
 .section-card,.result-card{padding:.95rem;border-radius:16px;}
 [data-testid="stForm"]{padding:.85rem;border-radius:16px;}
 .stHorizontalBlock{flex-wrap:wrap;gap:.45rem!important;}
 .stHorizontalBlock>[data-testid="column"]{flex:1 1 100%!important;min-width:100%!important;}
 [data-testid="stMetric"]{min-height:unset;padding:11px 12px;}
 .stButton>button,[data-testid="stFormSubmitButton"] button{width:100%;min-height:2.8rem;}
 .stHorizontalBlock:has(.compact-header){flex-wrap:nowrap!important;align-items:center!important;gap:.45rem!important;}
 .stHorizontalBlock:has(.compact-header)>[data-testid="column"]:first-child{flex:1 1 auto!important;min-width:0!important;}
 .stHorizontalBlock:has(.compact-header)>[data-testid="column"]:last-child{flex:0 0 auto!important;min-width:0!important;width:auto!important;}
 .compact-header{padding:.1rem 0 .2rem;gap:.5rem;}
 .compact-icon{flex-basis:2.2rem;width:2.2rem;height:2.2rem;font-size:1.2rem;}
 .compact-brand{font-size:1.12rem;}
 div.st-key-language-switch button{width:auto;min-width:0;min-height:2.55rem;font-size:.8rem;padding:.3rem .65rem;}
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
def evaluate_models():
    dataset = fetch_ucirepo(id=451)
    X = dataset.data.features.copy()
    y = pd.to_numeric(dataset.data.targets.iloc[:, 0], errors="raise").astype(int)
    X = X.apply(pd.to_numeric, errors="coerce")[FEATURES]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=SEED, stratify=y
    )
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced", random_state=SEED))
        ]),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=SEED))
        ]),
        "KNN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5, weights="distance"))
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=SEED))
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingClassifier(n_estimators=80, learning_rate=.04, max_depth=1, min_samples_leaf=3, random_state=SEED))
        ])
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, est in models.items():
        scores = cross_validate(
            est, X_train, y_train, cv=cv,
            scoring={"accuracy": "accuracy", "f1": "f1", "auc": "roc_auc"}
        )
        rows.append({
            "Model": name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV F1": scores["test_f1"].mean(),
            "CV ROC-AUC": scores["test_auc"].mean()
        })
    best = max(rows, key=lambda r: r["CV ROC-AUC"])["Model"]
    model = models[best].fit(X_train, y_train)
    pred = model.predict(X_test)
    positive_class = 2
    proba = model.predict_proba(X_test)[:, list(model.classes_).index(positive_class)]
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, pos_label=positive_class, zero_division=0),
        "Recall": recall_score(y_test, pred, pos_label=positive_class, zero_division=0),
        "F1": f1_score(y_test, pred, pos_label=positive_class, zero_division=0),
        "ROC-AUC": roc_auc_score((y_test == positive_class).astype(int), proba)
    }
    return {
        "model": model,
        "name": best,
        "metrics": metrics,
        "comparison": pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)
    }


def render_result(result):
    pred = result["prediction"]
    st.markdown("<div class='result-card'>", unsafe_allow_html=True)
    st.subheader(t["result_heading"])
    st.markdown("### " + (t["patient"] if pred == 2 else t["control"]))
    st.caption(t["prediction"])
    st.markdown(
        "<div class='muted-note'>" + t["disease_probability"] + "</div>"
        + "<div class='probability-value'>" + f'{result["class2_probability"]:.1f}%' + "</div>",
        unsafe_allow_html=True
    )
    st.progress(max(0.0, min(1.0, result["class2_probability"] / 100.0)))
    st.caption(t["probability_note"])
    st.markdown("</div>", unsafe_allow_html=True)

    a, b, c = st.columns(3)
    a.metric(t["confidence"], f'{result["confidence"]:.1f}%')
    b.metric(t["bmi"], f'{result["bmi"]:.1f}')
    c.metric(t["model"], result["data"]["name"])

    st.subheader(t["metrics"])
    metric_labels = [
        ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
        ("F1", "f1"), ("ROC-AUC", "auc")
    ]
    cols = st.columns(5)
    for col, (key, label) in zip(cols, metric_labels):
        col.metric(t[label], f'{result["data"]["metrics"][key]:.3f}')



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
    if st.button("🌐  " + t["language"], key="language-switch", use_container_width=True):
        st.session_state.lang = "ar" if lang == "en" else "en"
        st.rerun()

if st.session_state.screen == "input":
    st.markdown("<div class='eyebrow'>" + t["input_step"] + "</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero'><h1>" + t["heading"] + "</h1><p>" + t["intro"] + "</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("**" + t["sample_title"] + "**")
    st.caption(t["sample_caption"])
    st.selectbox(
        "Sample data" if lang == "en" else "البيانات التجريبية",
        options=list(SAMPLES.keys()),
        format_func=lambda value: t["sample_names"][list(SAMPLES.keys()).index(value)],
        index=None,
        placeholder=t["sample_placeholder"],
        key="sample_choice",
        on_change=apply_sample,
        label_visibility="collapsed"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.form("patient_features", clear_on_submit=False):
        st.markdown("**" + t["core"] + "**")
        age_col, height_col = st.columns(2)
        age = age_col.number_input(t["age"], min_value=1.0, max_value=110.0, value=None, step=1.0, key="age", placeholder="—")
        height = height_col.number_input(t["height"], min_value=80.0, max_value=230.0, value=None, step=1.0, key="height", placeholder="—")
        weight = st.number_input(t["weight"], min_value=10.0, max_value=300.0, value=None, step=1.0, key="weight", placeholder="—")
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        st.markdown("**" + t["lab"] + "**")
        lab_a, lab_b = st.columns(2)
        glucose = lab_a.number_input(t["glucose"], min_value=0.01, value=None, key="glucose", placeholder="—")
        insulin = lab_b.number_input(t["insulin"], min_value=0.01, value=None, key="insulin", placeholder="—")
        lab_c, lab_d = st.columns(2)
        homa = lab_c.number_input(t["homa"], min_value=0.01, value=None, key="homa", placeholder="—")
        leptin = lab_d.number_input(t["leptin"], min_value=0.01, value=None, key="leptin", placeholder="—")
        lab_e, lab_f = st.columns(2)
        adiponectin = lab_e.number_input(t["adiponectin"], min_value=0.01, value=None, key="adiponectin", placeholder="—")
        resistin = lab_f.number_input(t["resistin"], min_value=0.01, value=None, key="resistin", placeholder="—")
        mcp = st.number_input(t["mcp"], min_value=0.01, value=None, key="mcp", placeholder="—")
        submitted = st.form_submit_button(t["run"], type="primary", use_container_width=True)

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
            with st.spinner(t["loading"]):
                try:
                    data = evaluate_models()
                    bmi = weight / ((height / 100) ** 2)
                    row = pd.DataFrame(
                        [[age, bmi, glucose, insulin, homa, leptin, adiponectin, resistin, mcp]],
                        columns=FEATURES
                    )
                    model = data["model"]
                    pred = int(model.predict(row)[0])
                    probs = model.predict_proba(row)[0]
                    classes = list(model.classes_)
                    confidence = float(probs[classes.index(pred)] * 100)
                    class2_probability = float(probs[classes.index(2)] * 100)
                    st.session_state.analysis = {
                        "data": data,
                        "prediction": pred,
                        "confidence": confidence,
                        "class2_probability": class2_probability,
                        "bmi": bmi
                    }
                    st.session_state.screen = "results"
                    st.rerun()
                except Exception as exc:
                    st.error(t["load_error"])

    st.info(t["notice"])

else:
    back_col, title_col = st.columns([1, 4])
    with back_col:
        if st.button("← " + t["back"], use_container_width=True):
            st.session_state.screen = "input"
            st.rerun()
    with title_col:
        st.markdown("<div class='eyebrow'>" + t["results_step"] + "</div>", unsafe_allow_html=True)
        st.subheader(t["result_heading"])

    result = st.session_state.analysis
    if result is None:
        st.info(t["empty_results"])
    else:
        render_result(result)
        st.markdown("<div class='eyebrow'>" + t["performance"] + "</div>", unsafe_allow_html=True)
        st.subheader(t["comparison"])
        st.dataframe(
            result["data"]["comparison"].rename(columns={
                "Model": t["table_model"], "CV Accuracy": t["table_accuracy"],
                "CV F1": t["table_f1"], "CV ROC-AUC": t["table_auc"]
            }).style.format({
                t["table_accuracy"]: "{:.3f}", t["table_f1"]: "{:.3f}", t["table_auc"]: "{:.3f}"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.warning(t["notice"])
