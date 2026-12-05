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
        "subtitle": "Educational machine-learning research • UCI Coimbra dataset",
        "input": "Patient data", "results": "Model results", "about": "About",
        "heading": "Explore the model with sample measurements",
        "intro": "Enter the dataset features below. Height and weight are used to calculate BMI.",
        "age": "Age (years)", "height": "Height (cm)", "weight": "Weight (kg)",
        "glucose": "Glucose", "insulin": "Insulin", "homa": "HOMA", "leptin": "Leptin",
        "adiponectin": "Adiponectin", "resistin": "Resistin", "mcp": "MCP.1",
        "run": "Run educational analysis", "clear": "Reset values",
        "need": "Complete all fields with valid positive numbers.",
        "loading": "Preparing and evaluating models… the first run may take a little longer.",
        "prediction": "Dataset-class prediction", "confidence": "Model confidence for predicted class",
        "disease_probability": "Model output for class 2",
        "control": "Control class (dataset label 1)", "patient": "Patient class (dataset label 2)",
        "metrics": "Held-out test metrics", "comparison": "Cross-validation comparison",
        "model": "Selected model", "bmi": "Calculated BMI", "accuracy": "Accuracy",
        "precision": "Precision", "recall": "Recall", "f1": "F1 score", "auc": "ROC-AUC",
        "probability_note": "This percentage is the model output on a small dataset (116 records) and is not calibrated. It is not a real medical probability. This project is educational, not a diagnostic tool.",
        "notice": "Important: this is a classroom demonstration, not a medical device. The Coimbra dataset is small and does not validate screening, diagnosis, or an individual's chance of disease. Do not use this output for healthcare decisions.",
        "about_text": "This project compares six classical machine-learning pipelines on the UCI Breast Cancer Coimbra dataset (116 records). Model selection uses stratified cross-validation on the training split; the held-out test split is used only for final evaluation.",
        "dataset": "Dataset", "features": "Predictor features", "sample": "Use illustrative sample values",
        "sample_note": "These values are placeholders for testing the interface, not recommended clinical ranges.",
        "complete": "Educational analysis completed.", "result_heading": "Your analysis result"
    },
    "ar": {
        "subtitle": "مشروع تعليمي للتعلم الآلي • مجموعة بيانات UCI Coimbra",
        "input": "بيانات الإدخال", "results": "نتائج النماذج", "about": "عن المشروع",
        "heading": "جرّب النموذج باستخدام قيم توضيحية",
        "intro": "أدخل خصائص مجموعة البيانات. يتم حساب مؤشر كتلة الجسم من الطول والوزن.",
        "age": "العمر (سنة)", "height": "الطول (سم)", "weight": "الوزن (كجم)",
        "glucose": "الجلوكوز", "insulin": "الإنسولين", "homa": "HOMA", "leptin": "Leptin",
        "adiponectin": "Adiponectin", "resistin": "Resistin", "mcp": "MCP.1",
        "run": "تشغيل التحليل التعليمي", "clear": "إعادة ضبط القيم",
        "need": "أكمل جميع الحقول بأرقام موجبة وصحيحة.",
        "loading": "جارٍ تجهيز النماذج وتقييمها… قد يستغرق التشغيل الأول وقتاً أطول.",
        "prediction": "تصنيف النموذج وفق بيانات المجموعة", "confidence": "ثقة النموذج في التصنيف",
        "disease_probability": "ناتج النموذج للفئة 2",
        "control": "فئة الضبط (تصنيف البيانات 1)", "patient": "فئة الحالات (تصنيف البيانات 2)",
        "metrics": "مقاييس الاختبار المنفصل", "comparison": "مقارنة التحقق المتقاطع",
        "model": "النموذج المختار", "bmi": "مؤشر كتلة الجسم المحسوب", "accuracy": "الدقة",
        "precision": "Precision", "recall": "Recall", "f1": "F1", "auc": "ROC-AUC",
        "probability_note": "النسبة دي ناتج الموديل على داتا صغيرة (116 سجل) وغير معايرة، مش احتمال طبي حقيقي، والمشروع تعليمي مش تشخيص.",
        "notice": "تنبيه مهم: هذا نموذج تعليمي وليس أداة طبية. مجموعة Coimbra صغيرة ولا تثبت صلاحية الفحص أو التشخيص أو تقدير احتمالية المرض لشخص بعينه. لا تستخدم النتيجة لاتخاذ قرارات صحية.",
        "about_text": "يقارن المشروع ستة نماذج تعلم آلي تقليدية على مجموعة بيانات UCI Breast Cancer Coimbra (116 سجلًا). اختيار النموذج يتم بالتحقق المتقاطع على بيانات التدريب فقط، ثم يُستخدم جزء الاختبار المنفصل للتقييم النهائي.",
        "dataset": "مجموعة البيانات", "features": "الخصائص المستخدمة", "sample": "إدخال قيم تجريبية",
        "sample_note": "هذه قيم افتراضية لاختبار الواجهة وليست نطاقات طبية موصى بها.",
        "complete": "اكتمل التحليل التعليمي.", "result_heading": "نتيجة التحليل"
    }
}

if "lang" not in st.session_state:
    st.session_state.lang = "en"
if "analysis" not in st.session_state:
    st.session_state.analysis = None

lang = st.session_state.lang
t = TEXT[lang]

st.markdown("""
<style>
:root { --forest:#183c32; --forest2:#244f42; --mint:#b8d9c5; --cream:#f5f8f5; --ink:#20352e; }
.stApp { background:linear-gradient(180deg,#f7faf7 0%,#eef4ef 100%); color:var(--ink); }
.block-container {max-width:1220px; padding:1.4rem clamp(.8rem,3vw,2rem) 3rem;}
.hero {padding:1.35rem 1.6rem; border-radius:22px; background:linear-gradient(120deg,#17392f 0%,#315e4c 65%,#527b64 100%); color:#fff; margin-bottom:1.2rem; box-shadow:0 12px 30px rgba(24,60,50,.13);}
.hero h1 {margin:0 0 .35rem 0; font-size:clamp(1.7rem,4vw,2.45rem); letter-spacing:-.035em;}
.hero p {margin:0; color:#e1eee5; opacity:.95;}
.eyebrow {color:#638674; font-size:.76rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase;}
.section-card {padding:1.2rem 1.3rem; border:1px solid #dce8df; border-radius:20px; background:#fff; margin:.65rem 0 1rem; box-shadow:0 8px 24px rgba(25,61,47,.045);}
.result-card {padding:1.35rem; border:1px solid #d7e7dc; border-radius:22px; background:linear-gradient(135deg,#f2f8f3,#fff); margin:.9rem 0 1rem;}
.probability-value {font-size:clamp(2rem,6vw,3.1rem); line-height:1.15; font-weight:800; color:#347451; margin:.15rem 0 .45rem;}
.muted-note {font-size:.88rem; color:#64786d; line-height:1.65;}
[data-testid="stMetric"] {height:100%; padding:15px 16px; border-radius:16px; border:1px solid #dce8df; background:#fff; box-shadow:0 5px 16px rgba(25,61,47,.035);}
[data-testid="stForm"] {border:1px solid #dce8df; border-radius:20px; padding:1.15rem; background:#fff; box-shadow:0 8px 24px rgba(25,61,47,.04);}
.stButton>button, [data-testid="stFormSubmitButton"] button {border-radius:13px; min-height:2.9rem; font-weight:700; transition:all .18s ease; border:1px solid #d6e5da;}
.stButton>button:hover, [data-testid="stFormSubmitButton"] button:hover {transform:translateY(-1px); box-shadow:0 7px 16px rgba(24,60,50,.12);}
[data-testid="stFormSubmitButton"] button[kind="primary"], .stButton>button[kind="primary"] {background:linear-gradient(110deg,#214b3d,#397456); color:white; border:0;}
div[data-testid="stDataFrame"] {border-radius:15px; overflow:hidden;}
[data-testid="stSelectbox"] > div, [data-testid="stNumberInput"] > div {border-radius:12px;}
hr {border-color:#dce8df;}
@media (max-width:640px) {
 .block-container {padding-top:.8rem; padding-left:.7rem; padding-right:.7rem;}
 .hero {padding:1.05rem; border-radius:17px;}
 .section-card,.result-card {padding:.9rem; border-radius:16px;}
 [data-testid="stMetric"] {padding:10px;}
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

top1, top2 = st.columns([5, 1])
with top1:
    st.markdown(
        "<div class='hero'><h1>🧬 BreastHealth AI</h1><p>" + t["subtitle"] + "</p></div>",
        unsafe_allow_html=True
    )
with top2:
    if st.button("العربية" if lang == "en" else "English", use_container_width=True):
        st.session_state.lang = "ar" if lang == "en" else "en"
        st.rerun()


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

# Header and language control remain available on both screens.
top1, top2 = st.columns([5, 1])
with top1:
    st.markdown(
        "<div class='hero'><div class='eyebrow' style='color:#c4dfce'>BREAST HEALTH • AI RESEARCH</div><h1>🧬 BreastHealth AI</h1><p>" + t["subtitle"] + "</p></div>",
        unsafe_allow_html=True
    )
with top2:
    if st.button("العربية" if lang == "en" else "English", use_container_width=True):
        st.session_state.lang = "ar" if lang == "en" else "en"
        st.rerun()

if st.session_state.screen == "input":
    st.markdown("<div class='eyebrow'>01 / INPUT WORKSPACE</div>", unsafe_allow_html=True)
    st.subheader(t["heading"])
    st.write(t["intro"])
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("**" + ("Choose an illustrative sample" if lang == "en" else "اختار مجموعة بيانات تجريبية") + "**")
    st.caption("Examples are for interface testing only — not real patient records or clinical guidance." if lang == "en" else "الأمثلة لاختبار الواجهة فقط، وليست سجلات مرضى حقيقية أو إرشادات طبية.")
    st.selectbox(
        "Sample data" if lang == "en" else "البيانات التجريبية",
        options=list(SAMPLES.keys()),
        index=None,
        placeholder="Select a sample set…" if lang == "en" else "اختار مجموعة بيانات…",
        key="sample_choice",
        on_change=apply_sample,
        label_visibility="collapsed"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.form("patient_features", clear_on_submit=False):
        st.markdown("**" + ("Core measurements" if lang == "en" else "القياسات الأساسية") + "**")
        a, b, c = st.columns(3)
        age = a.number_input(t["age"], min_value=1.0, max_value=110.0, value=None, step=1.0, key="age", placeholder="—")
        height = b.number_input(t["height"], min_value=80.0, max_value=230.0, value=None, step=1.0, key="height", placeholder="—")
        weight = c.number_input(t["weight"], min_value=10.0, max_value=300.0, value=None, step=1.0, key="weight", placeholder="—")
        st.markdown("**" + ("Laboratory measurements" if lang == "en" else "القياسات المعملية") + "**")
        d, e, f = st.columns(3)
        glucose = d.number_input(t["glucose"], min_value=0.01, value=None, key="glucose", placeholder="—")
        insulin = e.number_input(t["insulin"], min_value=0.01, value=None, key="insulin", placeholder="—")
        homa = f.number_input(t["homa"], min_value=0.01, value=None, key="homa", placeholder="—")
        g, h, i = st.columns(3)
        leptin = g.number_input(t["leptin"], min_value=0.01, value=None, key="leptin", placeholder="—")
        adiponectin = h.number_input(t["adiponectin"], min_value=0.01, value=None, key="adiponectin", placeholder="—")
        resistin = i.number_input(t["resistin"], min_value=0.01, value=None, key="resistin", placeholder="—")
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
                    st.error(f"Could not prepare the dataset or models: {exc}")

    st.info(t["notice"])

else:
    back_col, title_col = st.columns([1, 4])
    with back_col:
        if st.button("← " + ("Back to input" if lang == "en" else "العودة للإدخال"), use_container_width=True):
            st.session_state.screen = "input"
            st.rerun()
    with title_col:
        st.markdown("<div class='eyebrow'>02 / ANALYSIS DASHBOARD</div>", unsafe_allow_html=True)
        st.subheader(t["result_heading"])

    result = st.session_state.analysis
    if result is None:
        st.info("Run an analysis from the input screen first." if lang == "en" else "شغّل التحليل من شاشة الإدخال أولاً.")
    else:
        render_result(result)
        st.markdown("<div class='eyebrow'>MODEL PERFORMANCE</div>", unsafe_allow_html=True)
        st.subheader(t["comparison"])
        st.dataframe(
            result["data"]["comparison"].style.format({
                "CV Accuracy": "{:.3f}", "CV F1": "{:.3f}", "CV ROC-AUC": "{:.3f}"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.warning(t["notice"])
