import streamlit as st
import pandas as pd
import numpy as np
from functools import lru_cache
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
        "input":"Patient data", "results":"Model results", "about":"About",
        "heading":"Explore the model with sample measurements",
        "intro":"Enter the dataset features below. Height and weight are used to calculate BMI.",
        "age":"Age (years)", "height":"Height (cm)", "weight":"Weight (kg)",
        "glucose":"Glucose", "insulin":"Insulin", "homa":"HOMA", "leptin":"Leptin",
        "adiponectin":"Adiponectin", "resistin":"Resistin", "mcp":"MCP.1",
        "run":"Run educational analysis", "clear":"Reset values",
        "need":"Complete all fields with valid positive numbers.",
        "loading":"Preparing and evaluating models… the first run may take a little longer.",
        "prediction":"Dataset-class prediction", "confidence":"Model confidence for predicted class",
        "control":"Control class (dataset label 1)", "patient":"Patient class (dataset label 2)",
        "metrics":"Held-out test metrics", "comparison":"Cross-validation comparison",
        "model":"Selected model", "bmi":"Calculated BMI", "accuracy":"Accuracy",
        "precision":"Precision", "recall":"Recall", "f1":"F1 score", "auc":"ROC-AUC",
        "notice":"Important: this is a classroom demonstration, not a medical device. The Coimbra dataset is small and does not validate screening, diagnosis, or an individual's chance of disease. Do not use this output for healthcare decisions.",
        "about_text":"This project compares six classical machine-learning pipelines on the UCI Breast Cancer Coimbra dataset (116 records). Model selection uses stratified cross-validation on the training split; the held-out test split is used only for final evaluation.",
        "dataset":"Dataset", "features":"Predictor features", "sample":"Use illustrative sample values",
        "sample_note":"These values are placeholders for testing the interface, not recommended clinical ranges."
    },
    "ar": {
        "subtitle":"مشروع تعليمي للتعلم الآلي • مجموعة بيانات UCI Coimbra",
        "input":"بيانات الإدخال", "results":"نتائج النماذج", "about":"عن المشروع",
        "heading":"جرّب النموذج باستخدام قيم توضيحية",
        "intro":"أدخل خصائص مجموعة البيانات. يتم حساب مؤشر كتلة الجسم من الطول والوزن.",
        "age":"العمر (سنة)", "height":"الطول (سم)", "weight":"الوزن (كجم)",
        "glucose":"الجلوكوز", "insulin":"الإنسولين", "homa":"HOMA", "leptin":"Leptin",
        "adiponectin":"Adiponectin", "resistin":"Resistin", "mcp":"MCP.1",
        "run":"تشغيل التحليل التعليمي", "clear":"إعادة ضبط القيم",
        "need":"أكمل جميع الحقول بأرقام موجبة وصحيحة.",
        "loading":"جارٍ تجهيز النماذج وتقييمها… قد يستغرق التشغيل الأول وقتاً أطول.",
        "prediction":"تصنيف النموذج وفق بيانات المجموعة", "confidence":"ثقة النموذج في التصنيف",
        "control":"فئة الضبط (تصنيف البيانات 1)", "patient":"فئة الحالات (تصنيف البيانات 2)",
        "metrics":"مقاييس الاختبار المنفصل", "comparison":"مقارنة التحقق المتقاطع",
        "model":"النموذج المختار", "bmi":"مؤشر كتلة الجسم المحسوب", "accuracy":"الدقة",
        "precision":"Precision", "recall":"Recall", "f1":"F1", "auc":"ROC-AUC",
        "notice":"تنبيه مهم: هذا نموذج تعليمي وليس أداة طبية. مجموعة Coimbra صغيرة ولا تثبت صلاحية الفحص أو التشخيص أو تقدير احتمالية المرض لشخص بعينه. لا تستخدم النتيجة لاتخاذ قرارات صحية.",
        "about_text":"يقارن المشروع ستة نماذج تعلم آلي تقليدية على مجموعة بيانات UCI Breast Cancer Coimbra (116 سجلًا). اختيار النموذج يتم بالتحقق المتقاطع على بيانات التدريب فقط، ثم يُستخدم جزء الاختبار المنفصل للتقييم النهائي.",
        "dataset":"مجموعة البيانات", "features":"الخصائص المستخدمة", "sample":"إدخال قيم تجريبية",
        "sample_note":"هذه قيم افتراضية لاختبار الواجهة وليست نطاقات طبية موصى بها."
    }
}
if "lang" not in st.session_state: st.session_state.lang = "en"
if "analysis" not in st.session_state: st.session_state.analysis = None
lang = st.session_state.lang
t = TEXT[lang]

st.markdown("""
<style>
.block-container{max-width:1180px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stMetric"]{background:rgba(115,145,128,.10);padding:16px;border-radius:14px;border:1px solid rgba(115,145,128,.2)}
.hero{padding:1.5rem 1.7rem;border-radius:20px;background:linear-gradient(120deg,#203d36,#496b5d);color:#fff;margin-bottom:1rem}
.small-note{font-size:.88rem;opacity:.8}
</style>
""", unsafe_allow_html=True)

top1, top2 = st.columns([5,1])
with top1:
    st.markdown("<div class='hero'><h1>🧬 BreastHealth AI</h1><div>"+t["subtitle"]+"</div></div>", unsafe_allow_html=True)
with top2:
    if st.button("العربية" if lang=="en" else "English", use_container_width=True):
        st.session_state.lang = "ar" if lang=="en" else "en"
        st.rerun()

tab_input, tab_results, tab_about = st.tabs([t["input"], t["results"], t["about"]])
@st.cache_resource(show_spinner=False)
def evaluate_models():
    dataset = fetch_ucirepo(id=451)
    X = dataset.data.features.copy()
    y = pd.to_numeric(dataset.data.targets.iloc[:,0], errors="raise").astype(int)
    X = X.apply(pd.to_numeric, errors="coerce")[FEATURES]
    X_train, X_test, y_train, y_test = train_test_split(
        X,y,test_size=.25,random_state=SEED,stratify=y
    )
    models = {
        "Logistic Regression": Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",LogisticRegression(max_iter=2000,class_weight="balanced",random_state=SEED))]),
        "Random Forest": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=250,min_samples_leaf=2,class_weight="balanced",random_state=SEED))]),
        "SVM": Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",SVC(C=1.0,kernel="rbf",probability=True,class_weight="balanced",random_state=SEED))]),
        "KNN": Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",KNeighborsClassifier(n_neighbors=5,weights="distance"))]),
        "Decision Tree": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,class_weight="balanced",random_state=SEED))]),
        "Gradient Boosting": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",GradientBoostingClassifier(n_estimators=80,learning_rate=.04,max_depth=1,min_samples_leaf=3,random_state=SEED))])
    }
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    rows=[]
    for name,est in models.items():
        scores=cross_validate(est,X_train,y_train,cv=cv,scoring={"accuracy":"accuracy","f1":"f1","auc":"roc_auc"})
        rows.append({"Model":name,"CV Accuracy":scores["test_accuracy"].mean(),"CV F1":scores["test_f1"].mean(),"CV ROC-AUC":scores["test_auc"].mean()})
    best=max(rows,key=lambda r:r["CV ROC-AUC"])["Model"]
    model=models[best].fit(X_train,y_train)
    pred=model.predict(X_test)
    positive_class=2
    proba=model.predict_proba(X_test)[:,list(model.classes_).index(positive_class)]
    metrics={
        "Accuracy":accuracy_score(y_test,pred),
        "Precision":precision_score(y_test,pred,pos_label=positive_class,zero_division=0),
        "Recall":recall_score(y_test,pred,pos_label=positive_class,zero_division=0),
        "F1":f1_score(y_test,pred,pos_label=positive_class,zero_division=0),
        "ROC-AUC":roc_auc_score((y_test==positive_class).astype(int),proba)
    }
    return {"model":model,"name":best,"metrics":metrics,"comparison":pd.DataFrame(rows).sort_values("CV ROC-AUC",ascending=False).reset_index(drop=True)}


with tab_input:
    st.subheader(t["heading"])
    st.write(t["intro"])
    st.caption(t["sample_note"])
    with st.form("patient_features"):
        a,b,c = st.columns(3)
        age = a.number_input(t["age"], min_value=1.0, max_value=110.0, value=48.0)
        height = b.number_input(t["height"], min_value=80.0, max_value=230.0, value=165.0)
        weight = c.number_input(t["weight"], min_value=10.0, max_value=300.0, value=68.0)
        d,e,f = st.columns(3)
        glucose = d.number_input(t["glucose"], min_value=0.01, value=90.0)
        insulin = e.number_input(t["insulin"], min_value=0.01, value=10.0)
        homa = f.number_input(t["homa"], min_value=0.01, value=2.0)
        g,h,i = st.columns(3)
        leptin = g.number_input(t["leptin"], min_value=0.01, value=15.0)
        adiponectin = h.number_input(t["adiponectin"], min_value=0.01, value=10.0)
        resistin = i.number_input(t["resistin"], min_value=0.01, value=8.0)
        mcp = st.number_input(t["mcp"], min_value=0.01, value=400.0)
        submitted = st.form_submit_button(t["run"], type="primary", use_container_width=True)
    if submitted:
        with st.spinner(t["loading"]):
            try:
                data = evaluate_models()
                bmi = weight / ((height/100)**2)
                row = pd.DataFrame([[age,bmi,glucose,insulin,homa,leptin,adiponectin,resistin,mcp]], columns=FEATURES)
                model = data["model"]
                pred = int(model.predict(row)[0])
                probs = model.predict_proba(row)[0]
                conf = float(probs[list(model.classes_).index(pred)]*100)
                st.session_state.analysis = {"data":data,"prediction":pred,"confidence":conf,"bmi":bmi}
                st.success(t["loading"].replace("… the first run may take a little longer.","") if lang=="en" else "اكتمل التحليل التعليمي.")
            except Exception as exc:
                st.error(f"Could not prepare the dataset or models: {exc}")
    st.info(t["notice"])

with tab_results:
    result = st.session_state.analysis
    if result is None:
        st.info(t["loading"])
    else:
        pred = result["prediction"]
        st.subheader(t["prediction"])
        st.markdown("### "+(t["patient"] if pred==2 else t["control"]))
        x,y,z = st.columns(3)
        x.metric(t["confidence"], f'{result["confidence"]:.1f}%')
        y.metric(t["bmi"], f'{result["bmi"]:.1f}')
        z.metric(t["model"], result["data"]["name"])
        st.caption("Confidence is the model's confidence in its dataset class, not an individual's probability of disease.")
        st.subheader(t["metrics"])
        metric_labels = [("Accuracy","accuracy"),("Precision","precision"),("Recall","recall"),("F1","f1"),("ROC-AUC","auc")]
        cols = st.columns(5)
        for col,(key,label) in zip(cols,metric_labels): col.metric(t[label],f'{result["data"]["metrics"][key]:.3f}')
        st.subheader(t["comparison"])
        st.dataframe(result["data"]["comparison"].style.format({
            "CV Accuracy":"{:.3f}","CV F1":"{:.3f}","CV ROC-AUC":"{:.3f}"
        }), use_container_width=True, hide_index=True)
        st.warning(t["notice"])

with tab_about:
    st.subheader(t["about"])
    st.write(t["about_text"])
    st.write("**"+t["dataset"]+":** UCI Breast Cancer Coimbra (dataset ID 451)")
    st.write("**"+t["features"]+":** "+", ".join(FEATURES))
    st.warning(t["notice"])

