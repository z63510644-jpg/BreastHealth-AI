"""BreastHealth AI — bilingual educational ML desktop prototype.
Not a medical device. Never use its output for diagnosis or treatment.
"""
import math
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

DATASET_ID = 451
SEED = 42
FEATURES = ["Age", "BMI", "Glucose", "Insulin", "HOMA", "Leptin", "Adiponectin", "Resistin", "MCP.1"]
FIELDS = [("Age", "age"), ("Height (cm)", "height"), ("Weight (kg)", "weight"),
          ("Glucose", "glucose"), ("Insulin", "insulin"), ("HOMA", "homa"),
          ("Leptin", "leptin"), ("Adiponectin", "adiponectin"),
          ("Resistin", "resistin"), ("MCP.1", "mcp")]
TEXT = {
 "en": {"title":"BreastHealth AI","sub":"Educational machine-learning research prototype",
 "input":"Patient measurements","results":"Analysis dashboard","run":"RUN ANALYSIS","clear":"CLEAR",
 "loading":"Loading UCI dataset and evaluating models…","ready":"Models ready",
 "age":"Age (years)","height":"Height (cm)","weight":"Weight (kg)","glucose":"Glucose",
 "insulin":"Insulin","homa":"HOMA","leptin":"Leptin","adiponectin":"Adiponectin",
 "resistin":"Resistin","mcp":"MCP.1","bmi":"Calculated BMI","prediction":"Model class",
 "patient":"Dataset class: Patient","control":"Dataset class: Control","confidence":"Model class confidence",
 "note":"Confidence is not an individual's cancer probability. This prototype is not clinically validated.",
 "metrics":"Held-out test metrics","comparison":"Model comparison (5-fold CV on training data)",
 "back":"BACK TO INPUT","required":"Enter valid numeric values in every field.",
 "error":"Could not load UCI data. Check internet and installed requirements.",
 "disclaimer":"EDUCATIONAL ONLY — Not for screening, diagnosis, risk estimation or medical decisions. Consult a qualified healthcare professional for health concerns.",
 "lang":"العربية","theme":"Light mode"},
 "ar": {"title":"BreastHealth AI","sub":"نموذج بحثي تعليمي للتعلم الآلي",
 "input":"بيانات القياسات","results":"لوحة نتائج التحليل","run":"ابدأ التحليل","clear":"مسح البيانات",
 "loading":"جارٍ تحميل بيانات UCI وتقييم النماذج…","ready":"النماذج جاهزة",
 "age":"العمر (سنة)","height":"الطول (سم)","weight":"الوزن (كجم)","glucose":"الجلوكوز",
 "insulin":"الإنسولين","homa":"HOMA","leptin":"Leptin","adiponectin":"Adiponectin",
 "resistin":"Resistin","mcp":"MCP.1","bmi":"مؤشر كتلة الجسم","prediction":"تصنيف النموذج",
 "patient":"فئة مرضى في مجموعة البيانات","control":"فئة ضابطة في مجموعة البيانات",
 "confidence":"ثقة النموذج في التصنيف","note":"هذه الثقة ليست احتمال إصابة شخص بعينه. النموذج غير معتمد سريرياً.",
 "metrics":"مقاييس مجموعة الاختبار المنفصلة","comparison":"مقارنة النماذج (تحقق متقاطع 5 طيات على بيانات التدريب)",
 "back":"العودة للإدخال","required":"أدخل قيماً رقمية صحيحة في جميع الحقول.",
 "error":"تعذر تحميل بيانات UCI. تحقق من الإنترنت وتثبيت المتطلبات.",
 "disclaimer":"للتعليم فقط — لا يُستخدم للفحص أو التشخيص أو تقدير المخاطر أو اتخاذ قرارات طبية. استشر مختصاً صحياً مؤهلاً عند وجود مخاوف صحية.",
 "lang":"English","theme":"الوضع الفاتح"}
}
PALETTES = {
 "dark":{"bg":"#11131A","panel":"#1B1F2A","card":"#242A37","field":"#303848","fg":"#F4F5F8","muted":"#A8B0C0","accent":"#E58AB8","good":"#67C7A5","bad":"#F07883"},
 "light":{"bg":"#F4F1F3","panel":"#FFFFFF","card":"#F8F5F7","field":"#F0EAF0","fg":"#29232B","muted":"#756D78","accent":"#B94F83","good":"#347D63","bad":"#C84E60"}}

def make_models():
    return {
      "Logistic Regression": Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",LogisticRegression(class_weight="balanced",max_iter=2000,random_state=SEED))]),
      "Random Forest": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=250,min_samples_leaf=2,class_weight="balanced",random_state=SEED))]),
      "SVM": Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",SVC(C=1,kernel="rbf",probability=True,class_weight="balanced",random_state=SEED))]),
      "KNN": Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",KNeighborsClassifier(n_neighbors=5,weights="distance"))]),
      "Decision Tree": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,class_weight="balanced",random_state=SEED))]),
      "Gradient Boosting": Pipeline([("imputer",SimpleImputer(strategy="median")),("model",GradientBoostingClassifier(n_estimators=80,learning_rate=.04,max_depth=1,min_samples_leaf=3,random_state=SEED))])
    }

def train():
    ds = fetch_ucirepo(id=DATASET_ID)
    X = ds.data.features.copy().apply(pd.to_numeric, errors="coerce")[FEATURES]
    y = pd.to_numeric(ds.data.targets.iloc[:,0], errors="raise").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.25,stratify=y,random_state=SEED)
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    models, rows = make_models(), []
    for name, model in models.items():
        scores = cross_val_score(model,Xtr,ytr,cv=cv,scoring="roc_auc")
        rows.append((name,float(scores.mean())))
    best_name = max(rows,key=lambda x:x[1])[0]
    best = models[best_name].fit(Xtr,ytr)
    pred = best.predict(Xte)
    positive_index = list(best.classes_).index(2)
    prob = best.predict_proba(Xte)[:,positive_index]
    metrics = {"Accuracy":accuracy_score(yte,pred),
               "Precision":precision_score(yte,pred,pos_label=2,zero_division=0),
               "Recall":recall_score(yte,pred,pos_label=2,zero_division=0),
               "F1":f1_score(yte,pred,pos_label=2,zero_division=0),
               "ROC-AUC":roc_auc_score((yte==2).astype(int),prob)}
    return best,best_name,metrics,sorted(rows,key=lambda x:x[1],reverse=True)

class App:
    def __init__(self,root):
        self.root=root; self.lang="en"; self.mode="dark"; self.model=None
        self.entries={}; self.last=None; self.metrics={}; self.comparison=[]
        root.title("BreastHealth AI"); root.geometry("1050x780"); root.minsize(800,620)
        self.header=tk.Frame(root); self.header.pack(fill="x",padx=24,pady=18)
        self.brand=tk.Label(self.header,font=("Arial",20,"bold")); self.brand.pack(side="left")
        self.controls=tk.Frame(self.header); self.controls.pack(side="right")
        self.lang_btn=tk.Button(self.controls,command=self.toggle_lang,relief="flat",padx=12,pady=8); self.lang_btn.pack(side="left",padx=4)
        self.theme_btn=tk.Button(self.controls,command=self.toggle_theme,relief="flat",padx=12,pady=8); self.theme_btn.pack(side="left",padx=4)
        self.nav=tk.Frame(root); self.nav.pack(fill="x",padx=24,pady=(0,12))
        self.input_btn=tk.Button(self.nav,command=self.show_input,relief="flat",padx=16,pady=9); self.input_btn.pack(side="left",padx=4)
        self.result_btn=tk.Button(self.nav,command=self.show_results,relief="flat",padx=16,pady=9); self.result_btn.pack(side="left",padx=4)
        self.status=tk.Label(root,anchor="w"); self.status.pack(side="bottom",fill="x",padx=24,pady=12)
        self.body=tk.Frame(root); self.body.pack(fill="both",expand=True,padx=24,pady=8)
        self.refresh(); self.show_input()
        threading.Thread(target=self.load_model,daemon=True).start()

    def t(self,k): return TEXT[self.lang][k]
    def c(self): return PALETTES[self.mode]
    def refresh(self):
        c=self.c(); self.root.configure(bg=c["bg"])
        for f in (self.header,self.controls,self.nav,self.body): f.configure(bg=c["bg"])
        self.brand.configure(text=self.t("title"),bg=c["bg"],fg=c["accent"])
        for b in (self.lang_btn,self.theme_btn,self.input_btn,self.result_btn):
            b.configure(bg=c["card"],fg=c["fg"],activebackground=c["field"],activeforeground=c["fg"],font=("Arial",10,"bold"))
        self.lang_btn.configure(text=self.t("lang")); self.theme_btn.configure(text=self.t("theme"))
        self.input_btn.configure(text=self.t("input")); self.result_btn.configure(text=self.t("results"))
        self.status.configure(text=self.t("ready") if self.model else self.t("loading"),bg=c["bg"],fg=c["muted"])

    def clear(self):
        for w in self.body.winfo_children(): w.destroy()
    def card(self,parent=None):
        return tk.Frame(parent or self.body,bg=self.c()["panel"],padx=20,pady=18,highlightthickness=1,highlightbackground=self.c()["field"])
    def load_model(self):
        try: result=train(); self.root.after(0,lambda:self.loaded(result,None))
        except Exception as e: self.root.after(0,lambda:self.loaded(None,str(e)))
    def loaded(self,result,error):
        if error:
            self.status.configure(text=self.t("error"),fg=self.c()["bad"])
            messagebox.showerror(self.t("title"),self.t("error")+"\n"+error); return
        self.model,self.model_name,self.metrics,self.comparison=result
        self.refresh()
        if self.last is not None: self.show_results()
    def show_input(self):
        self.clear(); self.entries={}; c=self.c()
        panel=self.card(); panel.pack(fill="both",expand=True)
        tk.Label(panel,text=self.t("input"),font=("Arial",19,"bold"),bg=c["panel"],fg=c["accent"]).pack(anchor="w")
        tk.Label(panel,text=self.t("disclaimer"),wraplength=900,justify="left",bg=c["panel"],fg=c["muted"]).pack(anchor="w",pady=(8,12))
        grid=tk.Frame(panel,bg=c["panel"]); grid.pack(fill="x")
        for i,(key,label) in enumerate(FIELDS):
            cell=tk.Frame(grid,bg=c["panel"]); cell.grid(row=i//2,column=i%2,sticky="ew",padx=8,pady=7); grid.columnconfigure(i%2,weight=1)
            tk.Label(cell,text=self.t(label),bg=c["panel"],fg=c["fg"],font=("Arial",10,"bold")).pack(anchor="w",pady=(0,4))
            ent=tk.Entry(cell,bg=c["field"],fg=c["fg"],insertbackground=c["fg"],relief="flat",font=("Arial",12))
            ent.pack(fill="x",ipady=8); self.entries[key]=ent
        actions=tk.Frame(panel,bg=c["panel"]); actions.pack(anchor="w",pady=16)
        tk.Button(actions,text=self.t("clear"),command=self.clear_fields,bg=c["card"],fg=c["fg"],relief="flat",padx=16,pady=10).pack(side="left",padx=(0,8))
        tk.Button(actions,text=self.t("run"),command=self.analyze,bg=c["accent"],fg="#241622",relief="flat",font=("Arial",10,"bold"),padx=20,pady=10).pack(side="left")
    def clear_fields(self):
        for e in self.entries.values(): e.delete(0,"end")
    def analyze(self):
        if self.model is None:
            messagebox.showinfo(self.t("title"),self.t("loading")); return
        try:
            v={k:float(e.get().strip()) for k,e in self.entries.items()}
            if not all(math.isfinite(x) and x>=0 for x in v.values()) or min(v["Age"],v["Height"],v["Weight"])<=0: raise ValueError()
            bmi=v["Weight"]/(v["Height"]/100)**2
            row={"Age":v["Age"],"BMI":bmi,"Glucose":v["Glucose"],"Insulin":v["Insulin"],"HOMA":v["HOMA"],"Leptin":v["Leptin"],"Adiponectin":v["Adiponectin"],"Resistin":v["Resistin"],"MCP.1":v["MCP.1"]}
            sample=pd.DataFrame([[row[x] for x in FEATURES]],columns=FEATURES)
            pred=int(self.model.predict(sample)[0]); probs=self.model.predict_proba(sample)[0]
            conf=float(probs[list(self.model.classes_).index(pred)]*100)
            self.last=(pred,conf,bmi); self.show_results()
        except (ValueError,KeyError):
            messagebox.showerror(self.t("title"),self.t("required"))
    def show_results(self):
        self.clear(); c=self.c()
        if self.last is None:
            p=self.card(); p.pack(fill="both",expand=True)
            tk.Label(p,text=self.t("results"),bg=c["panel"],fg=c["accent"],font=("Arial",19,"bold")).pack(anchor="w")
            return
        pred,conf,bmi=self.last
        p=self.card(); p.pack(fill="x",pady=(0,12))
        tk.Label(p,text=self.t("results"),bg=c["panel"],fg=c["accent"],font=("Arial",19,"bold")).pack(anchor="w")
        tk.Label(p,text=self.t("patient" if pred==2 else "control"),bg=c["panel"],fg=c["bad"] if pred==2 else c["good"],font=("Arial",24,"bold")).pack(anchor="w",pady=10)
        tk.Label(p,text=f'{self.t("confidence")}: {conf:.1f}%     |     {self.t("bmi")}: {bmi:.2f}     |     {self.model_name}',bg=c["panel"],fg=c["fg"],font=("Arial",11,"bold")).pack(anchor="w")
        tk.Label(p,text=self.t("note"),bg=c["panel"],fg=c["muted"],wraplength=900).pack(anchor="w",pady=8)
        m=self.card(); m.pack(fill="x",pady=(0,12))
        tk.Label(m,text=self.t("metrics"),bg=c["panel"],fg=c["fg"],font=("Arial",13,"bold")).pack(anchor="w",pady=(0,10))
        row=tk.Frame(m,bg=c["panel"]); row.pack(fill="x")
        for i,(name,val) in enumerate(self.metrics.items()):
            tile=tk.Frame(row,bg=c["card"],padx=10,pady=12); tile.grid(row=0,column=i,sticky="nsew",padx=3); row.columnconfigure(i,weight=1)
            tk.Label(tile,text=name,bg=c["card"],fg=c["muted"]).pack()
            tk.Label(tile,text=f"{val:.1%}",bg=c["card"],fg=c["accent"],font=("Arial",16,"bold")).pack(pady=(5,0))
        comp=self.card(); comp.pack(fill="both",expand=True)
        tk.Label(comp,text=self.t("comparison"),bg=c["panel"],fg=c["fg"],font=("Arial",13,"bold")).pack(anchor="w",pady=(0,8))
        for name,score in self.comparison:
            tk.Label(comp,text=f"{name}    •    CV ROC-AUC: {score:.3f}",bg=c["panel"],fg=c["muted"],font=("Arial",10)).pack(anchor="w",pady=2)
        tk.Button(self.body,text=self.t("back"),command=self.show_input,bg=c["accent"],fg="#241622",relief="flat",padx=18,pady=10).pack(anchor="w",pady=12)
        tk.Label(self.body,text=self.t("disclaimer"),bg=c["bg"],fg=c["muted"],wraplength=950,justify="left").pack(anchor="w")
    def toggle_lang(self):
        self.lang="ar" if self.lang=="en" else "en"; self.refresh()
        if self.last is None: self.show_input()
        else: self.show_results()
    def toggle_theme(self):
        self.mode="light" if self.mode=="dark" else "dark"; self.refresh()
        if self.last is None: self.show_input()
        else: self.show_results()

def main():
    root=tk.Tk(); App(root); root.mainloop()

if __name__=="__main__": main()
