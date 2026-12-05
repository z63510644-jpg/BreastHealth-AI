"""Train the fixed Coimbra educational model bundle from the checked-in CSV."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

ROOT=Path(__file__).resolve().parent
DATA_PATH=ROOT/"data"/"coimbra.csv"
MODEL_PATH=ROOT/"models"/"coimbra_model.joblib"
README_PATH=ROOT/"README.md"
FEATURES=["Age","BMI","Glucose","Insulin","HOMA","Leptin","Adiponectin","Resistin","MCP.1"]
SEED=42

def make_models():
    return {
      "Logistic Regression":Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",LogisticRegression(max_iter=2000,class_weight="balanced",random_state=SEED))]),
      "Random Forest":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=250,min_samples_leaf=2,class_weight="balanced",random_state=SEED))]),
      "SVM":Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",SVC(C=1.0,kernel="rbf",probability=True,class_weight="balanced",random_state=SEED))]),
      "KNN":Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",KNeighborsClassifier(n_neighbors=5,weights="distance"))]),
      "Decision Tree":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,class_weight="balanced",random_state=SEED))]),
      "Gradient Boosting":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",GradientBoostingClassifier(n_estimators=80,learning_rate=.04,max_depth=1,min_samples_leaf=3,random_state=SEED))])
    }

def update_readme(metrics,matrix,test_size,selected_name):
    readme=README_PATH.read_text(encoding="utf-8")
    start=readme.index("## Saved evaluation snapshot")
    end=readme.index("## Tests",start)
    section=f"""## Saved evaluation snapshot

Selected model: **{selected_name}**. These metrics are calculated on the held-out test split of **{test_size} records** after CV-only model selection:

| Metric | Test result |
|---|---:|
| Accuracy | {metrics["Accuracy"]:.3f} |
| Precision | {metrics["Precision"]:.3f} |
| Recall | {metrics["Recall"]:.3f} |
| F1 | {metrics["F1"]:.3f} |
| ROC-AUC | {metrics["ROC-AUC"]:.3f} |

Confusion matrix (rows are actual labels 1 and 2; columns are predicted labels 1 and 2):

| | Predicted 1 | Predicted 2 |
|---|---:|---:|
| Actual 1 | {matrix[0][0]} | {matrix[0][1]} |
| Actual 2 | {matrix[1][0]} | {matrix[1][1]} |

This is one small educational experiment, not real-world diagnostic or screening performance.

"""
    README_PATH.write_text(readme[:start]+section+readme[end:],encoding="utf-8")

def main():
    frame=pd.read_csv(DATA_PATH)
    X=frame[FEATURES].apply(pd.to_numeric,errors="coerce")
    y=pd.to_numeric(frame["Classification"],errors="raise").astype(int)
    if len(frame)!=116 or set(y.unique())!={1,2}: raise ValueError("Unexpected dataset shape or target labels.")
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=SEED,stratify=y)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    models,rows=make_models(),[]
    for name,estimator in models.items():
        scores=cross_validate(estimator,X_train,y_train,cv=cv,scoring={"accuracy":"accuracy","f1":"f1","auc":"roc_auc"})
        rows.append({"Model":name,"CV Accuracy":float(scores["test_accuracy"].mean()),"CV F1":float(scores["test_f1"].mean()),"CV ROC-AUC":float(scores["test_auc"].mean())})
    comparison=sorted(rows,key=lambda row:row["CV ROC-AUC"],reverse=True)
    selected_name=comparison[0]["Model"]
    selected_model=models[selected_name].fit(X_train,y_train)
    # The held-out test split is evaluated exactly once, after CV-only selection.
    prediction=selected_model.predict(X_test)
    positive_probability=selected_model.predict_proba(X_test)[:,list(selected_model.classes_).index(2)]
    metrics={"Accuracy":float(accuracy_score(y_test,prediction)),"Precision":float(precision_score(y_test,prediction,pos_label=2,zero_division=0)),"Recall":float(recall_score(y_test,prediction,pos_label=2,zero_division=0)),"F1":float(f1_score(y_test,prediction,pos_label=2,zero_division=0)),"ROC-AUC":float(roc_auc_score((y_test==2).astype(int),positive_probability))}
    fpr,tpr,_=roc_curve((y_test==2).astype(int),positive_probability)
    matrix=confusion_matrix(y_test,prediction,labels=[1,2]).tolist()
    bundle={"model":selected_model,"model_name":selected_name,"metrics":metrics,"comparison":comparison,
      "confusion_matrix":matrix,"roc_fpr":fpr.tolist(),"roc_tpr":tpr.tolist(),
      "test_size":int(len(y_test)),"dataset_size":int(len(frame)),"classes":[1,2],
      "seed":SEED,"test_size_fraction":.25,
      "selected_by":"5-fold stratified CV ROC-AUC on training split only"}
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,MODEL_PATH,compress=9)
    update_readme(metrics,matrix,len(y_test),selected_name)
    print({"selected_model":selected_name,"test_metrics":metrics,"test_size":len(y_test)})

if __name__=="__main__": main()
