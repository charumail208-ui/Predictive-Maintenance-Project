from pathlib import Path
import zipfile, io, requests
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / "ai4i2020.csv"
TARGET = "Machine failure"
FEATURE_COLUMNS = ["Type","Air temperature [K]","Process temperature [K]",
                   "Rotational speed [rpm]","Torque [Nm]","Tool wear [min]"]

def load_dataset():
    if not CSV_PATH.exists():
        url = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            csv_name = next((n for n in archive.namelist() if n.lower().endswith("ai4i2020.csv")), None)
            if csv_name is None:
                raise FileNotFoundError("ai4i2020.csv was not found in the UCI archive.")
            CSV_PATH.write_bytes(archive.read(csv_name))
    df = pd.read_csv(CSV_PATH)
    required = FEATURE_COLUMNS + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    df = df[required].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    return df

def build_preprocessor():
    numeric = FEATURE_COLUMNS[1:]
    categorical = ["Type"]
    numeric_pipe = SkPipeline([("imputer",SimpleImputer(strategy="median")),
                               ("scale",StandardScaler())])
    categorical_pipe = SkPipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                                   ("onehot",OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num",numeric_pipe,numeric),
                              ("cat",categorical_pipe,categorical)])

def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET]
    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=.20,random_state=42,stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500,class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250,max_depth=None,
             min_samples_leaf=2,class_weight="balanced_subsample",random_state=42,n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120,
             learning_rate=.06,max_depth=2,random_state=42)
    }
    results=[]
    fitted={}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess",build_preprocessor()),
                         ("oversample",RandomOverSampler(random_state=42)),
                         ("model",estimator)])
        pipe.fit(X_train,y_train)
        pred=pipe.predict(X_test)
        prob=pipe.predict_proba(X_test)[:,1]
        results.append({
            "Model":name,
            "Accuracy":accuracy_score(y_test,pred),
            "Precision":precision_score(y_test,pred,zero_division=0),
            "Recall":recall_score(y_test,pred,zero_division=0),
            "F1-score":f1_score(y_test,pred,zero_division=0),
            "ROC-AUC":roc_auc_score(y_test,prob)
        })
        fitted[name]=pipe
    best_name=max(results,key=lambda r:r["F1-score"])["Model"]
    return results,best_name,fitted[best_name],X_test,y_test
