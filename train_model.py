import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

os.makedirs("models", exist_ok=True)

df = pd.read_csv("risk_factors_cervical_cancer.csv")
df.replace("?", np.nan, inplace=True)
df = df.apply(pd.to_numeric)

X = df.drop(columns=["Biopsy"])
y = df["Biopsy"]

imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
xgb = XGBClassifier(eval_metric="logloss", random_state=42)
lgbm = LGBMClassifier(random_state=42)

rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)
lgbm.fit(X_train, y_train)

meta_X = np.column_stack((
    rf.predict_proba(X_train)[:, 1],
    xgb.predict_proba(X_train)[:, 1],
    lgbm.predict_proba(X_train)[:, 1]
))

meta_model = LogisticRegression()
meta_model.fit(meta_X, y_train)

joblib.dump(rf, "models/rf.pkl")
joblib.dump(xgb, "models/xgb.pkl")
joblib.dump(lgbm, "models/lgbm.pkl")
joblib.dump(meta_model, "models/meta_model.pkl")
joblib.dump(imputer, "models/imputer.pkl")

print("✅ Models trained successfully")