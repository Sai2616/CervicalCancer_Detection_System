from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import os
import datetime

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

app = Flask(__name__)

# ==============================
# FOLDERS
# ==============================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==============================
# LOAD MODELS
# ==============================
rf = joblib.load("models/rf.pkl")
xgb = joblib.load("models/xgb.pkl")
lgbm = joblib.load("models/lgbm.pkl")
meta_model = joblib.load("models/meta_model.pkl")
imputer = joblib.load("models/imputer.pkl")

# ==============================
# GLOBAL STORAGE
# ==============================
analysis_data = {
    "results": [],
    "safe_count": 0,
    "danger_count": 0,
    "high_count": 0,
    "moderate_count": 0,

    "rf_acc": None,
    "xgb_acc": None,
    "lgbm_acc": None,
    "ensemble_acc": None,

    "rf_prec": None,
    "xgb_prec": None,
    "lgbm_prec": None,
    "ensemble_prec": None,

    "rf_rec": None,
    "xgb_rec": None,
    "lgbm_rec": None,
    "ensemble_rec": None,

    "rf_f1": None,
    "xgb_f1": None,
    "lgbm_f1": None,
    "ensemble_f1": None,

    "tn": None,
    "fp": None,
    "fn": None,
    "tp": None
}

# ==============================
# HOME PAGE
# ==============================
@app.route("/", methods=["GET", "POST"])
def index():
    global analysis_data

    if request.method == "POST":
        file = request.files.get("file")

        if file and file.filename != "":
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)

            df = pd.read_csv(path)
            df.replace("?", np.nan, inplace=True)
            df = df.apply(pd.to_numeric)

            if "Biopsy" in df.columns:
                X = df.drop(columns=["Biopsy"])
                y_true = df["Biopsy"]
            else:
                X = df.copy()
                y_true = None

            X = imputer.transform(X)

            # Base probabilities
            rf_prob = rf.predict_proba(X)[:, 1]
            xgb_prob = xgb.predict_proba(X)[:, 1]
            lgbm_prob = lgbm.predict_proba(X)[:, 1]

            # Ensemble
            meta_X = np.column_stack((rf_prob, xgb_prob, lgbm_prob))
            probs = meta_model.predict_proba(meta_X)[:, 1]

            results = []
            safe_count = danger_count = high_count = moderate_count = 0

            current_year = datetime.datetime.now().year

            for idx, prob in enumerate(probs):
                probability = round(prob * 100, 2)

                if probability >= 60:
                    risk = "HIGH"
                    high_count += 1
                    danger_count += 1
                elif probability >= 30:
                    risk = "MODERATE"
                    moderate_count += 1
                    danger_count += 1
                else:
                    risk = "LOW"
                    safe_count += 1

                unique_id = f"CC-{current_year}-{str(idx+1).zfill(4)}"

                row_data = df.iloc[idx].to_dict()

                results.append({
                "patient_id": unique_id,
                "risk": risk,
                "probability": probability,
                "details": row_data})

            # ==============================
            # PERFORMANCE METRICS
            # ==============================
            rf_acc = xgb_acc = lgbm_acc = ensemble_acc = None
            rf_prec = xgb_prec = lgbm_prec = ensemble_prec = None
            rf_rec = xgb_rec = lgbm_rec = ensemble_rec = None
            rf_f1 = xgb_f1 = lgbm_f1 = ensemble_f1 = None
            tn = fp = fn = tp = None

            if y_true is not None:
                rf_pred = rf.predict(X)
                xgb_pred = xgb.predict(X)
                lgbm_pred = lgbm.predict(X)
                ensemble_pred = (probs >= 0.5).astype(int)

                rf_acc = round(accuracy_score(y_true, rf_pred) * 100, 2)
                xgb_acc = round(accuracy_score(y_true, xgb_pred) * 100, 2)
                lgbm_acc = round(accuracy_score(y_true, lgbm_pred) * 100, 2)
                ensemble_acc = round(accuracy_score(y_true, ensemble_pred) * 100, 2)

                rf_prec = round(precision_score(y_true, rf_pred) * 100, 2)
                xgb_prec = round(precision_score(y_true, xgb_pred) * 100, 2)
                lgbm_prec = round(precision_score(y_true, lgbm_pred) * 100, 2)
                ensemble_prec = round(precision_score(y_true, ensemble_pred) * 100, 2)

                rf_rec = round(recall_score(y_true, rf_pred) * 100, 2)
                xgb_rec = round(recall_score(y_true, xgb_pred) * 100, 2)
                lgbm_rec = round(recall_score(y_true, lgbm_pred) * 100, 2)
                ensemble_rec = round(recall_score(y_true, ensemble_pred) * 100, 2)

                rf_f1 = round(f1_score(y_true, rf_pred) * 100, 2)
                xgb_f1 = round(f1_score(y_true, xgb_pred) * 100, 2)
                lgbm_f1 = round(f1_score(y_true, lgbm_pred) * 100, 2)
                ensemble_f1 = round(f1_score(y_true, ensemble_pred) * 100, 2)

                tn, fp, fn, tp = confusion_matrix(y_true, ensemble_pred).ravel()

            analysis_data = {
                "results": results,
                "safe_count": safe_count,
                "danger_count": danger_count,
                "high_count": high_count,
                "moderate_count": moderate_count,

                "rf_acc": rf_acc,
                "xgb_acc": xgb_acc,
                "lgbm_acc": lgbm_acc,
                "ensemble_acc": ensemble_acc,

                "rf_prec": rf_prec,
                "xgb_prec": xgb_prec,
                "lgbm_prec": lgbm_prec,
                "ensemble_prec": ensemble_prec,

                "rf_rec": rf_rec,
                "xgb_rec": xgb_rec,
                "lgbm_rec": lgbm_rec,
                "ensemble_rec": ensemble_rec,

                "rf_f1": rf_f1,
                "xgb_f1": xgb_f1,
                "lgbm_f1": lgbm_f1,
                "ensemble_f1": ensemble_f1,

                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp
            }

            return redirect(url_for("risk"))

    return render_template("index.html")


# ==============================
# ROUTES
# ==============================
@app.route("/risk")
def risk():
    return render_template("risk.html", **analysis_data)


@app.route("/performance")
def performance():
    return render_template("performance.html", **analysis_data)


@app.route("/patients")
def patients():
    return render_template("patients.html", **analysis_data)


@app.route("/patient/<patient_id>")
def patient_detail(patient_id):
    global analysis_data

    patient = next(
        (p for p in analysis_data["results"] if p["patient_id"] == patient_id),
        None
    )

    if patient is None:
        return "Patient Not Found", 404

    return render_template("patient_detail.html", patient=patient)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)