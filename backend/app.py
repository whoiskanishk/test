# backend/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

import os, json, tempfile, subprocess, uuid

RAPIDMINER = r"C:\Program Files\RapidMiner\RapidMiner Studio\scripts\rapidminer-batch.bat"  # Windows
# RAPIDMINER = "/opt/rapidminer/rapidminer-batch"  # Linux example
RMP = r"C:\rm\processes\malware_train_score.rmp"  # your .rmp process path
STORE = r"C:\rm\runs"  # a working directory
os.makedirs(STORE, exist_ok=True)


app = Flask(__name__)
CORS(app)
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

STATE = {
    "raw": None, "X": None, "y": None,
    "cols": None, "selected_cols": None,
    "scaler": None, "run": None, "fi": None
}

@app.post("/upload")
def upload():
    """
    Accepts:
      - multipart/form-data: file=<csv>, [label_col], [delimiter], [encoding]
      - application/json: {"csv_path":"...", "label_col":"...", "delimiter":",", "encoding":"utf-8"}
    Auto-detects label column if not provided. Returns helpful errors instead of 400.
    """
    import io, os
    from werkzeug.datastructures import FileStorage

    # --- read inputs (file upload or path) ---
    label_col = (request.form.get("label_col")
                 or (request.json.get("label_col") if request.is_json else None))
    delimiter = (request.form.get("delimiter")
                 or (request.json.get("delimiter") if request.is_json else ",")) or ","
    encoding = (request.form.get("encoding")
                or (request.json.get("encoding") if request.is_json else "utf-8")) or "utf-8"

    csv_bytes = None
    if "file" in request.files and isinstance(request.files["file"], FileStorage):
        csv_bytes = request.files["file"].read()
    elif request.is_json and "csv_path" in request.json:
        path = request.json["csv_path"]
        if not os.path.exists(path):
            return jsonify({"error": "csv_path not found", "csv_path": path}), 422
        with open(path, "rb") as fh:
            csv_bytes = fh.read()
    else:
        return jsonify({"error": "no CSV provided",
                        "hint": "POST form-data with key 'file' OR JSON {csv_path: ...}"}), 422
    file = request.files["file"]
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(save_path)
    # --- read CSV into DataFrame ---
    import pandas as pd
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes), sep=delimiter, encoding=encoding)
    except Exception as e:
        return jsonify({"error": "failed to read CSV", "details": str(e)}), 422

    # --- normalize column names for robust matching ---
    original_cols = df.columns.tolist()
    lower_map = {c.lower(): c for c in original_cols}

    # auto-detect label column if not provided
    candidates = ["label", "class", "target", "malware", "y"]
    if label_col:
        key = label_col.lower()
        if key not in lower_map:
            return jsonify({
                "error": "label column not found",
                "label_requested": label_col,
                "available_columns": original_cols
            }), 422
        label_name = lower_map[key]
    else:
        label_name = None
        for c in candidates:
            if c in lower_map:
                label_name = lower_map[c]; break
        if label_name is None:
            # helpful error instead of 400
            return jsonify({
                "error": "no label column detected",
                "hint": "re-upload with form-data key 'label_col' (e.g., label, class, target)",
                "available_columns": original_cols
            }), 422

    # ensure label is last (optional) and store state
    # remap to 'label' internally for consistency
    if label_name != "label":
        df = df.rename(columns={label_name: "label"})

    # basic validation: label must be categorical/binary convertible
    if df["label"].isna().all():
        return jsonify({"error": "label column contains only missing values"}), 422

    # persist in memory state
    STATE["raw"] = df
    STATE["X"] = None
    STATE["y"] = None
    STATE["cols"] = None
    STATE["selected_cols"] = None
    STATE["scaler"] = None
    STATE["run"] = None
    STATE["fi"] = None

    return jsonify({
        "message": f"Loaded CSV: {df.shape[0]} rows, {df.shape[1]} cols.",
        "label_column": "label",
        "original_label_name": label_name,
        "columns": original_cols[:50]  # preview
    })


@app.post("/preprocess")
def preprocess():
    df = STATE["raw"]
    if df is None: return jsonify({"error":"upload first"}), 400

    y = df['label'].astype('category').cat.codes # malware/benign → 1/0
    X = df.drop(columns=['label'])

    # numeric only
    X = X.select_dtypes(include=[np.number])

    # impute + scale
    imp = SimpleImputer(strategy='constant', fill_value=0)
    X = imp.fit_transform(X)
    scaler = StandardScaler(with_mean=True, with_std=True)
    X = scaler.fit_transform(X)

    # remove near-constant columns
    variances = X.var(axis=0)
    keep_idx = variances > 1e-8
    X = X[:, keep_idx]

    STATE["X"] = X
    STATE["y"] = y.values
    STATE["cols"] = df.drop(columns=['label']).select_dtypes(include=[np.number]).columns[keep_idx].tolist()
    STATE["scaler"] = scaler
    return jsonify({"message":"Preprocessing complete","features":len(STATE['cols'])})

@app.post("/select_features")
def select_features():
    k = int(request.json.get('k', 20))
    X, y, cols = STATE["X"], STATE["y"], STATE["cols"]
    if X is None: return jsonify({"error":"preprocess first"}), 400
    mi = mutual_info_classif(X, y, random_state=42)
    idx = np.argsort(mi)[::-1][:min(k, X.shape[1])]
    STATE["selected_cols"] = [cols[i] for i in idx]
    return jsonify({"k": len(idx), "features": STATE["selected_cols"]})

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import numpy as np

def _train(alg='rf', cv=0):
    X, y = STATE["X"], STATE["y"]
    if X is None or y is None:
        raise RuntimeError("Call /preprocess first")

    cols = STATE["cols"]
    if STATE.get("selected_cols"):
        mask = np.array([c in STATE["selected_cols"] for c in cols])
        X = X[:, mask]
        cols = [c for c in cols if c in STATE["selected_cols"]]

    if alg == 'svm':
        model = SVC(C=1.0, gamma=0.01, kernel='rbf', probability=True, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)

    # TRAINING MODES
    if cv and cv > 1:
        # Cross-validated out-of-fold probabilities across the WHOLE dataset
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        prob = cross_val_predict(model, X, y, cv=skf, method='predict_proba')[:, 1]
        y_pred = (prob >= 0.5).astype(int)
        y_true = y
        fitted_model = None  # no single fitted model in CV
    else:
        # Single split so we get a fitted model for RF importances
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
        fitted_model = model.fit(Xtr, ytr)
        prob = fitted_model.predict_proba(Xte)[:, 1]  # prob for positive class
        y_pred = (prob >= 0.5).astype(int)
        y_true = yte

    # METRICS + ROC (ALWAYS)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, prob)
    fpr, tpr, _ = roc_curve(y_true, prob)

    # FEATURE IMPORTANCE (RF + cv==0 only)
    fi = None
    if alg == 'rf' and cv in (0, None) and fitted_model is not None:
        imp = fitted_model.feature_importances_
        order = np.argsort(imp)[::-1][:min(25, len(imp))]
        fi = {"names": [cols[i] for i in order], "values": [float(imp[i]) for i in order]}

    STATE["run"] = {
        "metrics": {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "auc": float(auc),
            "tpr": tpr.tolist(),      # list, not numpy array
            "fpr": fpr.tolist()       # list, not numpy array
        },
        "fi": fi
    }
    return STATE["run"]


@app.post("/train")
def train():
    payload = request.get_json(force=True) if request.is_json else {}
    alg = (payload.get("algorithm") or request.form.get("algorithm") or "rf").lower()
    cv  = int(payload.get("cv") or request.form.get("cv") or 0)

    run = _train(alg=alg, cv=cv)
    return jsonify({"run_id":"latest", "metrics": run["metrics"]})


@app.get("/evaluate")
def evaluate():
    run = STATE.get("run")
    if not run or "metrics" not in run:
        return jsonify({"error": "train first"}), 400

    def as_num(x):
        try: return float(x)
        except Exception: return 0.0

    def as_list(x):
        if x is None: return []
        try: return [float(v) for v in list(x)]
        except Exception: return []

    m_in = run["metrics"]
    m = {
        "accuracy":  as_num(m_in.get("accuracy")),
        "precision": as_num(m_in.get("precision")),
        "recall":    as_num(m_in.get("recall")),
        "f1":        as_num(m_in.get("f1")),
        "auc":       as_num(m_in.get("auc")),
        "tpr":       as_list(m_in.get("tpr")),
        "fpr":       as_list(m_in.get("fpr")),
    }

    fi_in = run.get("fi")
    if isinstance(fi_in, dict):
        fi = {"names": list(fi_in.get("names", [])),
              "values": [as_num(v) for v in fi_in.get("values", [])]}
    else:
        fi = None

    return jsonify({"metrics": m, "feature_importance": fi})


    
if __name__ == "__main__":
    app.run(debug=True,port=5001)
