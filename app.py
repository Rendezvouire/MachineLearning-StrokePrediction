import json
import math
import os

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# ---------- 1. Muat metadata & kedua model (sekali saat server start) ----------
with open(os.path.join(MODEL_DIR, "metadata.json"), encoding="utf-8") as f:
    META = json.load(f)

FEATURES = META["features"]                  # urutan kolom PERSIS seperti di Colab
CAT_OPTIONS = META["categorical_options"]    # nilai asli, mis. "Male", "Private"
NUM_RANGES = META["numeric_ranges"]          # rentang data latih (untuk peringatan)

MODELS = {}
for key, info in META["models"].items():
    MODELS[key] = {
        "name": info["name"],
        "threshold": float(info["threshold"]),
        "pipeline": joblib.load(os.path.join(MODEL_DIR, info["file"])),
    }

# Batas masuk akal (di luar ini -> ditolak)
HARD_LIMITS = {
    "age": (0, 120),
    "avg_glucose_level": (40, 400),
    "bmi": (10, 100),
}
LABELS = {
    "gender": "Gender", "age": "Age", "hypertension": "Hypertension",
    "heart_disease": "Heart disease", "ever_married": "Ever married",
    "work_type": "Work type", "Residence_type": "Residence type",
    "avg_glucose_level": "Average glucose level", "bmi": "BMI",
    "smoking_status": "Smoking status",
}

app = Flask(__name__)

# ---------- 2. Validasi di server ----------
def parse_number(form, name, required=True):
    """Kembalikan (nilai, pesan_error). bmi boleh kosong -> None (diimputasi pipeline)."""
    raw = (form.get(name) or "").strip().replace(",", ".")
    if raw == "":
        return (None, None) if not required else (None, f"{LABELS[name]} is required to fill.")
    try:
        val = float(raw)
    except ValueError:
        return None, f"{LABELS[name]} needs to be in numbers (received: '{raw}')."
    if math.isnan(val) or math.isinf(val):
        return None, f"{LABELS[name]} is not valid."
    lo, hi = HARD_LIMITS[name]
    if not lo <= val <= hi:
        return None, f"{LABELS[name]} must be between {lo} and {hi} (received: {val:g})."
    return val, None

def validate(form):
    data, errors, warnings = {}, [], []

    # kategorikal: harus salah satu nilai asli dari data latih
    for col, options in CAT_OPTIONS.items():
        val = (form.get(col) or "").strip()
        if val not in options:
            errors.append(f"{LABELS[col]} must be one of these ({options}) (received: '{val}').")
        data[col] = val

    # biner 0/1
    for col in ["hypertension", "heart_disease"]:
        val = (form.get(col) or "").strip()
        if val not in ("0", "1"):
            errors.append(f"{LABELS[col]} must be 0 (no) atau 1 (yes).")
            data[col] = None
        else:
            data[col] = int(val)

    # numerik
    for col, required in [("age", True), ("avg_glucose_level", True), ("bmi", False)]:
        val, err = parse_number(form, col, required)
        if err:
            errors.append(err)
        data[col] = val
        rng = NUM_RANGES.get(col)
        if val is not None and rng and not rng["min"] <= val <= rng["max"]:
            warnings.append(f"{LABELS[col]} {val:g} outside the training data threshold."
                            f"({rng['min']}–{rng['max']}); prediction is not reliable.")
    if data.get("bmi") is None and not errors:
        warnings.append("BMI is empty: automaticly fills by pipeline.")

    # pilihan model
    model_key = (form.get("model") or "").strip()
    if model_key not in MODELS:
        errors.append(f"Model has to be one of these ({list(MODELS)}).")

    return data, model_key, errors, warnings

def predict(model_key, data):
    """Bangun DataFrame 1 baris dengan urutan kolom = FEATURES, lalu prediksi."""
    row = pd.DataFrame([[data[c] for c in FEATURES]], columns=FEATURES)
    row["bmi"] = row["bmi"].astype(float)          # None -> NaN untuk imputer
    m = MODELS[model_key]
    proba = float(m["pipeline"].predict_proba(row)[0, 1])
    return {
        "model_key": model_key,
        "model_name": m["name"],
        "proba": proba,
        "threshold": m["threshold"],
        "decision": "AT RISK OF STROKE" if proba >= m["threshold"] else "RISK FREE",
        "positive": proba >= m["threshold"],
    }

# ---------- 3. Route ----------
def render(**kw):
    return render_template("index.html", cat=CAT_OPTIONS, models=MODELS,
                           chosen=META.get("chosen_model"), labels=LABELS, **kw)

@app.route("/", methods=["GET"])
def index():
    return render(form={}, result=None, errors=[], warnings=[])

@app.route("/predict", methods=["POST"])
def predict_route():
    data, model_key, errors, warnings = validate(request.form)
    if errors:
        return render(form=request.form, result=None, errors=errors, warnings=[]), 400
    try:
        result = predict(model_key, data)
    except Exception as e:  # jaga agar server tidak mati
        return render(form=request.form, result=None,
                      errors=[f"An error occured during prediction: {e}"], warnings=[]), 500
    return render(form=request.form, result=result, errors=[], warnings=warnings)

@app.route("/uji-konsistensi", methods=["GET"])
def uji_konsistensi():
    """Bandingkan peluang dari app dengan peluang Colab untuk 5 baris di metadata.json."""
    rows = []
    for i, t in enumerate(META["test_rows"], 1):
        out = {"no": i, "input": t["input"], "stroke_asli": t["stroke_asli"]}
        for k in MODELS:
            app_p = predict(k, t["input"])["proba"]
            colab_p = t[f"proba_{k}"]
            out[k] = {"colab": colab_p, "app": round(app_p, 6),
                      "cocok": abs(app_p - colab_p) < 1e-6}
        rows.append(out)
    return render_template("consistency.html", rows=rows, models=MODELS)

@app.errorhandler(404)
def not_found(e):
    return render(form={}, result=None, errors=["Page not found."], warnings=[]), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return render(form={}, result=None,
                  errors=["Methods is not allowed. Use the form in this page."], warnings=[]), 405

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)