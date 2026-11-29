"""Backend - Flask server for the Password Strength Classifier.

Routes
  GET  /          -> serves the web page (frontend)
  POST /predict   -> receives {"password": "..."} and returns the model's prediction as JSON
  GET  /health    -> quick check that the server and model are loaded
"""
import os
import re

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import FEATURES, extract_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model", "password_strength_model.joblib"))

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
LABELS = bundle.get("labels", {0: "weak", 1: "medium", 2: "strong"})

PRINTABLE_ASCII = re.compile(r"^[\x20-\x7E]+$")   # same garbage rule as the cleaning step
MAX_LEN = 256

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", model=type(model).__name__, features=len(FEATURES))


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    password = data.get("password", "")

    # --- input validation (same rules we used to clean the training data) ---
    if not isinstance(password, str) or password == "":
        return jsonify(error="Please enter a password."), 400
    if len(password) > MAX_LEN:
        return jsonify(error=f"Password is too long (max {MAX_LEN} characters)."), 400
    if not PRINTABLE_ASCII.match(password):
        return jsonify(error="Only standard keyboard characters are supported "
                             "(letters, digits, symbols and space)."), 400

    # --- feature extraction -> model -> answer ---
    feats = extract_features(password)
    X = pd.DataFrame([feats])[FEATURES]
    proba = model.predict_proba(X)[0]
    label_id = int(proba.argmax())

    return jsonify(
        strength=label_id,
        label=LABELS[label_id],
        confidence=round(float(proba[label_id]), 4),
        probabilities={LABELS[int(c)]: round(float(p), 4) for c, p in zip(model.classes_, proba)},
        counts={
            "length": feats["length"],
            "lowercase": feats["n_lower"],
            "uppercase": feats["n_upper"],
            "numerical": feats["n_digit"],
            "special": feats["n_special"],
        },
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
