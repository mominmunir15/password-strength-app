"""Backend - FastAPI version of the Password Strength Classifier.

Same job as app.py (Flask), written with FastAPI instead.
The frontend, model and features.py are shared - only this file changes.

Run:   uvicorn app_fastapi:app --port 8000
Open:  http://127.0.0.1:8000        (website)
       http://127.0.0.1:8000/docs   (automatic API documentation)
"""
import os
import re

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from features import FEATURES, extract_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model", "password_strength_model.joblib"))

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
LABELS = bundle.get("labels", {0: "weak", 1: "medium", 2: "strong"})

PRINTABLE_ASCII = re.compile(r"^[\x20-\x7E]+$")   # same garbage rule as the cleaning step
MAX_LEN = 256

app = FastAPI(title="Password Strength Classifier API",
              description="Predicts whether a password is weak, medium or strong.")

# Serve style.css and script.js from the static/ folder
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


class PasswordIn(BaseModel):
    """Shape of the data the frontend sends: {"password": "..."}"""
    password: str = ""


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(BASE_DIR, "templates", "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "model": type(model).__name__, "features": len(FEATURES)}


@app.post("/predict")
def predict(data: PasswordIn):
    password = data.password

    # --- input validation (same rules we used to clean the training data) ---
    if password == "":
        return JSONResponse({"error": "Please enter a password."}, status_code=400)
    if len(password) > MAX_LEN:
        return JSONResponse({"error": f"Password is too long (max {MAX_LEN} characters)."}, status_code=400)
    if not PRINTABLE_ASCII.match(password):
        return JSONResponse({"error": "Only standard keyboard characters are supported "
                                      "(letters, digits, symbols and space)."}, status_code=400)

    # --- feature extraction -> model -> answer ---
    feats = extract_features(password)
    X = pd.DataFrame([feats])[FEATURES]
    proba = model.predict_proba(X)[0]
    label_id = int(proba.argmax())

    return {
        "strength": label_id,
        "label": LABELS[label_id],
        "confidence": round(float(proba[label_id]), 4),
        "probabilities": {LABELS[int(c)]: round(float(p), 4) for c, p in zip(model.classes_, proba)},
        "counts": {
            "length": feats["length"],
            "lowercase": feats["n_lower"],
            "uppercase": feats["n_upper"],
            "numerical": feats["n_digit"],
            "special": feats["n_special"],
        },
    }
