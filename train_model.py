"""Train the password strength model from data.csv and save it to model/.

Usage:  python train_model.py path/to/data.csv

This is the short script version of notebook/password_strength_pipeline.ipynb
(the notebook has the full analysis, charts and model comparison).
"""
import csv
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from features import FEATURES, extract_features

RANDOM_STATE = 42


def load_and_clean(path):
    # 1. Robust loading - keep only rows that are exactly "password,strength"
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if len(r) == 2]
    df = pd.DataFrame(rows, columns=header)

    # 2. NaN / empty values and invalid labels
    df["password"] = df["password"].replace("", np.nan)
    df["strength"] = pd.to_numeric(df["strength"], errors="coerce")
    df = df.dropna(subset=["password", "strength"])
    df = df[df["strength"].isin([0, 1, 2])]
    df["strength"] = df["strength"].astype(int)

    # 3. Garbage values - keep only printable ASCII (codes 32-126)
    df = df[df["password"].str.match(r"^[\x20-\x7E]+$")]
    df = df[df["password"].str.strip() != ""]

    # 4. Duplicates and conflicting labels
    df = df.drop_duplicates()
    df = df[~df["password"].duplicated(keep=False)]
    return df.reset_index(drop=True)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data.csv"
    df = load_and_clean(path)
    print(f"Clean rows: {len(df):,}")

    X = pd.DataFrame([extract_features(p) for p in df["password"]])[FEATURES]
    y = df["strength"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    model = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.5f}")
    print(f"Test macro F1: {f1_score(y_test, y_pred, average='macro'):.5f}")
    print(classification_report(y_test, y_pred, target_names=["weak", "medium", "strong"], digits=4))

    os.makedirs("model", exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "labels": {0: "weak", 1: "medium", 2: "strong"}},
                "model/password_strength_model.joblib")
    print("Saved model/password_strength_model.joblib")


if __name__ == "__main__":
    main()
