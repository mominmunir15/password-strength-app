# Password Strength Classifier

A machine learning web app that predicts whether a password is **weak**, **medium** or **strong**.

- **Model:** Decision Tree (scikit-learn), trained on 669,274 cleaned passwords
- **Backend:** Python Flask (`app.py`), with an alternative FastAPI version (`app_fastapi.py`)
- **Frontend:** HTML, CSS and JavaScript (`templates/`, `static/`)

## How it works

```
User types password  ->  Frontend (script.js)  --POST /predict-->  Backend (app.py)
                                                                      |
                                              extract_features()  (features.py)
                                                                      |
                                              Decision Tree model (model/*.joblib)
                                                                      |
Frontend shows result  <--------------- JSON {label, confidence, counts} ---+
```

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Flask backend: serves the page and the `/predict` API (port 5000) |
| `app_fastapi.py` | Same backend written with FastAPI (port 8000, API docs at `/docs`) |
| `features.py` | Feature extraction (lowercase, uppercase, numerical, special and more) |
| `train_model.py` | Cleans `data.csv`, trains and tests the model, saves it |
| `templates/index.html` | Web page (frontend) |
| `static/style.css`, `static/script.js` | Page design and frontend logic |
| `model/password_strength_model.joblib` | Trained model |
| `notebook/password_strength_pipeline.ipynb` | Full analysis: cleaning, features, model comparison, testing |
| `run_web_app_colab.ipynb` | Runs the web app inside Google Colab |

## Run on your computer

```bash
pip install -r requirements.txt
python app.py
```
Then open **http://localhost:5000** in your browser.

FastAPI version:
```bash
uvicorn app_fastapi:app --port 8000
```
Then open **http://localhost:8000** (website) or **http://localhost:8000/docs** (interactive API documentation).

To retrain the model from the original dataset:
```bash
python train_model.py path/to/data.csv
```

## Run in Google Colab
Upload this project (as `password-strength-app.zip`) to your Drive folder and open `run_web_app_colab.ipynb`, then run all cells and click the link it prints.

## Data cleaning summary

| Step | Rows removed | Reason |
|---|---|---|
| Malformed rows | 239 | contained e-mail/IP fields instead of `password,strength` |
| NaN entries | 1 | empty password |
| Garbage values | 366 | control characters / broken encoding (e.g. `ca±amo`) |
| Duplicates / conflicting labels | 0 | none found |
| **Final clean rows** | **669,274** | |

## Features

| Feature | Formula |
|---|---|
| Lowercase | number of characters in a-z |
| Uppercase | number of characters in A-Z |
| Numerical | number of characters in 0-9 |
| Special | length - lowercase - uppercase - numerical |
| Plus | length, ratios, character-class count, unique characters, entropy, longest repeat, sequential pairs |

## Results

| Model | 5-fold CV macro F1 |
|---|---|
| Decision Tree (selected) | 1.0000 |
| Random Forest | 1.0000 |
| XGBoost | 1.0000 |
| Logistic Regression | 0.9996 |

Test set (133,855 passwords): **100% accuracy**.

**Important finding:** the dataset's labels follow a password-length rule (7 characters or fewer = weak, 8-13 = medium, 14 or more = strong). The model learns this rule exactly, so it reproduces the dataset's labelling rather than judging real-world password security.
