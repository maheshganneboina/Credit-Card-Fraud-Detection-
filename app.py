# app.py — complete Flask server with text + chart-ready results
# - Robust even if XGBoost or LangChain are not installed
# - Uses models in ./models (LogisticRegression_model.pkl / RandomForest_model.pkl / XGBoost_model.pkl)
# - Form expects: features (28 comma-separated values for V1..V28), time, amount, model
# - Results page (results.html) receives numbers for Chart.js + clear business summary

from flask import Flask, request, render_template
from pathlib import Path
from importlib.util import find_spec
import os
import joblib
import numpy as np
from dotenv import load_dotenv

# ---------------------------
# Config / Optional LLM
# ---------------------------
load_dotenv()
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))         # reference only (UI note)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_AVAILABLE = False
if OPENAI_API_KEY and find_spec("langchain_openai"):
    try:
        from langchain_openai import ChatOpenAI
        LLM = ChatOpenAI(temperature=0.7, model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"))
        LLM_AVAILABLE = True
    except Exception:
        LLM_AVAILABLE = False

app = Flask(__name__)

# ---------------------------
# Load artifacts
# ---------------------------
MODEL_DIR = Path("models")
def maybe_load(path: Path):
    return joblib.load(path) if path.exists() else None

SCALER_PATH = MODEL_DIR / "scaler.pkl"
LOGREG_PATH = MODEL_DIR / "LogisticRegression_model.pkl"
RF_PATH     = MODEL_DIR / "RandomForest_model.pkl"
XGB_PATH    = MODEL_DIR / "XGBoost_model.pkl"

scaler       = maybe_load(SCALER_PATH)
logreg_model = maybe_load(LOGREG_PATH)
rf_model     = maybe_load(RF_PATH)
xgb_model    = None
if XGB_PATH.exists() and find_spec("xgboost"):
    try:
        xgb_model = joblib.load(XGB_PATH)
    except Exception:
        xgb_model = None

# ---------------------------
# Helpers
# ---------------------------
EXPECTED_ORDER = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]  # 30 features

def risk_category(prob: float) -> str:
    if prob < 0.10: return "Low"
    if prob < 0.50: return "Medium"
    return "High"

def parse_input(features_csv: str, time_str: str, amount_str: str) -> np.ndarray:
    """
    features_csv: comma-separated V1..V28 (exactly 28 values)
    Returns shape (1, 30) in order [Time, V1..V28, Amount]
    """
    try:
        v_list = [float(x.strip()) for x in features_csv.split(",") if x.strip() != ""]
    except Exception:
        raise ValueError("Could not parse 'Features'. Provide 28 comma-separated numbers for V1..V28.")

    if len(v_list) != 28:
        raise ValueError(f"'Features' must contain exactly 28 values (V1..V28). Got {len(v_list)}.")

    try:
        t = float(time_str); amt = float(amount_str)
    except Exception:
        raise ValueError("Time and Amount must be numeric.")

    full = [t] + v_list + [amt]
    return np.array(full, dtype=float).reshape(1, -1)

def choose_model(choice: str):
    """
    Returns (model, model_name, prefers_scaled)
    """
    choice = (choice or "").strip().lower()
    if "logistic" in choice and logreg_model is not None:
        return logreg_model, "Logistic Regression", True
    if "random" in choice and rf_model is not None:
        return rf_model, "Random Forest", False
    if "xgboost" in choice and xgb_model is not None:
        return xgb_model, "XGBoost", True

    # Fallbacks
    if logreg_model is not None: return logreg_model, "Logistic Regression", True
    if rf_model is not None:     return rf_model, "Random Forest", False
    if xgb_model is not None:    return xgb_model, "XGBoost", True
    raise RuntimeError("No usable model found in ./models. Place a *_model.pkl there.")

def predict_probability(model, X):
    """Return fraud probability in [0,1] for one row X."""
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X)[0][1])
    if hasattr(model, "decision_function"):
        score = float(model.decision_function(X)[0])
        return float(1.0 / (1.0 + np.exp(-score)))  # logistic
    # last resort: use class prediction as prob
    return float(model.predict(X)[0])

def explain_with_llm(features_vec: np.ndarray, pred_label: str, model_name: str) -> str:
    """Best-effort natural language explanation via LangChain/OpenAI (optional)."""
    if not LLM_AVAILABLE:
        return f"(LLM disabled) {model_name} predicted '{pred_label}' based on the supplied features."
    try:
        feat_preview = np.round(features_vec.astype(float), 4).tolist()
        prompt = (
            "You are a data assistant. Given a credit-card transaction feature vector and a model decision, "
            "explain in plain language the likely reasons. Avoid code. Keep it under 4 sentences.\n"
            f"Model: {model_name}\nPrediction: {pred_label}\nFeatures (order {EXPECTED_ORDER}): {feat_preview}"
        )
        resp = LLM.invoke(prompt)
        return getattr(resp, "content", str(resp))
    except Exception:
        return f"(LLM error suppressed) {model_name} predicted '{pred_label}'."

# ---------------------------
# Routes
# ---------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")  # pretty form page

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features_csv = request.form.get("features", "")
        time_str     = request.form.get("time", "")
        amount_str   = request.form.get("amount", "")
        model_choice = request.form.get("model", "Logistic Regression")

        X_full = parse_input(features_csv, time_str, amount_str)  # shape (1,30)
        model, model_name, prefers_scaled = choose_model(model_choice)

        # Scale when model expects scaled inputs (e.g., Logistic Regression)
        X_in = X_full
        if scaler is not None and prefers_scaled:
            try:
                X_in = scaler.transform(X_full)
            except Exception:
                X_in = X_full  # graceful fallback

        prob = predict_probability(model, X_in)         # fraud probability
        pred = int(model.predict(X_in)[0])              # class 0/1
        label = "Fraud" if pred == 1 else "Not Fraud"
        category = risk_category(prob)

        # Business-friendly action text
        if category == "High":
            action_text = "Block & step-up verification (OTP/3DS) and send to manual review immediately."
        elif category == "Medium":
            action_text = "Queue for manual review; allow after a secondary check for low-risk amounts."
        else:
            action_text = "Auto-approve; optionally sample 1–2% for QA."

        # Optional natural-language explanation
        explanation = explain_with_llm(X_full[0], label, model_name)

        # Human-readable line (kept for accessibility/search)
        msg = f"Model: {model_name} | Prediction: {label} | Probability: {prob:.4f} | Risk: {category}"

        # Render results page with numbers for Chart.js
        return render_template(
            "results.html",
            prediction_text=msg,
            explanation_text=explanation,
            prob=prob,
            label=label,
            category=category,
            model_name=model_name,
            threshold=THRESHOLD,
            action_text=action_text,
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {e}",
            explanation_text=""
        ), 400

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
