"""
models/credit_model.py
Author: Muhammad Hamza (23108311)
Role: Core ML Engine
"""

import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "saved_models")


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes":         GaussianNB(),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42,
                                                      max_depth=10, min_samples_split=5),
    }


def train_all_models(X_train, y_train) -> dict:
    trained = {}
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    return {
        "accuracy":         round(accuracy_score(y_test, y_pred), 4),
        "precision":        round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":           round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score":         round(f1_score(y_test, y_pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def cross_validate_model(model, X, y, cv=5) -> dict:
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
    return {"cv_mean": round(scores.mean(), 4), "cv_std": round(scores.std(), 4),
            "cv_scores": [round(s, 4) for s in scores]}


def evaluate_all_models(trained_models, X_test, y_test, X_full, y_full) -> dict:
    return {name: {**evaluate_model(m, X_test, y_test),
                   **cross_validate_model(m, X_full, y_full)}
            for name, m in trained_models.items()}


def get_best_model(results: dict) -> str:
    return max(results, key=lambda k: results[k]["f1_score"])


def compute_credit_score(model, X_sample) -> int:
    prob = model.predict_proba(X_sample)[0][1] if hasattr(model, "predict_proba") else float(model.predict(X_sample)[0])
    return max(0, min(1000, int(300 + (prob ** 0.7) * 650)))


def classify_risk(credit_score: int) -> str:
    if credit_score >= 750: return "Low"
    if credit_score >= 500: return "Medium"
    return "High"


def compute_default_probability(model, X_sample) -> float:
    prob = model.predict_proba(X_sample)[0][0] if hasattr(model, "predict_proba") else 1.0 - float(model.predict(X_sample)[0])
    return round(prob * 100, 2)


def predict_applicant(model, X_sample) -> dict:
    decision     = "Approved" if model.predict(X_sample)[0] == 1 else "Rejected"
    credit_score = compute_credit_score(model, X_sample)
    return {
        "loan_decision":       decision,
        "credit_score":        credit_score,
        "risk_level":          classify_risk(credit_score),
        "default_probability": compute_default_probability(model, X_sample),
    }


def save_models(trained_models: dict):
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, model in trained_models.items():
        joblib.dump(model, os.path.join(MODEL_DIR, name.replace(" ", "_").lower() + ".pkl"))


def load_model(name: str):
    path = os.path.join(MODEL_DIR, name.replace(" ", "_").lower() + ".pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)
