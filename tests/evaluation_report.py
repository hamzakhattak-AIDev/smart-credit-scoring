"""
tests/evaluation_report.py
Author: Amna Aslam (23108201)
Role: Testing, Evaluation Reporting, Visualization
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")


def _out(name): 
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR, name)


def plot_confusion_matrix(model, model_name, X_test, y_test):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test,
        display_labels=["Rejected", "Approved"], cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, weight="bold")
    fig.tight_layout()
    fname = _out(f"cm_{model_name.replace(' ','_').lower()}.png")
    fig.savefig(fname, dpi=120); plt.close(fig)
    return fname


def plot_model_comparison(eval_results, best_model):
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    labels  = list(eval_results.keys())
    x, w    = np.arange(len(labels)), 0.18
    colors  = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [eval_results[m][metric] for m in labels]
        bars = ax.bar(x + i*w, vals, w, label=metric.replace("_"," ").title(),
                      color=color, alpha=0.85, edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x()+b.get_width()/2, h+0.005, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x + w*1.5)
    ax.set_xticklabels([f"{l}\n★" if l == best_model else l for l in labels], fontsize=9)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison", fontsize=13, weight="bold")
    ax.legend(loc="upper right", fontsize=9); ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fname = _out("model_comparison.png")
    fig.savefig(fname, dpi=120); plt.close(fig)
    return fname


def plot_credit_score_distribution(scores):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores, bins=30, color="#1565C0", alpha=0.75, edgecolor="white")
    ax.axvline(500, color="#E53935", linestyle="--", linewidth=1.5)
    ax.axvline(750, color="#FFA726", linestyle="--", linewidth=1.5)
    ax.legend(handles=[mpatches.Patch(color="#E53935", label="High Risk (<500)"),
                        mpatches.Patch(color="#FFA726", label="Medium Risk (500–749)"),
                        mpatches.Patch(color="#43A047", label="Low Risk (≥750)")], fontsize=9)
    ax.set_xlabel("Credit Score", fontsize=11); ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Credit Score Distribution — Test Set", fontsize=13, weight="bold")
    fig.tight_layout()
    fname = _out("credit_score_distribution.png")
    fig.savefig(fname, dpi=120); plt.close(fig)
    return fname


FEATURE_NAMES = ["Age","Income","Loan Amount","Credit History","Employment Status",
                  "Prev. Loans","Dependents","Debt-to-Income","Loan-to-Income",
                  "Credit Exp. Score","Financial Burden"]

def plot_feature_importance(rf_model):
    imp  = rf_model.feature_importances_
    idx  = np.argsort(imp)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([FEATURE_NAMES[i] for i in idx][::-1], imp[idx][::-1],
            color="#1976D2", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title("Random Forest — Feature Importance", fontsize=13, weight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fname = _out("feature_importance.png")
    fig.savefig(fname, dpi=120); plt.close(fig)
    return fname


def plot_cv_scores(eval_results):
    colors = ["#2196F3","#4CAF50","#FF9800","#E91E63"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, m) in enumerate(eval_results.items()):
        ax.plot(range(1, len(m["cv_scores"])+1), m["cv_scores"],
                marker="o", label=name, color=colors[i], linewidth=2)
    ax.set_xticks(range(1,6)); ax.set_xticklabels([f"Fold {i}" for i in range(1,6)])
    ax.set_ylabel("F1 Score", fontsize=11); ax.set_ylim(0, 1.05)
    ax.set_title("5-Fold Cross-Validation F1 Scores", fontsize=13, weight="bold")
    ax.legend(fontsize=9); ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    fname = _out("cv_scores.png")
    fig.savefig(fname, dpi=120); plt.close(fig)
    return fname


def generate_full_report(trained_models, eval_results, best_model, X_test, y_test, credit_scores):
    print("\n  Generating evaluation plots...")
    saved = []
    for name, model in trained_models.items():
        f = plot_confusion_matrix(model, name, X_test, y_test)
        saved.append(f); print(f"    ✔ {os.path.basename(f)}")
    for fn, args in [(plot_model_comparison, (eval_results, best_model)),
                     (plot_credit_score_distribution, (credit_scores,)),
                     (plot_cv_scores, (eval_results,))]:
        f = fn(*args); saved.append(f); print(f"    ✔ {os.path.basename(f)}")
    if "Random Forest" in trained_models:
        f = plot_feature_importance(trained_models["Random Forest"])
        saved.append(f); print(f"    ✔ {os.path.basename(f)}")
    print(f"  All plots saved → outputs/plots/")
    return saved
