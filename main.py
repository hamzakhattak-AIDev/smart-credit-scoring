"""
main.py — Smart Credit Scoring and Loan Advisory System
SZABIST BS(AI)-5A | Machine Learning Project

Authors:
  Muhammad Hamza  (23108311) — Core ML Engine
  Awais Hamayoun  (23108397) — Data Processing & Feature Engineering
  Mahnoor Qasim   (23108308) — Utilities & Helpers
  Eshal Fatima    (23108399) — CLI Interface
  Amna Aslam      (23108201) — Testing, Evaluation & Visualization
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import joblib
from data.preprocessor      import generate_dataset, preprocess, split_data, preprocess_single
from models.credit_model    import (train_all_models, evaluate_all_models, get_best_model,
                                    predict_applicant, save_models, compute_credit_score)
from utils.helpers          import print_banner, save_results_json, get_timestamp, ensure_dir
from ui.interface           import (prompt_applicant_data, display_prediction_result,
                                    display_model_comparison, show_menu)
from tests.evaluation_report import generate_full_report

_trained_models  = {}
_eval_results    = {}
_best_model_name = ""
_scaler          = None
SCALER_PATH      = os.path.join("outputs", "saved_models", "scaler.pkl")


def run_training():
    global _trained_models, _eval_results, _best_model_name, _scaler
    print("\n  [1/4] Generating dataset...")
    df = generate_dataset(n_samples=2000)
    print(f"        {df.shape[0]} samples | Approval rate: {df['approved'].mean():.1%}")
    print("  [2/4] Preprocessing & feature engineering...")
    X, y, _scaler = preprocess(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print("  [3/4] Training 4 models...")
    _trained_models = train_all_models(X_train, y_train)
    print("  [4/4] Evaluating...")
    _eval_results    = evaluate_all_models(_trained_models, X_test, y_test, X, y)
    _best_model_name = get_best_model(_eval_results)
    ensure_dir(os.path.join("outputs", "saved_models"))
    save_models(_trained_models)
    joblib.dump(_scaler, SCALER_PATH)
    scores = [compute_credit_score(_trained_models[_best_model_name], X_test[i:i+1])
              for i in range(len(X_test))]
    generate_full_report(_trained_models, _eval_results, _best_model_name, X_test, y_test, scores)
    display_model_comparison(_eval_results, _best_model_name)
    print(f"  ✅ Done. Best model: {_best_model_name}")


def run_prediction():
    global _trained_models, _scaler, _best_model_name
    if not _trained_models:
        try:
            from models.credit_model import load_model
            for n in ["Logistic Regression","K-Nearest Neighbors","Naive Bayes","Random Forest"]:
                _trained_models[n] = load_model(n)
            _scaler = joblib.load(SCALER_PATH)
            _best_model_name = "Random Forest"
            print("\n  ✔ Models loaded from disk.")
        except FileNotFoundError:
            print("\n  ⚠  No models found. Please train first (Option 1)."); return
    applicant = prompt_applicant_data()
    X_sample  = preprocess_single(applicant, _scaler)
    result    = predict_applicant(_trained_models[_best_model_name], X_sample)
    display_prediction_result(result, applicant)
    out = os.path.join("outputs", "predictions", f"result_{get_timestamp()}.json")
    ensure_dir(os.path.join("outputs", "predictions"))
    save_results_json({"applicant": applicant, "result": result}, out)
    print(f"  Report saved → {out}\n")


def main():
    print_banner()
    for d in ["outputs/plots","outputs/saved_models","outputs/predictions"]:
        ensure_dir(d)
    while True:
        c = show_menu()
        if   c == "1": run_training()
        elif c == "2": run_prediction()
        elif c == "3":
            if _eval_results: display_model_comparison(_eval_results, _best_model_name)
            else: print("\n  ⚠  Train models first (Option 1).")
        elif c == "4": print("\n  Goodbye!\n"); break
        else: print("\n  ⚠  Select 1–4.")


if __name__ == "__main__":
    main()
