# 🏦 Smart Credit Scoring and Loan Advisory System

> A Machine Learning-based system for intelligent loan approval prediction, credit scoring, risk classification, and personalized financial recommendations.

**SZABIST Islamabad | Department of Robotics & Artificial Intelligence | BS(AI)-5A**  
**Course:** Machine Learning | **Instructor:** Mr. Annas Khalid Khan

---

## 👥 Group Members

| Name | Registration No. | Module Responsible |
|---|---|---|
| Muhammad Hamza | 23108311 | Core ML Engine (`models/credit_model.py`) |
| Awais Hamayoun | 23108397 | Data Processing & Feature Engineering (`data/preprocessor.py`) |
| Mahnoor Qasim | 23108308 | Utilities & Recommendation Engine (`utils/helpers.py`) |
| Eshal Fatima | 23108399 | CLI Interface & Display (`ui/interface.py`) |
| Amna Aslam | 23108201 | Testing, Evaluation & Visualization (`tests/evaluation_report.py`) |

---

## 📌 Project Overview

Traditional loan approval systems suffer from inconsistency, lack of transparency, and limited risk analysis. This project addresses these problems by building an intelligent system that:

- Predicts loan approval using 4 machine learning algorithms
- Generates a **credit score (0–1000)** representing financial reliability
- Classifies applicants into **Low / Medium / High** risk tiers
- Calculates **probability of loan default**
- Provides **personalized recommendations** for profile improvement
- Compares all model performances with full evaluation metrics

---

## 🗂️ Project Structure

```
smart_credit_scoring/
│
├── main.py                          # Entry point — run this
├── requirements.txt
│
├── data/
│   └── preprocessor.py             # Dataset generation, cleaning, feature engineering
│
├── models/
│   └── credit_model.py             # All 4 ML models, credit scoring, risk engine
│
├── utils/
│   └── helpers.py                  # Recommendations, formatting, file I/O
│
├── ui/
│   └── interface.py                # CLI menus, input forms, result display
│
├── tests/
│   └── evaluation_report.py        # All 8 evaluation plots + metrics
│
└── outputs/
    ├── plots/                       # Auto-generated charts (8 PNG files)
    ├── saved_models/                # Persisted .pkl model files
    └── predictions/                 # JSON prediction reports
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/smart-credit-scoring.git
cd smart-credit-scoring
```

### 2. (Optional) Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the system
```bash
python main.py
```

---

## 🚀 Usage

When you run `main.py`, a menu appears:

```
[1] Train all models & run evaluation
[2] Predict for a new applicant
[3] Show model comparison
[4] Exit
```

**Step 1:** Always press `1` first to train and evaluate all models.  
**Step 2:** Press `2` to enter a new applicant's details and get a prediction.  
**Step 3:** Press `3` to view the model comparison table.

---

## 🤖 Machine Learning Models

| Model | Purpose |
|---|---|
| **Logistic Regression** | Baseline — interpretable probability predictions |
| **K-Nearest Neighbors** | Similarity-based classification |
| **Naïve Bayes** | Fast probabilistic predictions |
| **Random Forest** | Ensemble — highest accuracy, handles non-linearity |

All models are evaluated on **Accuracy, Precision, Recall, F1-Score**, and **5-Fold Cross-Validation**.

---

## 📊 System Outputs

For every applicant, the system produces:

| Output | Example |
|---|---|
| Loan Decision | ✅ Approved / ❌ Rejected |
| Credit Score | 782 / 1000 |
| Risk Level | ✅ LOW RISK |
| Default Probability | 8.34% |
| Recommendations | Personalized improvement tips |

---

## 📈 Evaluation Plots (auto-generated in `outputs/plots/`)

- `cm_logistic_regression.png` — Confusion Matrix
- `cm_k-nearest_neighbors.png` — Confusion Matrix
- `cm_naive_bayes.png` — Confusion Matrix
- `cm_random_forest.png` — Confusion Matrix
- `model_comparison.png` — Side-by-side metric bar chart
- `credit_score_distribution.png` — Score distribution across test set
- `feature_importance.png` — Random Forest feature importances
- `cv_scores.png` — 5-fold cross-validation stability

---

## 🔬 Features Used

| Feature | Description |
|---|---|
| Age | Applicant age (22–65) |
| Income | Annual income (PKR) |
| Loan Amount | Requested loan amount |
| Credit History | Years of credit history |
| Employment Status | Employed / Unemployed |
| Previous Loan History | Number of past loans |
| Number of Dependents | Financial dependents |
| Debt-to-Income Ratio | *Engineered feature* |
| Loan-to-Income Ratio | *Engineered feature* |
| Credit Experience Score | *Engineered feature* |
| Financial Burden Index | *Engineered feature* |

---

## 📄 License

This project is submitted as an academic project for the Machine Learning course at SZABIST Islamabad. For educational use only.
