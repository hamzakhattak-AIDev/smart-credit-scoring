"""
data/preprocessor.py
Author: Awais Hamayoun (23108397)
Role: Data Collection, Preprocessing, Feature Engineering
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "age", "income", "loan_amount", "credit_history",
    "employment_status", "prev_loan_history", "num_dependents",
    "debt_to_income", "loan_to_income_ratio",
    "credit_experience_score", "financial_burden",
]
TARGET_COL = "approved"


def generate_dataset(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    age               = rng.integers(22, 65, n_samples)
    income            = rng.integers(15000, 150000, n_samples)
    loan_amount       = rng.integers(5000, 80000, n_samples)
    credit_history    = rng.integers(0, 10, n_samples)
    employment_status = rng.choice([0, 1], n_samples, p=[0.25, 0.75])
    prev_loan_history = rng.integers(0, 5, n_samples)
    num_dependents    = rng.integers(0, 5, n_samples)
    debt_to_income    = np.round(loan_amount / (income + 1), 4)

    score = (
        (income / 150000) * 30
        + (credit_history / 10) * 25
        + employment_status * 20
        - debt_to_income * 20
        - (num_dependents / 5) * 5
        + (age / 65) * 5
        - rng.uniform(0, 15, n_samples)
    )
    approved = (score > 25).astype(int)

    return pd.DataFrame({
        "age": age, "income": income, "loan_amount": loan_amount,
        "credit_history": credit_history, "employment_status": employment_status,
        "prev_loan_history": prev_loan_history, "num_dependents": num_dependents,
        "debt_to_income": debt_to_income, "approved": approved,
    })


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if df[col].dtype in [np.float64, np.int64]:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df


def remove_outliers(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    mask = pd.Series([True] * len(df), index=df.index)
    for col in columns:
        mean, std = df[col].mean(), df[col].std()
        mask &= (df[col] - mean).abs() <= 3 * std
    return df[mask].reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["loan_to_income_ratio"]    = df["loan_amount"] / (df["income"] + 1)
    df["credit_experience_score"] = df["credit_history"] * (df["employment_status"] + 1)
    df["financial_burden"]        = df["loan_amount"] * (df["num_dependents"] + 1) / 10000
    return df


def preprocess(df: pd.DataFrame, scaler: StandardScaler = None, fit_scaler: bool = True):
    df = handle_missing_values(df)
    df = remove_outliers(df, ["income", "loan_amount"])
    df = engineer_features(df)
    X  = df[FEATURE_COLS].values
    y  = df[TARGET_COL].values
    if fit_scaler:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, y, scaler


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def preprocess_single(applicant: dict, scaler: StandardScaler):
    df = pd.DataFrame([applicant])
    df["debt_to_income"] = df["loan_amount"] / (df["income"] + 1)
    df = engineer_features(df)
    return scaler.transform(df[FEATURE_COLS].values)
