"""
utils/helpers.py
Author: Mahnoor Qasim (23108308)
Role: Utilities, Recommendations Engine, Formatting
"""

import os, json
from datetime import datetime


def generate_recommendations(applicant: dict, risk_level: str, credit_score: int, default_prob: float) -> list:
    tips = []
    if applicant.get("income", 0) < 40000:
        tips.append("Increase income stability — consider higher-paying employment or additional income sources before reapplying.")
    if applicant.get("employment_status", 1) == 0:
        tips.append("Secure stable employment — lenders heavily favour employed applicants.")
    if applicant.get("credit_history", 0) < 3:
        tips.append("Build credit history — use a secured credit card or small personal loan repaid on time.")
    if applicant.get("loan_amount", 0) / (applicant.get("income", 1) + 1) > 0.5:
        tips.append("Reduce the requested loan amount — your loan-to-income ratio is too high.")
    if applicant.get("num_dependents", 0) >= 3:
        tips.append("High number of dependents increases financial burden. Provide proof of consistent household management.")
    if applicant.get("prev_loan_history", 0) >= 3:
        tips.append("Reduce existing debt obligations before taking on a new loan.")
    if default_prob > 50:
        tips.append("Your default probability is elevated. Focus on clearing any existing dues.")
    if risk_level == "High":
        tips.append("Consider applying for a smaller loan or providing collateral to reduce lender risk.")
    elif risk_level == "Medium":
        tips.append("You are borderline — improving one or two factors above could significantly boost your score.")
    if not tips:
        tips.append("Your financial profile is strong. Maintain current habits to keep your credit score healthy.")
    return tips


def format_currency(amount: float) -> str:
    return f"PKR {amount:,.0f}"

def format_percentage(value: float) -> str:
    return f"{value:.2f}%"

def credit_score_bar(score: int, width: int = 40) -> str:
    filled = int((score / 1000) * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {score}/1000"

def risk_badge(risk_level: str) -> str:
    return {"Low": "✅ LOW RISK", "Medium": "⚠️  MEDIUM RISK", "High": "🔴 HIGH RISK"}.get(risk_level, risk_level)

def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║       SMART CREDIT SCORING & LOAN ADVISORY SYSTEM           ║
║       SZABIST — Department of Robotics & AI                 ║
║       Machine Learning Project  |  BS(AI)-5A                ║
╚══════════════════════════════════════════════════════════════╝""")

def save_results_json(results: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=4, default=str)

def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
