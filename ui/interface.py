"""
ui/interface.py
Author: Eshal Fatima (23108399)
Role: CLI Interface — input, display, menus
"""

from tabulate import tabulate
from utils.helpers import credit_score_bar, risk_badge, format_currency, format_percentage, generate_recommendations


def prompt_applicant_data() -> dict:
    print("\n" + "─" * 62)
    print("  APPLICANT INFORMATION FORM")
    print("─" * 62)

    def get_int(prompt, lo, hi):
        while True:
            try:
                v = int(input(f"  {prompt}: "))
                if lo <= v <= hi: return v
                print(f"    ⚠  Enter a value between {lo} and {hi}.")
            except ValueError:
                print("    ⚠  Invalid — enter a whole number.")

    def get_choice(prompt, options):
        while True:
            print(f"  {prompt}")
            for i, o in enumerate(options): print(f"    [{i}] {o}")
            try:
                c = int(input("  Your choice: "))
                if 0 <= c < len(options): return c
            except ValueError: pass
            print("    ⚠  Invalid choice.")

    return {
        "age":               get_int("Age (22–65)", 22, 65),
        "income":            get_int("Annual Income (PKR)", 10000, 10_000_000),
        "loan_amount":       get_int("Requested Loan Amount (PKR)", 5000, 5_000_000),
        "credit_history":    get_int("Credit History in years (0–10)", 0, 10),
        "employment_status": get_choice("Employment Status:", ["Unemployed", "Employed"]),
        "prev_loan_history": get_int("Number of Previous Loans (0–10)", 0, 10),
        "num_dependents":    get_int("Number of Dependents (0–10)", 0, 10),
    }


def display_prediction_result(result: dict, applicant: dict):
    print("\n" + "═" * 62)
    print("  LOAN ASSESSMENT REPORT")
    print("═" * 62)
    icon = "✅" if result["loan_decision"] == "Approved" else "❌"
    print(f"\n  Loan Decision   : {icon}  {result['loan_decision'].upper()}")
    print(f"  Credit Score    : {credit_score_bar(result['credit_score'])}")
    print(f"  Risk Level      : {risk_badge(result['risk_level'])}")
    print(f"  Default Prob.   : {format_percentage(result['default_probability'])}")

    print("\n" + "─" * 62)
    print("  APPLICANT SUMMARY")
    print("─" * 62)
    print(tabulate([
        ["Age",            applicant["age"]],
        ["Annual Income",  format_currency(applicant["income"])],
        ["Loan Amount",    format_currency(applicant["loan_amount"])],
        ["Credit History", f"{applicant['credit_history']} years"],
        ["Employment",     "Employed" if applicant["employment_status"] else "Unemployed"],
        ["Previous Loans", applicant["prev_loan_history"]],
        ["Dependents",     applicant["num_dependents"]],
    ], tablefmt="simple", colalign=("left", "right")))

    print("\n" + "─" * 62)
    print("  PERSONALISED RECOMMENDATIONS")
    print("─" * 62)
    tips = generate_recommendations(applicant, result["risk_level"],
                                    result["credit_score"], result["default_probability"])
    for i, tip in enumerate(tips, 1):
        words, lines, cur = tip.split(), [], []
        for w in words:
            if sum(len(x)+1 for x in cur)+len(w) > 54:
                lines.append(" ".join(cur)); cur = [w]
            else: cur.append(w)
        if cur: lines.append(" ".join(cur))
        print(f"  {i}. {lines[0]}")
        for l in lines[1:]: print(f"     {l}")
    print("\n" + "═" * 62)


def display_model_comparison(eval_results: dict, best_model: str):
    print("\n" + "─" * 62)
    print("  MODEL PERFORMANCE COMPARISON")
    print("─" * 62)
    rows = [[n + (" ★" if n == best_model else ""),
             f"{m['accuracy']:.4f}", f"{m['precision']:.4f}",
             f"{m['recall']:.4f}", f"{m['f1_score']:.4f}",
             f"{m['cv_mean']:.4f} ±{m['cv_std']:.4f}"]
            for n, m in eval_results.items()]
    print(tabulate(rows, headers=["Model","Accuracy","Precision","Recall","F1","CV Mean"],
                   tablefmt="rounded_outline"))
    print(f"\n  ★ Best Model: {best_model}\n" + "─" * 62)


def show_menu() -> str:
    print("\n" + "─" * 62)
    print("  MAIN MENU")
    print("─" * 62)
    print("  [1] Train all models & run evaluation")
    print("  [2] Predict for a new applicant")
    print("  [3] Show model comparison (requires training first)")
    print("  [4] Exit")
    print("─" * 62)
    return input("  Select option: ").strip()
