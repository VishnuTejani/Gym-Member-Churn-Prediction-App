"""Reproduce the gym app's two decision thresholds without starting Streamlit.

Run with python threshold_check.py. This creates no files. If the app's
gym_members.csv exists locally, the script checks it against the simulation.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


def simulate_members():
    """Match the random number sequence and label rule used in app.py."""
    rng = np.random.RandomState(42)
    n = 600
    members = pd.DataFrame({
        "age": rng.randint(18, 61, n),
        "visits_per_week": rng.randint(0, 8, n),
        "months_active": rng.randint(1, 37, n),
        "monthly_fee_inr": rng.choice([800, 1200, 1800], n),
    })
    log_odds = 2.5 - 0.9 * members["visits_per_week"] - 0.04 * members["months_active"]
    probability = 1 / (1 + np.exp(-log_odds))
    members["churned"] = (rng.random_sample(n) < probability).astype(int)
    return members


def main():
    members = simulate_members()
    csv_path = Path(__file__).with_name("gym_members.csv")
    if csv_path.is_file():
        saved = pd.read_csv(csv_path)
        if not saved.equals(members):
            print("Local CSV differs from the seeded simulation. Using the simulation.")
        else:
            print("Local CSV matches the seeded simulation.")

    x = members.drop(columns="churned")
    y = members["churned"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )
    model = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    print(f"Test members: {len(y_test)}, churn cases: {y_test.sum()}")
    rows = []
    for threshold in (0.50, 0.30):
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
        rows.append({
            "Threshold": f"{threshold:.0%}",
            "Caught": tp,
            "Missed": fn,
            "False alarms": fp,
            "Correct negatives": tn,
            "Precision": f"{tp / (tp + fp):.1%}",
            "Recall": f"{tp / (tp + fn):.1%}",
        })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
