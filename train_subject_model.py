"""
train_subject_model.py
----------------------
OPTIONAL second training script: Multi-Output Regression that predicts the marks of
all five subjects from Attendance and Study_Hours.

It needs a dataset that really contains those columns:

    Attendance, Study_Hours, Python, Machine_Learning, Java,
    Artificial_Intelligence, Data_Science

Default file:  dataset/students_subjects.csv   (you must provide it - see README)

This script NEVER creates or invents data. If the file is missing it stops with
an explanation, and the website simply shows "predicted subject marks not available".

Usage:
    python train_subject_model.py
    python train_subject_model.py --data path/to/file.csv --out-dir some_folder
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputRegressor

from analysis import PASS_MARK, SUBJECTS

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "dataset" / "students_subjects.csv"

RANDOM_SEED = 42
TEST_SIZE = 0.20
RECOMMENDED_ROWS = 700   # fewer rows than this: warn
MINIMUM_ROWS = 50        # fewer rows than this: refuse to train

FEATURES = ["Attendance", "Study_Hours"]
TARGETS = [column for _, _, column in SUBJECTS]
LABELS = [label for _, label, _ in SUBJECTS]


def warn(message):
    print("  WARNING:", message)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the five-subject multi-output model.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="CSV with the 7 required columns")
    parser.add_argument("--out-dir", default=str(BASE_DIR), help="where to save the model files")
    args = parser.parse_args(argv)

    data_file = Path(args.data)
    out_dir = Path(args.out_dir)

    # ------------------------------------------------------------------
    # 1. LOAD AND CHECK THE DATA
    # ------------------------------------------------------------------
    if not data_file.exists():
        print(f"No dataset found at: {data_file}")
        print("Nothing was trained and NO data was created.")
        print("A public dataset with attendance, study hours and these five subjects does not exist,")
        print("so you need to supply real records of your own (see README, section 'Dataset').")
        return 1

    df = pd.read_csv(data_file)
    missing = [c for c in FEATURES + TARGETS if c not in df.columns]
    if missing:
        print("ERROR: missing column(s):", missing)
        return 1

    # ---- data quality checks (nothing is silently "fixed") ----
    df = df[FEATURES + TARGETS].apply(pd.to_numeric, errors="coerce")
    before = len(df)
    df = df.dropna()
    if len(df) != before:
        warn(f"Dropped {before - len(df)} row(s) with missing or non-numeric values.")

    limits = {"Attendance": (0, 100), "Study_Hours": (0, 24)}
    limits.update({column: (0, 100) for column in TARGETS})
    for column, (low, high) in limits.items():
        bad = int((~df[column].between(low, high)).sum())
        if bad:
            print(f"ERROR: {bad} row(s) have {column} outside {low}-{high}. Fix the file; nothing was trained.")
            return 1

    duplicates = int(df.duplicated().sum())
    if duplicates:
        warn(f"Removed {duplicates} exact duplicate row(s).")
        df = df.drop_duplicates()

    n_rows = len(df)
    is_synthetic = any(word in data_file.name.lower() for word in ("synthetic", "demo", "fake"))

    print("=" * 62)
    print("DATASET")
    print("=" * 62)
    print("File   :", data_file)
    print("Rows   :", n_rows)
    print("Type   :", "SYNTHETIC / DEMO - NOT real students" if is_synthetic else "real / user-provided")
    if is_synthetic:
        warn("Models trained on synthetic data only demonstrate the pipeline.")

    if n_rows < MINIMUM_ROWS:
        print(f"ERROR: at least {MINIMUM_ROWS} rows are needed; found {n_rows}.")
        return 1
    if n_rows < RECOMMENDED_ROWS:
        warn(f"Only {n_rows} rows (the project goal is {RECOMMENDED_ROWS}+). Results will be less reliable.")

    X = df[FEATURES]
    Y = df[TARGETS]

    # ------------------------------------------------------------------
    # 2. SPLIT FIRST (prevents data leakage)
    # ------------------------------------------------------------------
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=TEST_SIZE, random_state=RANDOM_SEED)

    print("\nTrain rows:", len(X_train), "  Test rows:", len(X_test), "  Seed:", RANDOM_SEED)
    print("Inputs are only Attendance and Study_Hours; no marks are used as inputs.")

    # ------------------------------------------------------------------
    # 3. CHOOSE A MODEL USING THE TRAINING ROWS ONLY (cross-validation)
    # ------------------------------------------------------------------
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest (MultiOutputRegressor)": MultiOutputRegressor(
            RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                  random_state=RANDOM_SEED, n_jobs=1)),
        "Extra Trees (MultiOutputRegressor)": MultiOutputRegressor(
            ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3,
                                random_state=RANDOM_SEED, n_jobs=1)),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_mae = {}
    print("\n" + "=" * 62)
    print("MODEL SELECTION (5-fold cross-validation on TRAINING rows only)")
    print("=" * 62)
    for name, model in candidates.items():
        scores = cross_val_score(model, X_train, Y_train, cv=cv, scoring="neg_mean_absolute_error")
        cv_mae[name] = float(-scores.mean())
        print(f"{name:<40} CV MAE = {cv_mae[name]:.2f}")
    best_name = min(cv_mae, key=cv_mae.get)
    print("Chosen model:", best_name)

    model = candidates[best_name]
    model.fit(X_train, Y_train)
    predictions = np.clip(model.predict(X_test), 0, 100)

    # Baseline: always predict each subject's average mark from the training rows
    baseline = DummyRegressor(strategy="mean").fit(X_train, Y_train)
    baseline_predictions = baseline.predict(X_test)

    # ------------------------------------------------------------------
    # 4. EVALUATE ON THE HELD-OUT TEST ROWS
    # ------------------------------------------------------------------
    print("\n" + "=" * 62)
    print("TEST-SET RESULTS (per subject)")
    print("=" * 62)
    print(f"{'Subject':<26}{'MAE':>7}{'RMSE':>7}{'R2':>8}{'Base MAE':>10}{'Pass/fail acc':>15}")
    per_subject = {}
    for i, label in enumerate(LABELS):
        actual = Y_test.iloc[:, i]
        mae = mean_absolute_error(actual, predictions[:, i])
        rmse = float(np.sqrt(mean_squared_error(actual, predictions[:, i])))
        r2 = r2_score(actual, predictions[:, i])
        base_mae = mean_absolute_error(actual, baseline_predictions[:, i])
        acc = float(((actual.values >= PASS_MARK) == (predictions[:, i] >= PASS_MARK)).mean())
        per_subject[label] = {"mae": round(float(mae), 3), "rmse": round(rmse, 3), "r2": round(float(r2), 3),
                              "baseline_mae": round(float(base_mae), 3), "pass_fail_accuracy": round(acc, 4)}
        print(f"{label:<26}{mae:>7.2f}{rmse:>7.2f}{r2:>8.3f}{base_mae:>10.2f}{acc * 100:>14.1f}%")
        if r2 <= 0.05:
            warn(f"{label}: R2 is about zero or negative - attendance and study hours barely explain it.")

    overall_mae = float(mean_absolute_error(Y_test, predictions))
    overall_r2 = float(r2_score(Y_test, predictions))
    overall_baseline = float(mean_absolute_error(Y_test, baseline_predictions))
    overall_rmse = float(np.sqrt(mean_squared_error(Y_test, predictions)))
    print(f"{'ALL SUBJECTS (average)':<26}{overall_mae:>7.2f}{overall_rmse:>7.2f}{overall_r2:>8.3f}{overall_baseline:>10.2f}")

    # Pass/fail accuracy derived from the predicted marks (marks >= 40 -> pass)
    actual_pass = (Y_test.values >= PASS_MARK).astype(int).ravel()
    predicted_pass = (predictions >= PASS_MARK).astype(int).ravel()
    accuracy = float((actual_pass == predicted_pass).mean())
    cm = confusion_matrix(actual_pass, predicted_pass, labels=[0, 1])
    print("\nPass/fail accuracy derived from predicted marks (all subjects pooled):", round(accuracy * 100, 2), "%")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print("                 Pred FAIL   Pred PASS")
    print(f"  Actual FAIL    {cm[0][0]:>9}   {cm[0][1]:>9}")
    print(f"  Actual PASS    {cm[1][0]:>9}   {cm[1][1]:>9}")

    print("\nLIMITATIONS")
    print("- Only attendance and study hours are inputs; many other factors affect marks.")
    print("- These are ESTIMATES, not actual exam results.")
    print("- Beating the baseline MAE is the minimum bar; small gains mean weak predictive power.")
    if is_synthetic:
        print("- The data is synthetic, so results describe the rule that generated it.")

    # ------------------------------------------------------------------
    # 5. SAVE (refit the chosen model on ALL rows after evaluation)
    # ------------------------------------------------------------------
    model.fit(X, Y)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "subject_model.pkl")

    info = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_file": data_file.name,
        "synthetic_data": bool(is_synthetic),
        "records": int(n_rows),
        "model": best_name,
        "random_seed": RANDOM_SEED,
        "targets": TARGETS,
        "labels": LABELS,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_mae": round(overall_mae, 3),
        "test_rmse": round(overall_rmse, 3),
        "duplicates_removed": duplicates,
        "test_r2": round(overall_r2, 3),
        "baseline_mae": round(overall_baseline, 3),
        "pass_fail_accuracy": round(accuracy, 4),
        "per_subject": per_subject,
    }
    with open(out_dir / "subject_model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print("\nSaved:", out_dir / "subject_model.pkl", "and subject_model_info.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
