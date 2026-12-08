"""
train_model.py
--------------
Trains and EVALUATES the overall-marks ESTIMATE used by the website, on REAL data only:
the UCI Student Performance dataset (CC BY 4.0) in dataset/uci_student_performance/.

Run:   python train_model.py

Outputs: mark_model.pkl, pass_model.pkl, model_info.json

How the data is used
  * Mathematics (395 rows) and Portuguese (649 rows) are pooled: 1,044 student-subject records.
  * Target "marks" = final grade G3 (0-20) x 5, i.e. 0-100. PASS = marks >= 40 (the app's rule).
  * Input = study-time band derived from DAILY study hours (see estimate_features.py).
    Attendance is not available in this dataset, so it is NOT a model input.
  * 382 students appear in both files. All rows of one student stay together (in train OR test)
    so the test score is not inflated by seeing the same student twice (data leakage).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, log_loss,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

from estimate_features import (
    GRADE_TO_MARKS, MODEL_FEATURES, PASS_MARK, PassProbabilityModel, studytime_band,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset" / "uci_student_performance"
FILES = {"Mathematics": ("student-mat.csv", 395), "Portuguese": ("student-por.csv", 649)}

RANDOM_SEED = 42
TEST_SIZE = 0.20
# Columns UCI uses to recognise the same student in both files
STUDENT_KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
                "Mjob", "Fjob", "reason", "nursery", "internet"]


def warn(message):
    print("  WARNING:", message)


def load_real_data():
    """Load and check the two real files, pool them, and add marks + student group."""
    frames = []
    for subject, (filename, expected_rows) in FILES.items():
        df = pd.read_csv(DATA_DIR / filename, sep=";")
        if len(df) != expected_rows or df.shape[1] != 33:
            raise ValueError(f"{filename}: expected {expected_rows} x 33, got {df.shape}")
        if df.isnull().any().any():
            raise ValueError(f"{filename}: unexpected missing values")
        df["subject"] = subject
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["marks"] = data["G3"] * GRADE_TO_MARKS
    data["group"] = data[STUDENT_KEYS].astype(str).agg("|".join, axis=1)
    return data


def fit_pass_slope(mark_model, X, y_marks, groups):
    """
    Learn the single slope of the pass-probability curve from OUT-OF-FOLD marks
    (each row is predicted by a model that never saw that student), so the slope
    is not learned from over-optimistic in-sample predictions.
    """
    folds = GroupKFold(n_splits=5)
    oof = np.round(np.clip(cross_val_predict(LinearRegression(), X, y_marks, cv=folds, groups=groups), 0, 100), 2)
    z = (oof - PASS_MARK).reshape(-1, 1)
    passed = (y_marks.values >= PASS_MARK).astype(int)
    # No intercept: the curve must cross 50% exactly at the pass mark. C is large = almost no shrinkage.
    logistic = LogisticRegression(fit_intercept=False, C=1e6, max_iter=1000)
    logistic.fit(z, passed)
    return float(logistic.coef_[0][0])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the overall-marks estimate on the real UCI data.")
    parser.add_argument("--out-dir", default=str(BASE_DIR), help="where to save the model files")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)

    # ------------------------------------------------------------------ 1. DATA
    data = load_real_data()
    X = pd.DataFrame({"studytime": data["studytime"]})[MODEL_FEATURES]
    y = data["marks"]
    groups = data["group"]
    passed = (y >= PASS_MARK).astype(int)

    print("=" * 66)
    print("DATA: UCI Student Performance (REAL, CC BY 4.0) - no synthetic data is used")
    print("=" * 66)
    print(f"Records: {len(data)}  (Mathematics {int((data.subject == 'Mathematics').sum())}, "
          f"Portuguese {int((data.subject == 'Portuguese').sum())})")
    print(f"Distinct students (by UCI's matching columns): {groups.nunique()}")
    print(f"Target: final grade G3 (0-20) x {GRADE_TO_MARKS} = marks 0-100.  PASS = marks >= {PASS_MARK}")
    print(f"Pass / fail records: {int(passed.sum())} / {int((1 - passed).sum())} "
          f"({passed.mean() * 100:.1f}% pass)")
    print("Input used: weekly study-time band (from daily hours x 7). Attendance: not in the dataset.")

    # ------------------------------------------------------------------ 2. FEATURE CHECK
    print("\n" + "=" * 66)
    print("FEATURE CHECK (5-fold cross-validation, students kept together)")
    print("=" * 66)
    folds = GroupKFold(n_splits=5)
    checks = {
        "Mean only (no inputs)": None,
        "Study-time band": ["studytime"],
        "Study-time band + absences count": ["studytime", "absences"],
    }
    feature_check = {}
    for name, cols in checks.items():
        if cols is None:
            pred = np.full(len(y), y.mean())
        else:
            pred = cross_val_predict(LinearRegression(), data[cols], y, cv=folds, groups=groups)
        feature_check[name] = {"mae": round(float(mean_absolute_error(y, pred)), 3),
                               "r2": round(float(r2_score(y, pred)), 4)}
        print(f"{name:<36} MAE {feature_check[name]['mae']:>6.2f}   R2 {feature_check[name]['r2']:>7.4f}")
    print("Absences gives no real improvement, and the dataset cannot convert an attendance")
    print("percentage into an absence count, so attendance is left out of the model.")

    # ------------------------------------------------------------------ 3. SPLIT (by student)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert not overlap, "the same student appears in both train and test"

    print("\n" + "=" * 66)
    print("TRAIN / TEST SPLIT")
    print("=" * 66)
    print(f"Seed {RANDOM_SEED} | train {len(train_idx)} rows | test {len(test_idx)} rows | "
          f"students shared between train and test: {len(overlap)}")

    # ------------------------------------------------------------------ 4. FIT + EVALUATE
    mark_model = LinearRegression().fit(X_train, y_train)
    slope = fit_pass_slope(mark_model, X_train, y_train, groups.iloc[train_idx])
    pass_model = PassProbabilityModel(mark_model, slope)

    pred = np.round(np.clip(mark_model.predict(X_test), 0, 100), 2)
    baseline_pred = np.full(len(y_test), y_train.mean())
    mae, base_mae = mean_absolute_error(y_test, pred), mean_absolute_error(y_test, baseline_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)

    print("\n" + "=" * 66)
    print("MARKS ESTIMATE - test results (marks out of 100)")
    print("=" * 66)
    print(f"Linear Regression   MAE {mae:6.2f}   RMSE {rmse:6.2f}   R2 {r2:7.4f}")
    print(f"Mean-only baseline  MAE {base_mae:6.2f}")
    per_subject = {}
    for subject in FILES:
        mask = (data.iloc[test_idx]["subject"] == subject).values
        if mask.sum() >= 2:
            per_subject[subject] = {
                "test_rows": int(mask.sum()),
                "mae": round(float(mean_absolute_error(y_test[mask], pred[mask])), 3),
                "r2": round(float(r2_score(y_test[mask], pred[mask])), 4),
            }
            print(f"  {subject:<12} test rows {mask.sum():>3}  MAE {per_subject[subject]['mae']:6.2f}  "
                  f"R2 {per_subject[subject]['r2']:7.4f}")

    p_pass = pass_model.predict_proba(X_test)[:, 1]
    actual_pass = (y_test.values >= PASS_MARK).astype(int)
    predicted_pass = (pred >= PASS_MARK).astype(int)
    train_rate = float((y_train >= PASS_MARK).mean())
    accuracy = accuracy_score(actual_pass, predicted_pass)
    majority_acc = max(actual_pass.mean(), 1 - actual_pass.mean())
    brier = brier_score_loss(actual_pass, p_pass)
    brier_base = brier_score_loss(actual_pass, np.full(len(actual_pass), train_rate))
    ll = log_loss(actual_pass, p_pass, labels=[0, 1])
    ll_base = log_loss(actual_pass, np.full(len(actual_pass), train_rate), labels=[0, 1])
    cm = confusion_matrix(actual_pass, predicted_pass, labels=[0, 1])

    print("\n" + "=" * 66)
    print(f"PASS / FAIL (estimated marks >= {PASS_MARK}) - test results")
    print("=" * 66)
    print(f"Learned probability slope: {slope:.4f} per mark (curve is 50% exactly at {PASS_MARK} marks)")
    print(f"Accuracy {accuracy * 100:.1f}%   (always guessing the majority class: {majority_acc * 100:.1f}%)")
    print(f"Brier score {brier:.4f}   (constant pass-rate baseline: {brier_base:.4f}; lower is better)")
    print(f"Log loss    {ll:.4f}   (constant pass-rate baseline: {ll_base:.4f}; lower is better)")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print("                 Pred FAIL   Pred PASS")
    print(f"  Actual FAIL    {cm[0][0]:>9}   {cm[0][1]:>9}")
    print(f"  Actual PASS    {cm[1][0]:>9}   {cm[1][1]:>9}")

    # ------------------------------------------------------------------ 5. CONSISTENCY CHECKS
    hours = np.arange(0, 24.01, 0.25)
    grid = pd.concat([pd.DataFrame({"studytime": [studytime_band(h)]}) for h in hours], ignore_index=True)
    g_marks = np.round(np.clip(mark_model.predict(grid), 0, 100), 2)
    g_proba = pass_model.predict_proba(grid)
    consistent = bool(
        np.all(((g_marks >= PASS_MARK) == (g_proba[:, 1] >= 0.5)))
        and np.all((g_proba >= 0) & (g_proba <= 1))
        and np.allclose(g_proba.sum(axis=1), 1.0)
    )
    print(f"\nConsistency check over {len(hours)} study-hour values (0-24): "
          f"{'OK' if consistent else 'FAILED'} (PASS only when marks >= {PASS_MARK}, probabilities in 0-100% and sum to 100%)")
    if not consistent:
        sys.exit("ERROR: PASS/FAIL and probabilities are inconsistent; nothing was saved.")

    # ------------------------------------------------------------------ 6. HONEST SUMMARY
    print("\n" + "=" * 66)
    print("HOW MUCH TO TRUST THIS ESTIMATE")
    print("=" * 66)
    weak = r2 < 0.10
    if weak:
        warn(f"Test R2 is {r2:.3f}: the model explains almost none of the variation in marks.")
        warn("The estimate is essentially the average mark of students in the same study-time band.")
    print(f"- Only {len(data)} records from two Portuguese secondary schools, not university students.")
    print("- The only input is a weekly study-time band; daily study hours above about 1.5 h/day all fall in")
    print("  the top band, so the estimate takes at most four different values.")
    print("- Attendance does not affect the estimate (not in the dataset).")
    print(f"- {passed.mean() * 100:.0f}% of records pass at {PASS_MARK} marks, so FAIL estimates are rare and uninformative.")
    print("- Outputs are ESTIMATES, not exam results, and must not be used for decisions about students.")

    # ------------------------------------------------------------------ 7. SAVE (refit on all rows)
    final_mark_model = LinearRegression().fit(X, y)
    final_slope = fit_pass_slope(final_mark_model, X, y, groups)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_mark_model, out_dir / "mark_model.pkl")
    joblib.dump(PassProbabilityModel(final_mark_model, final_slope), out_dir / "pass_model.pkl")

    info = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_file": "UCI Student Performance: student-mat.csv + student-por.csv (real, CC BY 4.0)",
        "synthetic_data": False,
        "records": int(len(data)),
        "distinct_students": int(groups.nunique()),
        "random_seed": RANDOM_SEED,
        "target": f"final grade G3 x {GRADE_TO_MARKS} (0-100); PASS = estimated marks >= {PASS_MARK}",
        "model_inputs": MODEL_FEATURES,
        "input_mapping": "daily study hours x 7 -> weekly hours -> UCI study-time band 1-4",
        "attendance_used": False,
        "attendance_note": "The dataset has no attendance percentage; absences adds no predictive value.",
        "split": "student-grouped 80/20 (no student in both train and test)",
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "test_mae": round(float(mae), 3),
        "test_rmse": round(rmse, 3),
        "test_r2": round(float(r2), 4),
        "baseline_mae": round(float(base_mae), 3),
        "per_subject_test": per_subject,
        "pass_fail_accuracy": round(float(accuracy), 4),
        "majority_class_accuracy": round(float(majority_acc), 4),
        "brier": round(float(brier), 4),
        "brier_baseline": round(float(brier_base), 4),
        "feature_check_cv": feature_check,
        "pass_slope": round(final_slope, 5),
        "weak_signal": bool(weak),
        "outputs_are_estimates_not_exam_results": True,
    }
    with open(out_dir / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("\nModels saved successfully!")
    print("Files created: mark_model.pkl, pass_model.pkl, model_info.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
