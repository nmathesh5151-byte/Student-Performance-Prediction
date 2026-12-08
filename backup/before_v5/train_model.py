"""
train_model.py
--------------
Trains and EVALUATES the two models used by the Student Mark Prediction System:

  1. Linear Regression   -> predicts marks from Attendance and Study_Hours
  2. Logistic Regression -> predicts Pass/Fail probabilities (Pass = Marks >= 40)

Usage:
    python train_model.py                      (auto-picks the dataset)
    python train_model.py --data path/to/file.csv

Dataset choice (when --data is not given):
    1. dataset/students.csv                  (your real data), if it exists
    2. dataset/students_demo_synthetic.csv   (SYNTHETIC demo data) otherwise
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
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==========================================
# SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
REAL_FILE = BASE_DIR / "dataset" / "students.csv"
DEMO_FILE = BASE_DIR / "dataset" / "students_demo_synthetic.csv"

RANDOM_SEED = 42        # fixed seed -> same results every run
TEST_SIZE = 0.20        # 20% of rows are kept aside for testing
PASS_MARK = 40          # Marks >= 40 means PASS
FEATURES = ["Attendance", "Study_Hours"]

# R2 / accuracy on fewer test rows than this are not reliable
MIN_TEST_ROWS_FOR_RELIABLE_METRICS = 30


def warn(message):
    """Print a clearly visible warning (plain ASCII so Windows consoles are happy)."""
    print("  WARNING:", message)


# ==========================================
# 1. CHOOSE AND LOAD THE DATASET
# ==========================================

parser = argparse.ArgumentParser(description="Train the student mark models.")
parser.add_argument("--data", help="path to a CSV file with Attendance, Study_Hours, Marks")
args = parser.parse_args()

if args.data:
    data_file = Path(args.data)
elif REAL_FILE.exists():
    data_file = REAL_FILE
else:
    data_file = DEMO_FILE

# Is the data synthetic? (decided by the file name)
is_synthetic = "synthetic" in data_file.name.lower() or "demo" in data_file.name.lower()

if not data_file.exists():
    sys.exit(f"ERROR: dataset file not found: {data_file}")

df = pd.read_csv(data_file)

print("=" * 60)
print("DATASET")
print("=" * 60)
print("File          :", data_file)
if is_synthetic:
    print("Data type     : SYNTHETIC DEMO DATA - NOT real students")
    warn("Models trained on synthetic data only demonstrate how the project works.")
    warn("Do not use their predictions to judge real students.")
else:
    print("Data type     : real / user-provided data")

missing_cols = [c for c in FEATURES + ["Marks"] if c not in df.columns]
if missing_cols:
    sys.exit(f"ERROR: missing column(s) in dataset: {missing_cols}")

rows_before = len(df)
df = df.dropna(subset=FEATURES + ["Marks"])
if len(df) != rows_before:
    warn(f"Dropped {rows_before - len(df)} row(s) with missing values.")

n_records = len(df)
print("Records       :", n_records)

if n_records < 8:
    sys.exit("ERROR: need at least 8 records to train and test a model.")

# Inputs (features) - note: Marks is NOT included, so the answer is never an input
X = df[FEATURES]

# Target for marks prediction
y_marks = df["Marks"]

# Target for pass/fail classification (1 = PASS, 0 = FAIL)
y_result = (df["Marks"] >= PASS_MARK).astype(int)

class_counts = y_result.value_counts().to_dict()
n_pass = int(class_counts.get(1, 0))
n_fail = int(class_counts.get(0, 0))
print(f"Pass (>={PASS_MARK})   : {n_pass}")
print(f"Fail (<{PASS_MARK})    : {n_fail}")

if n_pass == 0 or n_fail == 0:
    sys.exit("ERROR: the dataset has only one class (all PASS or all FAIL). "
             "Logistic Regression needs both. Add more varied data.")

# ==========================================
# 2. SPLIT DATA (ONE split shared by both models)
# ==========================================
# We split FIRST, before any scaling or fitting. This prevents data leakage:
# the test rows are never used to learn anything.

min_class = min(n_pass, n_fail)
n_test = int(np.ceil(n_records * TEST_SIZE))
can_stratify = min_class >= 2 and n_test >= 2

X_train, X_test, y_marks_train, y_marks_test, y_result_train, y_result_test = train_test_split(
    X, y_marks, y_result,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y_result if can_stratify else None,
)

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)
print("Random seed    :", RANDOM_SEED)
print(f"Training rows  : {len(X_train)}  ({100 - int(TEST_SIZE * 100)}%)")
print(f"Testing rows   : {len(X_test)}  ({int(TEST_SIZE * 100)}%)")
print("Stratified     :", "yes (keeps the Pass/Fail ratio)" if can_stratify
      else "no (too few rows in one class)")
print("Test set Pass/Fail:", int(y_result_test.sum()), "/", int(len(y_result_test) - y_result_test.sum()))
print("Leakage checks : split done before fitting; scaler is fitted on training rows only;")
print("                 'Marks' is never used as an input feature.")

small_test_set = len(X_test) < MIN_TEST_ROWS_FOR_RELIABLE_METRICS
if small_test_set:
    warn(f"Test set has only {len(X_test)} rows. Metrics below can change a lot with a")
    warn("different split, so treat them as rough indications, not proof of quality.")

# ==========================================
# 3. LINEAR REGRESSION - MARKS PREDICTION
# ==========================================

mark_model = LinearRegression()
mark_model.fit(X_train, y_marks_train)

marks_predictions = mark_model.predict(X_test)
mae = mean_absolute_error(y_marks_test, marks_predictions)

print("\n" + "=" * 60)
print("LINEAR REGRESSION (marks)")
print("=" * 60)
print("Mean Absolute Error (test):", round(mae, 2), "marks  (average size of the error)")

r2 = None
if len(X_test) >= 2:
    r2 = r2_score(y_marks_test, marks_predictions)
    print("R2 score (test)           :", round(r2, 3))
    if small_test_set:
        warn("R2 on such a small test set is unreliable (it can even be negative).")
        warn("Do not interpret it as a measure of true model quality.")
else:
    print("R2 score (test)           : not defined for fewer than 2 test rows")
    warn("Test set is too small to compute R2.")

# ==========================================
# 4. LOGISTIC REGRESSION - PASS/FAIL
# ==========================================
# The scaler lives INSIDE the pipeline, so it only ever learns from training rows.

pass_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(random_state=RANDOM_SEED)),
])
pass_model.fit(X_train, y_result_train)

result_predictions = pass_model.predict(X_test)
accuracy = accuracy_score(y_result_test, result_predictions)

# Baseline: always guessing the most common class in the TRAINING data
majority_class = int(y_result_train.mode()[0])
baseline_accuracy = accuracy_score(y_result_test, np.full(len(y_result_test), majority_class))

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION (pass / fail)")
print("=" * 60)
print("Class order used by the model (classes_):", [int(c) for c in pass_model.classes_], " -> 0 = FAIL, 1 = PASS")
print("Test Accuracy            :", round(accuracy * 100, 2), "%")
print("Baseline (always guess the most common class):", round(baseline_accuracy * 100, 2), "%")
if small_test_set:
    warn(f"With {len(X_test)} test rows, one wrong prediction changes accuracy a lot.")
    warn("High accuracy here does NOT show the model is reliable.")

# labels=[0, 1] keeps the matrix 2x2 even if a class is missing from the test set
cm = confusion_matrix(y_result_test, result_predictions, labels=[0, 1])
print("\nConfusion matrix (rows = actual, columns = predicted):")
print("                 Pred FAIL   Pred PASS")
print(f"  Actual FAIL    {cm[0][0]:>9}   {cm[0][1]:>9}")
print(f"  Actual PASS    {cm[1][0]:>9}   {cm[1][1]:>9}")

print("\nClassification report (precision, recall, F1):")
print(classification_report(
    y_result_test, result_predictions,
    labels=[0, 1], target_names=["FAIL", "PASS"], zero_division=0,
))

# ==========================================
# 5. CROSS-VALIDATION (a steadier estimate for small datasets)
# ==========================================
# Every row gets predicted by a model that did NOT see it during training.

cv_info = {}
n_splits = min(5, n_records // 2)
if n_splits >= 2:
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    cv_marks = cross_val_predict(LinearRegression(), X, y_marks, cv=kfold)
    cv_mae = mean_absolute_error(y_marks, cv_marks)
    cv_r2 = r2_score(y_marks, cv_marks)

    cls_splits = min(n_splits, min_class)
    cv_acc = None
    if cls_splits >= 2:
        skf = StratifiedKFold(n_splits=cls_splits, shuffle=True, random_state=RANDOM_SEED)
        cv_cls = cross_val_predict(
            Pipeline([("scaler", StandardScaler()),
                      ("classifier", LogisticRegression(random_state=RANDOM_SEED))]),
            X, y_result, cv=skf,
        )
        cv_acc = accuracy_score(y_result, cv_cls)

    print("=" * 60)
    print(f"{n_splits}-FOLD CROSS-VALIDATION (all {n_records} rows, each tested while unseen)")
    print("=" * 60)
    print("Linear Regression MAE :", round(cv_mae, 2))
    print("Linear Regression R2  :", round(cv_r2, 3))
    if cv_acc is not None:
        print("Logistic Reg. accuracy:", round(cv_acc * 100, 2), "%")
    cv_info = {"folds": n_splits, "mae": round(float(cv_mae), 3), "r2": round(float(cv_r2), 3),
               "accuracy": None if cv_acc is None else round(float(cv_acc), 4)}

# ==========================================
# 6. LIMITATIONS
# ==========================================

print("\n" + "=" * 60)
print("IMPORTANT LIMITATIONS")
print("=" * 60)
print(f"- Only {n_records} records are used. That is very small for machine learning.")
print("- Only 2 inputs (attendance, study hours) are used; real marks depend on many more factors.")
print("- Marks are assumed to follow a straight-line relationship (Linear Regression).")
print("- The Pass/Fail label is simply 'Marks >= 40', so the classifier mostly re-learns that rule.")
print("- The numbers above are NOT evidence of a highly accurate model.")
print("- Predictions are estimates only and must not be used for real decisions about students.")
if is_synthetic:
    print("- The data is SYNTHETIC, so the results describe the made-up rule, not real students.")

# ==========================================
# 7. SAVE FINAL MODELS
# ==========================================
# Evaluation is finished, so for the saved models we refit on ALL rows
# (more data helps when the dataset is tiny). The scores above came from the
# held-out test rows and describe the train-only versions of these models.

mark_model.fit(X, y_marks)
pass_model.fit(X, y_result)

joblib.dump(mark_model, BASE_DIR / "mark_model.pkl")
joblib.dump(pass_model, BASE_DIR / "pass_model.pkl")

# Small info file so the website can say which data the models were trained on
model_info = {
    "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "data_file": data_file.name,
    "synthetic_data": bool(is_synthetic),
    "records": int(n_records),
    "random_seed": RANDOM_SEED,
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "test_mae": round(float(mae), 3),
    "test_r2": None if r2 is None else round(float(r2), 3),
    "test_accuracy": round(float(accuracy), 4),
    "cross_validation": cv_info,
}
with open(BASE_DIR / "model_info.json", "w", encoding="utf-8") as f:
    json.dump(model_info, f, indent=2)

print("\nModels saved successfully!")
print("Files created: mark_model.pkl, pass_model.pkl, model_info.json")

# ==========================================
# 8. TEST SAMPLE PREDICTION
# ==========================================

sample_student = pd.DataFrame({"Attendance": [85], "Study_Hours": [4]})

predicted_marks = mark_model.predict(sample_student)[0]
predicted_marks = round(float(max(0, min(100, predicted_marks))), 2)

# Look up the column for each class instead of assuming the order
class_list = [int(c) for c in pass_model.classes_]
probabilities = pass_model.predict_proba(sample_student)[0]
fail_probability = probabilities[class_list.index(0)] * 100
pass_probability = probabilities[class_list.index(1)] * 100

# Final result is decided by the predicted marks (same rule as the website)
predicted_result = "PASS" if predicted_marks >= PASS_MARK else "FAIL"

print("\n===== SAMPLE STUDENT PREDICTION =====")
print("Attendance: 85%")
print("Study Hours: 4 per day")
print("Predicted Marks:", predicted_marks)
print("Pass Probability:", round(pass_probability, 2), "%")
print("Fail Probability:", round(fail_probability, 2), "%")
print("Predicted Result:", predicted_result, f"(marks >= {PASS_MARK} -> PASS)")
