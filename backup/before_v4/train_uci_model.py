"""
train_uci_model.py
------------------
Trains and evaluates models on the REAL UCI Student Performance data
(dataset/uci_student_performance/, CC BY 4.0, see SOURCE_AND_LICENSE.md).

This is a separate, honest real-data experiment. It is NOT connected to the website
form, because the UCI data has no attendance percentage, no daily study hours and no
Python/Java/ML/AI/Data Science marks (see the README).

For EACH subject file (Mathematics, Portuguese) separately it predicts the final grade G3
(scale 0-20) and pass/fail (G3 >= 10, the pass mark used by the dataset's authors) from:

  Variant A "habits only" : studytime, absences, failures
  Variant B "+ earlier grades": the same plus G1 and G2 (much stronger, but needs prior marks)

Each subject is split on its own (80/20, seed 42), because 382 students appear in both
files and mixing the files would leak the same student into train and test.

Usage:
    python train_uci_model.py
    python train_uci_model.py --out-dir some_folder
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset" / "uci_student_performance"

FILES = {"Mathematics": ("student-mat.csv", 395), "Portuguese": ("student-por.csv", 649)}
EXPECTED_COLUMNS = 33
RANDOM_SEED = 42
TEST_SIZE = 0.20
PASS_GRADE = 10          # G3 >= 10 is a pass on the 0-20 scale

VARIANTS = {
    "A: habits only (studytime, absences, failures)": ["studytime", "absences", "failures"],
    "B: habits + earlier grades (G1, G2)": ["studytime", "absences", "failures", "G1", "G2"],
}


def load_subject(name):
    """Load one subject file and check it against the documented size."""
    filename, expected_rows = FILES[name]
    df = pd.read_csv(DATA_DIR / filename, sep=";")
    if len(df) != expected_rows or df.shape[1] != EXPECTED_COLUMNS:
        raise ValueError(f"{filename}: expected {expected_rows} rows x {EXPECTED_COLUMNS} columns, got {df.shape}")
    if df.isnull().any().any():
        raise ValueError(f"{filename}: unexpected missing values")
    return df


def evaluate(df, features):
    """Split first, then fit. Returns a dictionary of honest test-set metrics."""
    X, y = df[features], df["G3"]
    y_pass = (y >= PASS_GRADE).astype(int)

    X_train, X_test, y_train, y_test, p_train, p_test = train_test_split(
        X, y, y_pass, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_pass)

    models = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                               random_state=RANDOM_SEED, n_jobs=1),
    }
    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    out = {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "models": {}}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 0, 20)
        cm = confusion_matrix(p_test, (pred >= PASS_GRADE).astype(int), labels=[0, 1])
        cv_pred = np.clip(cross_val_predict(model, X_train, y_train, cv=kfold), 0, 20)
        out["models"][name] = {
            "test_mae": round(float(mean_absolute_error(y_test, pred)), 3),
            "test_r2": round(float(r2_score(y_test, pred)), 3),
            "pass_fail_accuracy": round(float(accuracy_score(p_test, (pred >= PASS_GRADE).astype(int))), 4),
            "confusion_matrix": cm.tolist(),        # rows = actual FAIL/PASS, cols = predicted FAIL/PASS
            "cv_mae_on_train": round(float(mean_absolute_error(y_train, cv_pred)), 3),
        }
    out["majority_class_accuracy"] = round(float(max(p_test.mean(), 1 - p_test.mean())), 4)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate models on the real UCI student data.")
    parser.add_argument("--out-dir", default=str(BASE_DIR))
    args = parser.parse_args(argv)

    if not all((DATA_DIR / f).exists() for f, _ in FILES.values()):
        print("UCI files not found in", DATA_DIR)
        return 1

    results = {"trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "random_seed": RANDOM_SEED,
               "source": "UCI Student Performance (Cortez, 2008), CC BY 4.0", "subjects": {}}

    print("=" * 64)
    print("REAL DATA: UCI Student Performance (CC BY 4.0), G3 on a 0-20 scale")
    print("=" * 64)
    for subject in FILES:
        df = load_subject(subject)
        print(f"\n{subject}: {len(df)} rows x {df.shape[1]} columns, "
              f"{int((df['G3'] >= PASS_GRADE).sum())} pass / {int((df['G3'] < PASS_GRADE).sum())} fail (G3 >= {PASS_GRADE})")
        results["subjects"][subject] = {"rows": int(len(df)), "variants": {}}
        for variant, features in VARIANTS.items():
            res = evaluate(df, features)
            results["subjects"][subject]["variants"][variant] = res
            print(f"\n  Variant {variant}")
            print(f"  train {res['train_rows']} / test {res['test_rows']} rows | "
                  f"always-guess-majority accuracy {res['majority_class_accuracy'] * 100:.1f}%")
            print(f"  {'Model':<20}{'MAE':>7}{'R2':>8}{'Pass/fail acc':>15}")
            for name, m in res["models"].items():
                print(f"  {name:<20}{m['test_mae']:>7.2f}{m['test_r2']:>8.3f}{m['pass_fail_accuracy'] * 100:>14.1f}%")

    print("\nHOW TO READ THIS")
    print("- MAE is in grade points on a 0-20 scale. R2 near 0 means the inputs explain almost nothing.")
    print("- Variant A (study time, absences, failures) is the fair test for 'habits predict marks'.")
    print("- Variant B looks accurate mainly because G1/G2 are earlier grades of the same subject.")
    print("- Data: two Portuguese secondary schools. Results do not transfer to university CS students.")
    print("- This is NOT used by the website (no attendance %, daily hours or CS subject marks in this data).")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "uci_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved:", out_dir / "uci_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
