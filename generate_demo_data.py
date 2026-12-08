"""
generate_demo_data.py
---------------------
Creates a SYNTHETIC (computer-generated, NOT real) demo dataset so the
project can be trained and tested when the real dataset/students.csv is
not available.

!!! None of these rows are real students. !!!

The numbers come from a made-up rule (marks rise with attendance and study
hours, plus random noise) using a fixed random seed, so running this script
always produces exactly the same file.

Output: dataset/students_demo_synthetic.csv
Usage : python generate_demo_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "dataset" / "students_demo_synthetic.csv"

SEED = 2024          # fixed seed -> reproducible file
N_RECORDS = 120      # number of synthetic rows


def main():
    rng = np.random.default_rng(SEED)

    # Random inputs inside realistic ranges
    attendance = rng.uniform(40, 100, N_RECORDS).round(0)
    study_hours = rng.uniform(0.5, 8, N_RECORDS).round(1)

    # Made-up relationship + random noise (this is an assumption, not a fact)
    noise = rng.normal(0, 6, N_RECORDS)
    marks = 0.55 * attendance + 4.5 * study_hours - 8 + noise
    marks = np.clip(marks, 0, 100).round(0)

    df = pd.DataFrame({
        "Attendance": attendance.astype(int),
        "Study_Hours": study_hours,
        "Marks": marks.astype(int),
    })

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    n_pass = int((df["Marks"] >= 40).sum())
    print(f"Wrote {len(df)} SYNTHETIC rows to {OUTPUT_FILE}")
    print(f"Pass (>=40): {n_pass}   Fail (<40): {len(df) - n_pass}")
    print("Reminder: this data is artificial and not about real students.")


if __name__ == "__main__":
    main()
