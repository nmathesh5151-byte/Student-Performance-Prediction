import sys
from pathlib import Path

import pandas as pd

# Folder that contains this script (so it works from any directory)
BASE_DIR = Path(__file__).resolve().parent

REAL_FILE = BASE_DIR / "dataset" / "students.csv"
DEMO_FILE = BASE_DIR / "dataset" / "students_demo_synthetic.csv"

# Choose the dataset: command-line path > real file > synthetic demo file
if len(sys.argv) > 1:
    data_file = Path(sys.argv[1])
elif REAL_FILE.exists():
    data_file = REAL_FILE
else:
    data_file = DEMO_FILE
    print("WARNING: dataset/students.csv not found.")
    print("         Showing the SYNTHETIC DEMO dataset (not real students).\n")

print("Dataset file:", data_file)

# Load student dataset
# sep=None lets pandas detect commas or semicolons (the UCI files use semicolons)
df = pd.read_csv(data_file, sep=None, engine="python")

# Display dataset
print("\n===== STUDENT DATASET =====")
print(df)

# Display number of students
print("\nTotal Students:", len(df))

# Display column names
print("\nColumns:", list(df.columns))

# Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Dataset statistics
print("\n===== DATA SUMMARY =====")
print(df.describe())

# Extra check: how many pass / fail (Marks >= 40)?
if "Marks" in df.columns:
    n_pass = int((df["Marks"] >= 40).sum())
    print("\n===== PASS / FAIL COUNT (Marks >= 40) =====")
    print("Pass:", n_pass, " Fail:", len(df) - n_pass)
