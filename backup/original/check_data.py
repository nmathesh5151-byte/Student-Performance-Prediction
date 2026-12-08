import pandas as pd

# Load student dataset
df = pd.read_csv("dataset/students.csv")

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