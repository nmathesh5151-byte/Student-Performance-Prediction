import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, accuracy_score

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/students.csv")

# Inputs (features)
X = df[["Attendance", "Study_Hours"]]

# Target for marks prediction
y_marks = df["Marks"]

# Target for pass/fail classification
y_result = (df["Marks"] >= 40).astype(int)

# ==========================================
# 2. SPLIT DATA FOR TRAINING AND TESTING
# ==========================================

X_train, X_test, y_marks_train, y_marks_test = train_test_split(
    X, y_marks, test_size=0.20, random_state=42
)

# Same split for pass/fail model
X_class_train, X_class_test, y_result_train, y_result_test = train_test_split(
    X, y_result, test_size=0.20, random_state=42, stratify=y_result
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 3. LINEAR REGRESSION - MARKS PREDICTION
# ==========================================

mark_model = LinearRegression()

mark_model.fit(X_train, y_marks_train)

marks_predictions = mark_model.predict(X_test)

mae = mean_absolute_error(y_marks_test, marks_predictions)

print("\n===== LINEAR REGRESSION =====")
print("Mean Absolute Error:", round(mae, 2))

# ==========================================
# 4. LOGISTIC REGRESSION - PASS/FAIL
# ==========================================

pass_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(random_state=42))
])

pass_model.fit(X_class_train, y_result_train)

result_predictions = pass_model.predict(X_class_test)

accuracy = accuracy_score(y_result_test, result_predictions)

print("\n===== LOGISTIC REGRESSION =====")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# ==========================================
# 5. SAVE TRAINED MODELS
# ==========================================

joblib.dump(mark_model, "mark_model.pkl")
joblib.dump(pass_model, "pass_model.pkl")

print("\nModels saved successfully!")
print("Files created: mark_model.pkl and pass_model.pkl")

# ==========================================
# 6. TEST SAMPLE PREDICTION
# ==========================================

sample_student = pd.DataFrame({
    "Attendance": [85],
    "Study_Hours": [4]
})

predicted_marks = mark_model.predict(sample_student)[0]
predicted_marks = max(0, min(100, predicted_marks))

probabilities = pass_model.predict_proba(sample_student)[0]

fail_probability = probabilities[0] * 100
pass_probability = probabilities[1] * 100

predicted_result = "PASS" if pass_probability >= 50 else "FAIL"

print("\n===== SAMPLE STUDENT PREDICTION =====")
print("Attendance: 85%")
print("Study Hours: 4 per day")
print("Predicted Marks:", round(predicted_marks, 2))
print("Pass Probability:", round(pass_probability, 2), "%")
print("Fail Probability:", round(fail_probability, 2), "%")
print("Predicted Result:", predicted_result)