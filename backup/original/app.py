
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained ML models
mark_model = joblib.load("mark_model.pkl")
pass_model = joblib.load("pass_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":
        try:
            attendance = float(request.form["attendance"])
            study_hours = float(request.form["study_hours"])

            if not 0 <= attendance <= 100:
                raise ValueError("Attendance must be between 0 and 100.")

            if not 0 <= study_hours <= 24:
                raise ValueError("Study hours must be between 0 and 24.")

            student_data = pd.DataFrame({
                "Attendance": [attendance],
                "Study_Hours": [study_hours]
            })

            # Predict marks
            marks = mark_model.predict(student_data)[0]
            marks = max(0, min(100, marks))

            # Predict pass/fail probabilities
            probabilities = pass_model.predict_proba(student_data)[0]

            fail_probability = float(probabilities[0] * 100)
            pass_probability = float(probabilities[1] * 100)

            result = "PASS" if pass_probability >= 50 else "FAIL"

            prediction = {
                "attendance": attendance,
                "study_hours": study_hours,
                "marks": round(float(marks), 2),
                "pass_probability": round(pass_probability, 2),
                "fail_probability": round(fail_probability, 2),
                "result": result
            }

        except ValueError as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
