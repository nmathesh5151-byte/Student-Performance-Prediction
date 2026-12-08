import json
import math
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

# Folder that contains this file (so the app works from any directory)
BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

# Needed by Flask for flash messages. Change it if you ever deploy this app.
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")

# SQLite database file (created automatically). Tests can change this path.
app.config["DATABASE"] = str(BASE_DIR / "predictions.db")

PASS_MARK = 40  # Predicted marks >= 40 means PASS

# ==========================================
# LOAD TRAINED ML MODELS
# ==========================================

mark_model = None
pass_model = None
model_error = None
model_info = None

try:
    mark_model = joblib.load(BASE_DIR / "mark_model.pkl")
    pass_model = joblib.load(BASE_DIR / "pass_model.pkl")
except Exception as exc:  # missing or incompatible model files
    model_error = ("Model files could not be loaded. Run 'python train_model.py' first. "
                   f"({type(exc).__name__})")

# Optional info file written by train_model.py (tells which data was used)
try:
    with open(BASE_DIR / "model_info.json", encoding="utf-8") as f:
        model_info = json.load(f)
except (OSError, ValueError):
    model_info = None


# ==========================================
# DATABASE HELPERS (SQLite)
# ==========================================

def get_connection():
    """Open a connection to the SQLite database."""
    conn = sqlite3.connect(app.config["DATABASE"])
    conn.row_factory = sqlite3.Row  # lets us read columns by name
    return conn


def init_db():
    """Create the predictions table if it does not exist yet."""
    with closing(get_connection()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at       TEXT    NOT NULL,
                attendance       REAL    NOT NULL,
                study_hours      REAL    NOT NULL,
                predicted_marks  REAL    NOT NULL,
                pass_probability REAL    NOT NULL,
                fail_probability REAL    NOT NULL,
                result           TEXT    NOT NULL
            )
            """
        )


def save_prediction(p):
    """Save one prediction. Returns True on success, False on any database error."""
    try:
        init_db()  # safe to call every time; also recreates a deleted database
        with closing(get_connection()) as conn, conn:
            conn.execute(
                """
                INSERT INTO predictions
                    (created_at, attendance, study_hours, predicted_marks,
                     pass_probability, fail_probability, result)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    p["attendance"], p["study_hours"], p["marks"],
                    p["pass_probability"], p["fail_probability"], p["result"],
                ),
            )
        return True
    except sqlite3.Error:
        return False


def load_history(limit=None):
    """Return saved predictions (newest first) and an error message if any."""
    try:
        init_db()
        query = "SELECT * FROM predictions ORDER BY id DESC"
        params = ()
        if limit:
            query += " LIMIT ?"
            params = (limit,)
        with closing(get_connection()) as conn:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
        return rows, None
    except sqlite3.Error:
        return [], "The prediction history could not be read from the database."


# ==========================================
# PREDICTION LOGIC
# ==========================================

def parse_number(raw_value, field_name, low, high):
    """Convert form text to a number and check it is inside [low, high]."""
    if raw_value is None or str(raw_value).strip() == "":
        raise ValueError(f"{field_name} is required.")
    try:
        number = float(raw_value)
    except ValueError:
        raise ValueError(f"{field_name} must be a number.")
    if not math.isfinite(number):  # rejects 'nan' and 'inf'
        raise ValueError(f"{field_name} must be a real number.")
    if not low <= number <= high:
        raise ValueError(f"{field_name} must be between {low} and {high}.")
    return number


def make_prediction(attendance, study_hours):
    """Run both models and return a dictionary with all results."""
    student_data = pd.DataFrame({
        "Attendance": [attendance],
        "Study_Hours": [study_hours],
    })

    # Predict marks and keep them between 0 and 100
    marks = float(mark_model.predict(student_data)[0])
    marks = round(max(0.0, min(100.0, marks)), 2)

    # Probabilities: find each class's column from classes_ instead of
    # assuming the order (class 0 = FAIL, class 1 = PASS)
    class_list = [int(c) for c in pass_model.classes_]
    probabilities = pass_model.predict_proba(student_data)[0]
    pass_probability = float(probabilities[class_list.index(1)] * 100)
    fail_probability = float(probabilities[class_list.index(0)] * 100)

    # FINAL result comes from the predicted marks, so it always matches
    # the marks shown on screen.
    result = "PASS" if marks >= PASS_MARK else "FAIL"

    # The classifier can lean the other way near the 40-mark boundary.
    # We do not hide that; we show a note instead.
    classifier_disagrees = (pass_probability >= 50) != (result == "PASS")

    return {
        "attendance": attendance,
        "study_hours": study_hours,
        "marks": marks,
        "pass_probability": round(pass_probability, 2),
        "fail_probability": round(fail_probability, 2),
        "result": result,
        "classifier_disagrees": classifier_disagrees,
    }


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None
    warning = None

    if request.method == "POST":
        try:
            if model_error:
                raise ValueError(model_error)

            attendance = parse_number(request.form.get("attendance"), "Attendance", 0, 100)
            study_hours = parse_number(request.form.get("study_hours"), "Study hours", 0, 24)

            prediction = make_prediction(attendance, study_hours)

            # Save to history. A database problem must not hide the prediction.
            if not save_prediction(prediction):
                warning = "Prediction shown, but it could not be saved to the history database."

        except ValueError as e:
            error = str(e)

    # Last 10 saved predictions (oldest first) for the trend chart
    recent, _ = load_history(limit=10)
    recent.reverse()

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        warning=warning,
        recent=recent,
        pass_mark=PASS_MARK,
        model_info=model_info,
        form_values=request.form if request.method == "POST" else {},
    )


@app.route("/history")
def history():
    rows, db_error = load_history()
    return render_template("history.html", rows=rows, db_error=db_error, model_info=model_info)


@app.route("/history/clear", methods=["POST"])
def clear_history():
    """Delete ALL saved predictions (only when the user confirms and submits)."""
    try:
        init_db()
        with closing(get_connection()) as conn, conn:
            conn.execute("DELETE FROM predictions")
        flash("Prediction history cleared.", "success")
    except sqlite3.Error:
        flash("History could not be cleared because of a database error.", "error")
    return redirect(url_for("history"))


# Create the database and table when the app starts (if missing)
try:
    init_db()
except sqlite3.Error:
    pass  # save/load functions handle database problems safely


if __name__ == "__main__":
    app.run(debug=True)
