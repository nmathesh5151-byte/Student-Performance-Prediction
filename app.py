import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

from estimate_features import to_model_features
from analysis import (
    PASS_MARK,
    SUBJECTS,
    analyze_marks,
    build_recommendations,
    parse_number,  # noqa: F401  (re-exported so older code/tests can still import it from app)
    validate_student_form,
)

# Folder that contains this file (so the app works from any directory)
BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

# Needed by Flask for flash messages. Change it if you ever deploy this app.
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")

# SQLite database file (created automatically). Tests can change this path.
app.config["DATABASE"] = str(BASE_DIR / "predictions.db")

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


def load_subject_model(directory):
    """
    Load the OPTIONAL five-subject model made by train_subject_model.py.
    Returns (model, info, error). All three are None when the model simply
    has not been trained, which is a normal situation.
    """
    directory = Path(directory)
    model_file = directory / "subject_model.pkl"
    info_file = directory / "subject_model_info.json"
    if not model_file.exists() or not info_file.exists():
        return None, None, None
    try:
        model = joblib.load(model_file)
        with open(info_file, encoding="utf-8") as f:
            info = json.load(f)
        expected = [column for _, _, column in SUBJECTS]
        if info.get("targets") != expected:
            return None, None, "The subject model does not match the five subjects. Retrain it."
        return model, info, None
    except Exception as exc:
        return None, None, f"The subject model could not be loaded ({type(exc).__name__}). Retrain it."


subject_model, subject_info, subject_model_error = load_subject_model(BASE_DIR)


# ==========================================
# DATABASE HELPERS (SQLite)
# ==========================================

# Columns added in the second version of the app (older databases get them automatically)
NEW_COLUMNS = {
    "student_name": "TEXT",
    "roll_number": "TEXT",
    "actual_marks": "TEXT",        # JSON text of the five actual marks
    "actual_total": "REAL",
    "actual_percentage": "REAL",
    "actual_status": "TEXT",
    "actual_grade": "TEXT",
}


def get_connection():
    """Open a connection to the SQLite database."""
    conn = sqlite3.connect(app.config["DATABASE"])
    conn.row_factory = sqlite3.Row  # lets us read columns by name
    return conn


def init_db():
    """Create the predictions table if needed, and add any missing newer columns."""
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
        # Upgrade an older table without losing its rows
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(predictions)")}
        for column, column_type in NEW_COLUMNS.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {column} {column_type}")


def save_prediction(p):
    """Save one report. Returns True on success, False on any database error."""
    analysis = p.get("analysis")
    try:
        init_db()  # safe to call every time; also recreates a deleted database
        with closing(get_connection()) as conn, conn:
            conn.execute(
                """
                INSERT INTO predictions
                    (created_at, attendance, study_hours, predicted_marks,
                     pass_probability, fail_probability, result,
                     student_name, roll_number,
                     actual_marks, actual_total, actual_percentage,
                     actual_status, actual_grade)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    p["attendance"], p["study_hours"], p["marks"],
                    p["pass_probability"], p["fail_probability"], p["result"],
                    p.get("student_name"), p.get("roll_number"),
                    json.dumps({s["key"]: s["marks"] for s in analysis["subjects"]}) if analysis else None,
                    analysis["total"] if analysis else None,
                    analysis["percentage"] if analysis else None,
                    analysis["status"] if analysis else None,
                    analysis["grade"] if analysis else None,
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
        for row in rows:  # turn the stored JSON text back into a dictionary
            try:
                row["actual_marks_dict"] = json.loads(row["actual_marks"]) if row.get("actual_marks") else None
            except ValueError:
                row["actual_marks_dict"] = None
        return rows, None
    except sqlite3.Error:
        return [], "The prediction history could not be read from the database."


# ==========================================
# PREDICTION LOGIC (ML ESTIMATES)
# ==========================================

def make_prediction(attendance, study_hours):
    """
    Run the overall-marks and pass/fail models. Returns a dictionary (an ESTIMATE, not an exam mark).

    The models were trained on the real UCI dataset, which has a weekly study-time band but no
    attendance percentage, so only study_hours is converted into a model input
    (see estimate_features.py). Attendance is kept in the result for display and suggestions.
    """
    student_data = to_model_features(study_hours)

    # Predict marks and keep them between 0 and 100
    marks = float(mark_model.predict(student_data)[0])
    marks = round(max(0.0, min(100.0, marks)), 2)

    # Probabilities: find each class's column from classes_ instead of
    # assuming the order (class 0 = FAIL, class 1 = PASS)
    class_list = [int(c) for c in pass_model.classes_]
    probabilities = pass_model.predict_proba(student_data)[0]
    pass_probability = float(probabilities[class_list.index(1)] * 100)
    fail_probability = float(probabilities[class_list.index(0)] * 100)

    # FINAL estimated result comes from the predicted marks, so it always
    # matches the marks shown on screen.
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
        "is_estimate": True,  # always an ML estimate, never an actual exam result
    }


def predict_subjects(attendance, study_hours):
    """
    Estimated marks for the five subjects, as {subject_key: marks}.
    Returns None when the optional subject model has not been trained.
    """
    if subject_model is None:
        return None
    student_data = pd.DataFrame({"Attendance": [attendance], "Study_Hours": [study_hours]})
    values = subject_model.predict(student_data)[0]
    return {
        key: round(float(max(0.0, min(100.0, value))), 1)
        for (key, _, _), value in zip(SUBJECTS, values)
    }


def build_subject_rows(analysis, estimates):
    """Combine ACTUAL and ESTIMATED marks per subject (either side may be missing)."""
    rows = []
    for key, label, _ in SUBJECTS:
        actual = None
        if analysis:
            actual = next(s["marks"] for s in analysis["subjects"] if s["key"] == key)
        estimate = estimates[key] if estimates else None
        rows.append({
            "key": key,
            "label": label,
            "actual": actual,
            "estimate": estimate,
            "difference": round(actual - estimate, 1) if actual is not None and estimate is not None else None,
        })
    return rows


@app.route("/", methods=["GET", "POST"])
def home():

    report = None
    error = None
    warning = None

    if request.method == "POST":
        try:
            if model_error:
                raise ValueError(model_error)

            clean = validate_student_form(request.form)

            # 1) ML estimate of overall marks and pass/fail (an ESTIMATE)
            prediction = make_prediction(clean["attendance"], clean["study_hours"])

            # 2) Analysis of the ACTUAL marks the user typed (if any)
            analysis = analyze_marks(clean["marks"]) if clean["marks"] else None

            # 3) Optional ML estimates for each subject
            estimates = predict_subjects(clean["attendance"], clean["study_hours"])

            # 4) Advice built from the real input values
            recommendations = build_recommendations(
                clean["attendance"], clean["study_hours"], analysis, prediction["marks"])

            report = {
                "student_name": clean["student_name"],
                "roll_number": clean["roll_number"],
                "attendance": clean["attendance"],
                "study_hours": clean["study_hours"],
                "prediction": prediction,
                "analysis": analysis,
                "subject_rows": build_subject_rows(analysis, estimates),
                "has_estimates": estimates is not None,
                "recommendations": recommendations,
            }

            # Save to history. A database problem must not hide the report.
            record = dict(prediction)
            record.update(student_name=clean["student_name"], roll_number=clean["roll_number"],
                          analysis=analysis)
            if not save_prediction(record):
                warning = "Report shown, but it could not be saved to the history database."

        except ValueError as e:
            error = str(e)

    # Last 10 saved predictions (oldest first) for the trend chart
    recent, _ = load_history(limit=10)
    recent.reverse()
    recent = [{"id": r["id"], "predicted_marks": r["predicted_marks"], "result": r["result"]} for r in recent]

    return render_template(
        "index.html",
        report=report,
        error=error,
        warning=warning,
        recent=recent,
        pass_mark=PASS_MARK,
        subjects=SUBJECTS,
        model_info=model_info,
        subject_info=subject_info,
        subject_model_error=subject_model_error,
        form_values=request.form if request.method == "POST" else {},
    )


@app.route("/history")
def history():
    rows, db_error = load_history()
    return render_template("history.html", rows=rows, db_error=db_error, model_info=model_info,
                           subjects=SUBJECTS)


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
