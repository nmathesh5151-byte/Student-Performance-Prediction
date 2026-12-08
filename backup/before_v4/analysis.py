"""
analysis.py
-----------
Pure Python helpers (no Flask, no ML) used by app.py:

  * validate_student_form()  - checks everything the user typed
  * analyze_marks()          - total / average / percentage / grade / pass-fail
  * build_recommendations()  - advice generated from the real input values

Everything here works on ACTUAL numbers typed by the user. Machine-learning
estimates are handled separately in app.py and are never mixed into these results.
"""

import math
import re

# ==========================================
# SETTINGS (change these numbers to change the rules)
# ==========================================

# (form field / key, label shown on screen, CSV column name for the ML model)
SUBJECTS = [
    ("python", "Python", "Python"),
    ("machine_learning", "Machine Learning", "Machine_Learning"),
    ("java", "Java", "Java"),
    ("artificial_intelligence", "Artificial Intelligence", "Artificial_Intelligence"),
    ("data_science", "Data Science", "Data_Science"),
]

PASS_MARK = 40            # a subject is passed with 40 or more out of 100
WEAK_BELOW = 50           # a subject below 50 is treated as a weak subject
STRONG_FROM = 75          # a subject of 75 or more is treated as a strong subject
ATTENDANCE_TARGET = 75    # commonly used minimum attendance (%)
MAX_TOTAL = 100 * len(SUBJECTS)   # 500

# Grade bands (percentage -> grade). Checked from the top.
GRADE_BANDS = [(90, "A+"), (80, "A"), (70, "B+"), (60, "B"), (50, "C"), (40, "D")]


# ==========================================
# VALIDATION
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


def clean_name(raw_name):
    """Check the student name: letters, spaces and . ' - only, 1-60 characters."""
    name = " ".join((raw_name or "").split())  # trims and collapses spaces
    if not name:
        raise ValueError("Student name is required.")
    if len(name) > 60:
        raise ValueError("Student name must be 60 characters or fewer.")
    if not all(ch.isalpha() or ch in " .'-" for ch in name) or not any(ch.isalpha() for ch in name):
        raise ValueError("Student name may contain only letters, spaces, dots, apostrophes and hyphens.")
    return name


def clean_roll(raw_roll):
    """Check the roll number: letters, digits and - _ . / space, 1-20 characters."""
    roll = " ".join((raw_roll or "").split())
    if not roll:
        raise ValueError("Roll number is required.")
    if len(roll) > 20:
        raise ValueError("Roll number must be 20 characters or fewer.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _./-]*", roll):
        raise ValueError("Roll number may contain only letters, digits, spaces and - _ . /")
    return roll


def validate_student_form(form):
    """
    Validate the whole form. Returns a dictionary of clean values.
    Raises ValueError with a readable message on the first problem.

    'marks' is None when the user left all five subject boxes empty.
    """
    name = clean_name(form.get("student_name"))
    roll = clean_roll(form.get("roll_number"))
    attendance = parse_number(form.get("attendance"), "Attendance", 0, 100)
    study_hours = parse_number(form.get("study_hours"), "Study hours", 0, 24)

    # Subject marks: either all five are filled in, or all five are empty
    raw = {key: (form.get(key) or "").strip() for key, _, _ in SUBJECTS}
    filled = [key for key, value in raw.items() if value != ""]

    marks = None
    if filled:
        if len(filled) < len(SUBJECTS):
            missing = [label for key, label, _ in SUBJECTS if raw[key] == ""]
            raise ValueError("Enter marks for all five subjects, or leave all five empty. "
                             "Missing: " + ", ".join(missing) + ".")
        marks = {}
        for key, label, _ in SUBJECTS:
            marks[key] = parse_number(raw[key], f"{label} marks", 0, 100)

    return {
        "student_name": name,
        "roll_number": roll,
        "attendance": attendance,
        "study_hours": study_hours,
        "marks": marks,
    }


# ==========================================
# ACTUAL MARKS ANALYSIS
# ==========================================

def subject_band(marks):
    """Describe one subject mark in words."""
    if marks >= STRONG_FROM:
        return "Strong"
    if marks >= 60:
        return "Good"
    if marks >= WEAK_BELOW:
        return "Fair"
    if marks >= PASS_MARK:
        return "Weak"
    return "Failing"


def grade_for(percentage, status):
    """Letter grade from the percentage. A failed student always gets F."""
    if status == "FAIL":
        return "F"
    for minimum, grade in GRADE_BANDS:
        if percentage >= minimum:
            return grade
    return "F"


def analyze_marks(marks):
    """
    marks: dict like {"python": 80, "machine_learning": 70, ...} (actual marks).

    PASS rule: every subject must be at least PASS_MARK (40).
    (Because each subject is out of 100, average marks and overall percentage
    are the same number; both are shown because both were requested.)
    """
    subjects = []
    for key, label, _ in SUBJECTS:
        value = round(float(marks[key]), 2)
        subjects.append({
            "key": key,
            "label": label,
            "marks": value,
            "band": subject_band(value),
            "passed": value >= PASS_MARK,
            "is_weak": value < WEAK_BELOW,
            "is_strong": value >= STRONG_FROM,
        })

    total = round(sum(s["marks"] for s in subjects), 2)
    average = round(total / len(subjects), 2)
    percentage = round(total / MAX_TOTAL * 100, 2)

    failed = [s["label"] for s in subjects if not s["passed"]]
    status = "FAIL" if failed else "PASS"

    # Weak subjects, lowest first
    weak = sorted((s for s in subjects if s["is_weak"]), key=lambda s: s["marks"])
    strong = sorted((s for s in subjects if s["is_strong"]), key=lambda s: -s["marks"])

    highest = max(subjects, key=lambda s: s["marks"])
    lowest = min(subjects, key=lambda s: s["marks"])

    return {
        "subjects": subjects,
        "total": total,
        "max_total": MAX_TOTAL,
        "average": average,
        "percentage": percentage,
        "status": status,
        "failed_subjects": failed,
        "grade": grade_for(percentage, status),
        "weak": weak,
        "strong": strong,
        "highest": highest,
        "lowest": lowest,
    }


# ==========================================
# PERSONALISED RECOMMENDATIONS
# ==========================================

# Subject-specific advice: (when the subject is FAILING, when it is weak but passing)
SUBJECT_TIPS = {
    "python": (
        "Rebuild the basics first: syntax, loops, functions, lists and dictionaries. "
        "Write and run a few small programs every day.",
        "Practise more coding problems and debugging. Build one small project to apply what you know.",
    ),
    "machine_learning": (
        "Revise the maths behind it (basic statistics, linear algebra) and the core ideas: "
        "training vs testing data, overfitting and simple models like linear and logistic regression.",
        "Implement algorithms with scikit-learn on small datasets and practise explaining evaluation "
        "metrics such as accuracy, MAE and R2.",
    ),
    "java": (
        "Go back to object-oriented basics: classes, objects, inheritance, interfaces and exceptions. "
        "Write programs by hand to build confidence.",
        "Practise collections, exception handling and writing complete programs. Solve previous exam questions.",
    ),
    "artificial_intelligence": (
        "Start with the fundamentals: search algorithms, knowledge representation and basic problem solving. "
        "Make short notes with worked examples.",
        "Practise worked examples on search and logic, and revise earlier question papers.",
    ),
    "data_science": (
        "Revise basic statistics and learn data handling with pandas step by step: loading, cleaning, grouping.",
        "Practise end-to-end mini analyses (clean, explore, visualise) and revise statistics concepts.",
    ),
}


def _num(value):
    """Format a number without useless trailing zeros (85.0 -> 85)."""
    return f"{value:g}"


def build_recommendations(attendance, study_hours, analysis=None, estimated_marks=None):
    """
    Build advice from the real input values.

    attendance, study_hours : numbers typed by the user
    analysis                : result of analyze_marks() or None if no actual marks were entered
    estimated_marks         : ML estimate of overall marks (used only when there are no actual marks)

    Returns a list of dictionaries: {"area", "level", "text"}
    level is "alert" (needs action), "info" (suggestion) or "good" (positive).
    """
    tips = []

    def add(area, level, text):
        tips.append({"area": area, "level": level, "text": text})

    # ----- attendance -----
    if attendance < 60:
        add("Attendance", "alert",
            f"Your attendance is {_num(attendance)}%, far below the commonly required {ATTENDANCE_TARGET}%. "
            "Make attending every class your first priority, and ask your teachers how to catch up on missed lessons.")
    elif attendance < ATTENDANCE_TARGET:
        gap = ATTENDANCE_TARGET - attendance
        add("Attendance", "alert",
            f"Your attendance is {_num(attendance)}%, which is {_num(round(gap, 1))} points below the "
            f"{ATTENDANCE_TARGET}% target. Attend classes regularly and avoid unnecessary absences to close the gap.")
    elif attendance < 90:
        add("Attendance", "info",
            f"Your attendance of {_num(attendance)}% meets the {ATTENDANCE_TARGET}% target. "
            "Keep it up, and aim for 90% or more for the best results.")
    else:
        add("Attendance", "good",
            f"Excellent attendance ({_num(attendance)}%). Keep attending regularly.")

    # ----- daily study hours -----
    if study_hours < 1:
        add("Study time", "alert",
            f"You study only {_num(study_hours)} hour(s) a day. Increase gradually: add about 30 minutes a day, "
            "build up to 2-3 hours, and follow a written weekly study schedule.")
    elif study_hours < 2:
        add("Study time", "alert",
            f"{_num(study_hours)} hours of study a day is low. Raise it gradually (15-30 minutes more each week) "
            "towards 2-3 hours a day, using a fixed daily timetable.")
    elif study_hours < 4:
        add("Study time", "info",
            f"You study {_num(study_hours)} hours a day. Keep a regular schedule and spend the time on active "
            "practice (solving problems, self-testing) rather than only re-reading.")
    elif study_hours <= 8:
        add("Study time", "good",
            f"{_num(study_hours)} hours of daily study is a healthy amount. Keep a steady routine.")
    else:
        add("Study time", "info",
            f"{_num(study_hours)} hours a day is very high. Make sure you include breaks, sleep and exercise; "
            "the quality of study matters more than the number of hours.")

    # ----- actual marks -----
    if analysis is not None:
        pct = analysis["percentage"]

        # Subject-specific advice for each weak subject (lowest first, at most 3 shown)
        for subject in analysis["weak"][:3]:
            fail_tip, weak_tip = SUBJECT_TIPS[subject["key"]]
            if not subject["passed"]:
                add(subject["label"], "alert",
                    f"You scored {_num(subject['marks'])}/100 in {subject['label']}, below the pass mark of "
                    f"{PASS_MARK}. {fail_tip}")
            else:
                add(subject["label"], "info",
                    f"You scored {_num(subject['marks'])}/100 in {subject['label']}, which is a weak area "
                    f"(below {WEAK_BELOW}). {weak_tip}")

        if len(analysis["weak"]) > 3:
            extra = ", ".join(s["label"] for s in analysis["weak"][3:])
            add("Other weak subjects", "info", f"Also give extra time to: {extra}.")

        # Overall performance
        if analysis["status"] == "FAIL":
            failed = ", ".join(analysis["failed_subjects"])
            add("Overall result", "alert",
                f"Your overall percentage is {_num(pct)}%, but you are below the pass mark in: {failed}. "
                "Make a revision timetable, solve practice questions and previous papers, and focus your "
                "preparation on these subjects first.")
        elif pct < 60:
            add("Overall result", "info",
                f"Your overall percentage is {_num(pct)}%. A passing result, but there is room to improve: "
                "revise regularly and attempt practice questions every week.")
        elif pct < STRONG_FROM:
            add("Overall result", "good",
                f"A good overall percentage of {_num(pct)}%. Revise your weaker subjects to move into the 75%+ range.")
        elif not analysis["weak"]:
            add("Overall result", "good",
                f"Outstanding work: {_num(pct)}% overall with no weak subject. To maintain this, keep revising "
                "regularly, try harder problems and consider helping classmates, which strengthens your own understanding.")
        else:
            add("Overall result", "good",
                f"Very good overall percentage ({_num(pct)}%). Keep it up and work on your weakest subject "
                f"({analysis['lowest']['label']}).")

        # Good attendance does not guarantee marks
        if attendance >= ATTENDANCE_TARGET and pct < WEAK_BELOW:
            add("Study method", "info",
                f"Your attendance ({_num(attendance)}%) is fine but your marks are low, so attending class alone "
                "is not enough. Add active practice after each class: exercises, self-tests and asking doubts.")

        # Strong subjects
        if analysis["strong"] and analysis["weak"]:
            names = ", ".join(s["label"] for s in analysis["strong"][:3])
            add("Strengths", "good", f"Your strongest subjects are {names}. Use the same study methods for the weaker ones.")

    # ----- no actual marks: use the ML estimate, clearly labelled -----
    elif estimated_marks is not None:
        if estimated_marks < PASS_MARK:
            add("ML estimate", "info",
                f"The ML estimate for these inputs is about {_num(round(estimated_marks, 1))} marks, which is below "
                f"the pass mark of {PASS_MARK}. This is only an estimate, not an actual result, but it suggests "
                "improving attendance and study time. Enter actual subject marks for a full analysis.")
        else:
            add("ML estimate", "info",
                f"The ML estimate for these inputs is about {_num(round(estimated_marks, 1))} marks. This is only "
                "an estimate, not an actual result. Enter actual subject marks for a full analysis.")

    return tips
