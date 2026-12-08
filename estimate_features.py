"""
estimate_features.py
--------------------
Shared by train_model.py (training) and app.py (website) so both use EXACTLY the
same feature mapping. It connects what the website asks for with what the real
UCI Student Performance dataset actually contains.

What the dataset has                 What the website asks for       How they are connected
-----------------------------------  ------------------------------  ---------------------------------------
studytime: WEEKLY hours, 4 bands     Daily study hours               weekly = daily x 7, then put in the band
  1 = under 2 h, 2 = 2-5 h,
  3 = 5-10 h, 4 = over 10 h
absences: a COUNT of absences        Attendance percentage           NOT connected (see below)

Attendance is NOT used by the ML estimate. The dataset has no attendance percentage,
and an absence count cannot be converted to a percentage without knowing the total
number of classes (the dataset does not say). Testing also showed that absences adds
no predictive value on this data. Attendance is still collected and used for the
written suggestions; it just does not change the ML estimate.

Everything the models output is an ESTIMATE, never an actual exam mark.
"""

import numpy as np
import pandas as pd

PASS_MARK = 40            # estimated marks >= 40 means PASS (same rule as the website)
GRADE_TO_MARKS = 5        # UCI grades are 0-20; x5 turns them into 0-100 marks
MODEL_FEATURES = ["studytime"]


def studytime_band(daily_hours):
    """Convert DAILY study hours into the dataset's WEEKLY study-time band (1-4)."""
    weekly = float(daily_hours) * 7
    if weekly < 2:
        return 1
    if weekly <= 5:
        return 2
    if weekly <= 10:
        return 3
    return 4


def to_model_features(study_hours):
    """Build the one-row table the models expect from the website's daily study hours."""
    return pd.DataFrame({"studytime": [studytime_band(study_hours)]})


class PassProbabilityModel:
    """
    Pass/fail probabilities that always agree with the estimated marks.

    P(pass) = 1 / (1 + exp(-slope * (estimated_marks - 40)))

    * At exactly 40 marks the probability is exactly 50%, above 40 it is above 50%,
      below 40 it is below 50%. So PASS/FAIL (marks >= 40) and the probabilities can
      never contradict each other.
    * 'slope' is the single number learned from real data (train_model.py).
    * Pass and fail probabilities always add up to 100%.

    It follows scikit-learn's predict_proba / classes_ convention (class 0 = FAIL,
    class 1 = PASS) so the rest of the app can use it like a normal classifier.
    """

    classes_ = np.array([0, 1])

    def __init__(self, mark_model, slope):
        self.mark_model = mark_model
        self.slope = float(slope)

    def predict_proba(self, X):
        marks = np.round(np.clip(self.mark_model.predict(X), 0, 100), 2)  # same rounding as the app
        pass_probability = 1.0 / (1.0 + np.exp(-self.slope * (marks - PASS_MARK)))
        return np.column_stack([1.0 - pass_probability, pass_probability])
