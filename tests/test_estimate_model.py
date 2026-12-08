"""
Tests for the overall-marks ESTIMATE: feature mapping, probability consistency,
and the real-data training script (train_model.py).
Run with:   python -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import estimate_features as ef  # noqa: E402
import train_model as tm  # noqa: E402
import app as app_module  # noqa: E402


class FeatureMappingTests(unittest.TestCase):

    def test_daily_hours_map_to_the_documented_weekly_bands(self):
        # weekly = daily x 7; bands: <2 h, 2-5 h, 5-10 h, >10 h per week
        cases = [(0, 1), (0.2, 1), (0.28, 1), (0.29, 2), (0.71, 2), (0.72, 3), (1.42, 3), (1.43, 4), (3, 4), (24, 4)]
        for daily, band in cases:
            self.assertEqual(ef.studytime_band(daily), band, daily)

    def test_bands_never_decrease_with_more_study(self):
        bands = [ef.studytime_band(h / 10) for h in range(0, 241)]
        self.assertEqual(bands, sorted(bands))

    def test_model_input_uses_only_what_the_dataset_has(self):
        frame = ef.to_model_features(3)
        self.assertEqual(list(frame.columns), ["studytime"])
        self.assertNotIn("Attendance", frame.columns)
        self.assertEqual(ef.MODEL_FEATURES, ["studytime"])


class PassProbabilityModelTests(unittest.TestCase):

    class Fixed:
        def __init__(self, marks):
            self.marks = marks

        def predict(self, X):
            return np.array([self.marks] * len(X))

    def proba(self, marks, slope=0.14):
        return ef.PassProbabilityModel(self.Fixed(marks), slope).predict_proba(pd.DataFrame({"studytime": [2]}))[0]

    def test_classes_follow_sklearn_convention(self):
        self.assertEqual(list(ef.PassProbabilityModel.classes_), [0, 1])

    def test_exactly_50_percent_at_the_pass_mark(self):
        fail, passed = self.proba(40)
        self.assertEqual((round(fail, 6), round(passed, 6)), (0.5, 0.5))

    def test_above_40_leans_pass_below_40_leans_fail(self):
        for marks in (40.01, 41, 55, 99):
            fail, passed = self.proba(marks)
            self.assertGreater(passed, 0.5, marks)
            self.assertLess(fail, 0.5, marks)
        for marks in (39.99, 39, 25, 0):
            fail, passed = self.proba(marks)
            self.assertLess(passed, 0.5, marks)
            self.assertGreater(fail, 0.5, marks)

    def test_probabilities_always_valid_and_sum_to_one(self):
        for marks in np.linspace(-50, 150, 81):
            fail, passed = self.proba(marks)
            self.assertTrue(0 <= fail <= 1 and 0 <= passed <= 1)
            self.assertAlmostEqual(fail + passed, 1.0, places=12)

    def test_more_marks_never_lower_the_pass_probability(self):
        values = [self.proba(m)[1] for m in range(0, 101)]
        self.assertEqual(values, sorted(values))

    def test_marks_are_clipped_to_0_100_before_use(self):
        self.assertEqual(self.proba(500)[1], self.proba(100)[1])
        self.assertEqual(self.proba(-500)[1], self.proba(0)[1])


class ShippedModelTests(unittest.TestCase):
    """Checks the model files that ship with the project."""

    @classmethod
    def setUpClass(cls):
        cls.info = json.loads((ROOT / "model_info.json").read_text())

    def test_trained_on_real_data_only(self):
        self.assertFalse(self.info["synthetic_data"])
        self.assertIn("UCI", self.info["data_file"])
        self.assertEqual(self.info["records"], 1044)

    def test_documents_the_attendance_limitation_and_estimate_status(self):
        self.assertFalse(self.info["attendance_used"])
        self.assertEqual(self.info["model_inputs"], ["studytime"])
        self.assertTrue(self.info["outputs_are_estimates_not_exam_results"])

    def test_metrics_are_present_and_honestly_flagged(self):
        for key in ("test_mae", "test_rmse", "test_r2", "baseline_mae", "pass_fail_accuracy",
                    "majority_class_accuracy", "brier", "brier_baseline", "feature_check_cv"):
            self.assertIn(key, self.info)
        if self.info["test_r2"] < 0.10:
            self.assertTrue(self.info["weak_signal"])      # a weak model must be flagged as weak

    def test_saved_models_load_and_match_the_app(self):
        mark = joblib.load(ROOT / "mark_model.pkl")
        passm = joblib.load(ROOT / "pass_model.pkl")
        self.assertIsInstance(passm, ef.PassProbabilityModel)
        frame = ef.to_model_features(3)
        self.assertEqual(list(mark.feature_names_in_), ["studytime"])
        p = app_module.make_prediction(80, 3)
        self.assertEqual(p["marks"], round(float(np.clip(mark.predict(frame)[0], 0, 100)), 2))

    def test_attendance_does_not_change_the_estimate(self):
        a = app_module.make_prediction(10, 3)
        b = app_module.make_prediction(100, 3)
        self.assertEqual((a["marks"], a["pass_probability"]), (b["marks"], b["pass_probability"]))
        self.assertNotEqual(a["attendance"], b["attendance"])     # but attendance is still carried along

    def test_estimate_is_labelled_as_estimate(self):
        self.assertTrue(app_module.make_prediction(80, 3)["is_estimate"])


class TrainingScriptTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out1, cls.out2 = Path(cls.tmp.name) / "run1", Path(cls.tmp.name) / "run2"
        tm.main(["--out-dir", str(cls.out1)])
        tm.main(["--out-dir", str(cls.out2)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, folder):
        info = json.loads((folder / "model_info.json").read_text())
        info.pop("trained_at")
        return info

    def test_training_is_reproducible(self):
        self.assertEqual(self.load(self.out1), self.load(self.out2))
        m1, m2 = joblib.load(self.out1 / "mark_model.pkl"), joblib.load(self.out2 / "mark_model.pkl")
        self.assertEqual((m1.coef_.tolist(), m1.intercept_), (m2.coef_.tolist(), m2.intercept_))

    def test_output_matches_shipped_files(self):
        shipped = json.loads((ROOT / "model_info.json").read_text())
        shipped.pop("trained_at")
        self.assertEqual(shipped, self.load(self.out1))

    def test_data_is_real_pooled_and_target_scaled(self):
        data = tm.load_real_data()
        self.assertEqual(len(data), 1044)
        self.assertEqual(set(data["subject"]), {"Mathematics", "Portuguese"})
        self.assertTrue((data["marks"] == data["G3"] * 5).all())
        self.assertTrue(data["marks"].between(0, 100).all())

    def test_split_keeps_each_student_on_one_side(self):
        from sklearn.model_selection import GroupShuffleSplit
        data = tm.load_real_data()
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=tm.TEST_SIZE, random_state=tm.RANDOM_SEED)
                           .split(data, groups=data["group"]))
        self.assertEqual(set(data["group"].iloc[train]) & set(data["group"].iloc[test]), set())
        self.assertEqual(len(train) + len(test), 1044)

    def test_no_target_or_grade_columns_used_as_inputs(self):
        for banned in ("G1", "G2", "G3", "marks", "absences"):
            self.assertNotIn(banned, tm.MODEL_FEATURES)

    def test_saved_pass_model_is_consistent_over_all_hours(self):
        mark = joblib.load(self.out1 / "mark_model.pkl")
        passm = joblib.load(self.out1 / "pass_model.pkl")
        for hours in np.arange(0, 24.01, 0.25):
            frame = ef.to_model_features(hours)
            marks = round(float(np.clip(mark.predict(frame)[0], 0, 100)), 2)
            fail, passed = passm.predict_proba(frame)[0]
            self.assertEqual(marks >= 40, passed >= 0.5)
            self.assertAlmostEqual(fail + passed, 1.0, places=12)

    def test_slope_is_positive(self):
        self.assertGreater(json.loads((self.out1 / "model_info.json").read_text())["pass_slope"], 0)


if __name__ == "__main__":
    unittest.main()
