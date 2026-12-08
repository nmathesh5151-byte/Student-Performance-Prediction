"""
Automated tests for the Flask app.
Run from the project folder with:   python -m unittest discover -s tests -v

Each test uses its own temporary SQLite file, so your real
predictions.db is never touched.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as app_module  # noqa: E402


from estimate_features import PassProbabilityModel  # noqa: E402


class FixedMarks:
    """Stand-in marks model that always predicts the same marks (tests only)."""
    def __init__(self, marks):
        self.marks = marks

    def predict(self, X):
        return np.array([self.marks] * len(X))


class use_estimate:
    """Temporarily make the app's marks model predict a fixed value (tests only)."""
    def __init__(self, marks, slope=0.14):
        self.marks, self.slope = marks, slope

    def __enter__(self):
        self.old = (app_module.mark_model, app_module.pass_model)
        fixed = FixedMarks(self.marks)
        app_module.mark_model, app_module.pass_model = fixed, PassProbabilityModel(fixed, self.slope)

    def __exit__(self, *exc):
        app_module.mark_model, app_module.pass_model = self.old


class AppTestCase(unittest.TestCase):

    def setUp(self):
        # Fresh temporary database for every test
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        os.remove(self.db_path)
        app_module.app.config["DATABASE"] = self.db_path
        app_module.app.config["TESTING"] = True
        app_module.init_db()
        self.client = app_module.app.test_client()

    def tearDown(self):
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def predict(self, attendance, hours, **extra):
        data = {"student_name": "Test Student", "roll_number": "R-1",
                "attendance": attendance, "study_hours": hours}
        data.update(extra)
        return self.client.post("/", data=data)

    # ---------- pages and navigation ----------

    def test_home_page_loads_with_history_link(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn('href="/history"', html)
        self.assertIn("Analyse student", html)

    def test_history_page_loads_and_links_back(self):
        r = self.client.get("/history")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn("No predictions saved yet", html)
        self.assertIn('href="/"', html)

    def test_static_files_are_served(self):
        for path in ["/static/style.css", "/static/js/charts.js", "/static/vendor/chart.umd.js"]:
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, path)
            resp.close()

    # ---------- normal predictions ----------

    def test_pass_case(self):
        with use_estimate(60):
            html = self.predict(90, 6).get_data(as_text=True)
        self.assertIn("badge-pass", html)
        self.assertIn("Estimated PASS", html)
        self.assertNotIn("badge-fail", html)

    def test_fail_case(self):
        with use_estimate(25):
            html = self.predict(30, 1).get_data(as_text=True)
        self.assertIn("badge-fail", html)
        self.assertIn("Estimated FAIL", html)
        self.assertNotIn("badge-pass", html)

    def test_fail_estimate_has_fail_probability_above_50(self):
        with use_estimate(25):
            p = app_module.make_prediction(30, 1)
        self.assertEqual(p["result"], "FAIL")
        self.assertGreater(p["fail_probability"], 50)
        self.assertLess(p["pass_probability"], 50)
        self.assertFalse(p["classifier_disagrees"])
        self.assertTrue(p["is_estimate"])

    def test_exactly_40_marks_is_pass_with_50_percent(self):
        with use_estimate(40):
            p = app_module.make_prediction(50, 3)
        self.assertEqual(p["result"], "PASS")
        self.assertEqual((p["pass_probability"], p["fail_probability"]), (50.0, 50.0))
        with use_estimate(39.99):
            p = app_module.make_prediction(50, 3)
        self.assertEqual(p["result"], "FAIL")
        self.assertLess(p["pass_probability"], 50)

    def test_real_model_never_contradicts_itself_across_all_inputs(self):
        for attendance in (0, 40, 75, 100):
            for hours in [h / 4 for h in range(0, 97)]:      # 0 to 24 in steps of 0.25
                p = app_module.make_prediction(attendance, hours)
                self.assertEqual(p["result"], "PASS" if p["marks"] >= 40 else "FAIL")
                self.assertTrue(0 <= p["pass_probability"] <= 100)
                self.assertTrue(0 <= p["fail_probability"] <= 100)
                self.assertAlmostEqual(p["pass_probability"] + p["fail_probability"], 100, delta=0.011)
                self.assertEqual(p["pass_probability"] >= 50, p["result"] == "PASS")
                self.assertFalse(p["classifier_disagrees"])

    def test_result_always_matches_marks_over_a_grid(self):
        """Result must be PASS exactly when predicted marks >= 40; probabilities sum to 100."""
        for attendance in range(0, 101, 10):
            for hours in [0, 1, 2, 3, 4, 6, 8, 12, 24]:
                p = app_module.make_prediction(attendance, hours)
                self.assertTrue(0 <= p["marks"] <= 100)
                self.assertEqual(p["result"], "PASS" if p["marks"] >= 40 else "FAIL",
                                 (attendance, hours, p))
                self.assertAlmostEqual(p["pass_probability"] + p["fail_probability"], 100, delta=0.05)

    def test_boundary_inputs_accepted_and_clamped(self):
        for a, h in [(0, 0), (100, 24), (0, 24), (100, 0)]:
            r = self.predict(a, h)
            self.assertEqual(r.status_code, 200)
            self.assertNotIn("notice-error", r.get_data(as_text=True))
        with use_estimate(150):                    # above 100 -> clamped to 100
            self.assertEqual(app_module.make_prediction(100, 24)["marks"], 100.0)
        with use_estimate(-20):                    # below 0 -> clamped to 0
            self.assertEqual(app_module.make_prediction(0, 0)["marks"], 0.0)

    def test_probabilities_mapped_by_class_label(self):
        """Even if the model lists classes as [1, 0], PASS probability must use class 1."""
        class FakeMarks:
            def predict(self, X):
                return np.array([55.0])

        class FakePass:
            classes_ = np.array([1, 0])  # reversed on purpose
            def predict_proba(self, X):
                return np.array([[0.9, 0.1]])  # column 0 = class 1 (PASS)

        old = (app_module.mark_model, app_module.pass_model)
        app_module.mark_model, app_module.pass_model = FakeMarks(), FakePass()
        try:
            p = app_module.make_prediction(80, 4)
        finally:
            app_module.mark_model, app_module.pass_model = old
        self.assertEqual(p["pass_probability"], 90.0)
        self.assertEqual(p["fail_probability"], 10.0)

    def test_disagreement_note_when_classifier_leans_other_way(self):
        class FakeMarks:
            def predict(self, X):
                return np.array([41.0])  # marks say PASS

        class FakePass:
            classes_ = np.array([0, 1])
            def predict_proba(self, X):
                return np.array([[0.6, 0.4]])  # classifier says 40% pass

        old = (app_module.mark_model, app_module.pass_model)
        app_module.mark_model, app_module.pass_model = FakeMarks(), FakePass()
        try:
            r = self.predict(50, 2)
        finally:
            app_module.mark_model, app_module.pass_model = old
        html = r.get_data(as_text=True)
        self.assertIn("badge-pass", html)          # marks decide
        self.assertIn("leans the other way", html)  # and the page explains it
        self.assertIn("40.0%", html)                # pass probability still shown separately
        self.assertIn("60.0%", html)

    # ---------- validation ----------

    def test_invalid_inputs_rejected_and_not_saved(self):
        bad = [
            ("-1", "5"), ("101", "5"), ("50", "-0.1"), ("50", "24.1"),
            ("abc", "5"), ("50", "xyz"), ("", "5"), ("50", ""),
            ("nan", "5"), ("50", "inf"), ("   ", "5"),
        ]
        for a, h in bad:
            r = self.predict(a, h)
            self.assertEqual(r.status_code, 200, (a, h))
            self.assertIn("notice-error", r.get_data(as_text=True), (a, h))
        rows, _ = app_module.load_history()
        self.assertEqual(rows, [])

    def test_missing_fields_do_not_crash(self):
        r = self.client.post("/", data={})
        self.assertEqual(r.status_code, 200)
        self.assertIn("is required", r.get_data(as_text=True))

    def test_specific_error_messages(self):
        self.assertIn("Attendance must be between 0 and 100",
                      self.predict(150, 3).get_data(as_text=True))
        self.assertIn("Study hours must be between 0 and 24",
                      self.predict(80, 30).get_data(as_text=True))

    # ---------- history (SQLite) ----------

    def test_database_and_table_created_automatically(self):
        os.remove(self.db_path)
        self.assertFalse(os.path.exists(self.db_path))
        r = self.predict(75, 3)           # should recreate db + table and save
        self.assertEqual(r.status_code, 200)
        rows, err = app_module.load_history()
        self.assertIsNone(err)
        self.assertEqual(len(rows), 1)

    def test_prediction_saved_and_displayed_in_history(self):
        with use_estimate(60):
            self.predict(88, 5)
        with use_estimate(25):
            self.predict(25, 1)
        rows, _ = app_module.load_history()
        self.assertEqual(len(rows), 2)
        newest = rows[0]
        self.assertEqual(newest["attendance"], 25)
        self.assertEqual(newest["result"], "FAIL")
        for key in ["id", "created_at", "attendance", "study_hours", "predicted_marks",
                    "pass_probability", "fail_probability", "result"]:
            self.assertIn(key, newest)

        html = self.client.get("/history").get_data(as_text=True)
        self.assertIn("badge-pass", html)
        self.assertIn("badge-fail", html)
        self.assertIn("2 saved", html)

    def test_get_request_does_not_save(self):
        self.client.get("/")
        rows, _ = app_module.load_history()
        self.assertEqual(rows, [])

    def test_clear_history(self):
        self.predict(88, 5)
        self.assertEqual(len(app_module.load_history()[0]), 1)
        r = self.client.post("/history/clear", follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        self.assertIn("Prediction history cleared", r.get_data(as_text=True))
        self.assertEqual(app_module.load_history()[0], [])

    def test_clear_button_has_confirmation_and_only_shows_with_data(self):
        self.assertNotIn("Clear history", self.client.get("/history").get_data(as_text=True))
        self.predict(88, 5)
        html = self.client.get("/history").get_data(as_text=True)
        self.assertIn("confirm(", html)
        self.assertIn("Clear history", html)

    def test_clear_history_rejects_get(self):
        self.assertEqual(self.client.get("/history/clear").status_code, 405)

    def test_no_automatic_deletion(self):
        for i in range(30):
            self.predict(50 + i, 3)
        self.assertEqual(len(app_module.load_history()[0]), 30)

    def test_database_error_is_handled_safely(self):
        # Point the database at a folder that does not exist -> sqlite errors
        app_module.app.config["DATABASE"] = os.path.join(tempfile.gettempdir(), "no_such_dir_xyz", "x.db")
        r = self.predict(80, 4)
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn("badge-", html)                         # prediction still shown
        self.assertIn("could not be saved", html)             # user is told
        h = self.client.get("/history")
        self.assertEqual(h.status_code, 200)
        self.assertIn("could not be read", h.get_data(as_text=True))
        c = self.client.post("/history/clear", follow_redirects=True)
        self.assertEqual(c.status_code, 200)
        self.assertIn("database error", c.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
