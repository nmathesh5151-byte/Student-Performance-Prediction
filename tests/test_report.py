"""
Tests for the student report: actual marks, ML estimates, history with student
details, database upgrade, and the optional five-subject model.

NOTE ABOUT THE SUBJECT-MODEL TEST DATA
No real dataset with the five subjects exists, so the test below builds a small
table of RANDOM NUMBERS in memory ("TEST FIXTURE ONLY"). It exists purely to check
that the training code and the website work. It is saved only in a temporary folder,
is deleted afterwards, and is never used to train any model that ships with the project.
"""

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as app_module  # noqa: E402
import train_subject_model  # noqa: E402

FULL = {"python": "80", "machine_learning": "70", "java": "60",
        "artificial_intelligence": "50", "data_science": "90"}


class ReportTestCase(unittest.TestCase):

    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        os.remove(self.db_path)
        app_module.app.config["DATABASE"] = self.db_path
        app_module.app.config["TESTING"] = True
        app_module.init_db()
        self.client = app_module.app.test_client()
        self._saved_subject = (app_module.subject_model, app_module.subject_info)
        app_module.subject_model, app_module.subject_info = None, None

    def tearDown(self):
        app_module.subject_model, app_module.subject_info = self._saved_subject
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def analyse(self, name="Asha Kumar", roll="CS-017", att="85", hrs="4", **marks):
        data = {"student_name": name, "roll_number": roll, "attendance": att, "study_hours": hrs}
        data.update(marks)
        return self.client.post("/", data=data)

    # ---------- actual marks in the report ----------

    def test_report_with_actual_marks(self):
        html = self.analyse(**FULL).get_data(as_text=True)
        self.assertNotIn("notice-error", html)
        self.assertIn("Asha Kumar", html)
        self.assertIn("CS-017", html)
        self.assertIn(">350<", html)              # total
        self.assertIn("/ 500 total marks", html)
        self.assertIn("70 / 100", html)           # average
        self.assertIn("Grade B+", html)           # 70% -> B+
        self.assertIn('class="badge badge-pass">PASS<', html)      # actual PASS badge
        self.assertIn("Subject-wise performance", html)
        self.assertIn("Weak subjects", html)
        self.assertIn("Personalised improvement suggestions", html)

    def test_actual_fail_when_one_subject_below_40(self):
        m = dict(FULL, java="35")
        html = self.analyse(**m).get_data(as_text=True)
        self.assertIn('class="badge badge-fail">FAIL<', html)
        self.assertIn("Below 40 in: Java", html)
        self.assertIn("Grade F", html)

    def test_actual_and_estimate_are_labelled_separately(self):
        html = self.analyse(**FULL).get_data(as_text=True)
        self.assertIn("tag-actual", html)
        self.assertIn("tag-estimate", html)
        self.assertIn("Estimated ", html)
        self.assertIn("ML estimate (overall)", html)
        self.assertIn("Actual result", html)

    def test_without_marks_no_actual_numbers_are_invented(self):
        html = self.analyse().get_data(as_text=True)
        self.assertIn("No actual marks were entered", html)
        self.assertNotIn("total marks", html)
        self.assertNotIn("Grade ", html)
        self.assertIn("Estimated ", html)         # the ML estimate still appears
        self.assertIn("not available", html)      # subject estimates need a trained model
        rows, _ = app_module.load_history()
        self.assertIsNone(rows[0]["actual_total"])

    def test_partial_marks_show_clear_error_and_save_nothing(self):
        m = dict(FULL, java="")
        html = self.analyse(**m).get_data(as_text=True)
        self.assertIn("notice-error", html)
        self.assertIn("Missing: Java", html)
        self.assertEqual(app_module.load_history()[0], [])

    def test_out_of_range_marks_rejected(self):
        for bad in ["101", "-1", "abc"]:
            html = self.analyse(**dict(FULL, python=bad)).get_data(as_text=True)
            self.assertIn("notice-error", html, bad)
            self.assertIn("Python marks", html, bad)
        self.assertEqual(app_module.load_history()[0], [])

    def test_form_values_kept_after_error(self):
        html = self.analyse(name="Ravi", att="150").get_data(as_text=True)
        self.assertIn('value="Ravi"', html)
        self.assertIn('value="150"', html)

    def test_name_and_roll_required_and_escaped(self):
        self.assertIn("Student name is required", self.analyse(name="").get_data(as_text=True))
        self.assertIn("Roll number is required", self.analyse(roll="").get_data(as_text=True))
        html = self.analyse(name="<script>alert(1)</script>").get_data(as_text=True)
        self.assertIn("notice-error", html)
        self.assertNotIn("<script>alert(1)</script>", html)

    # ---------- history ----------

    def test_history_stores_and_shows_student_and_actual_marks(self):
        self.analyse(**FULL)
        self.analyse(name="Ravi Shah", roll="CS-018", att="40", hrs="1")   # no marks
        rows, _ = app_module.load_history()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["student_name"], "Asha Kumar")
        self.assertEqual(rows[1]["actual_total"], 350)
        self.assertEqual(rows[1]["actual_status"], "PASS")
        self.assertEqual(rows[1]["actual_grade"], "B+")
        self.assertEqual(rows[1]["actual_marks_dict"]["java"], 60)
        self.assertEqual(rows[0]["student_name"], "Ravi Shah")
        self.assertIsNone(rows[0]["actual_marks_dict"])
        html = self.client.get("/history").get_data(as_text=True)
        self.assertIn("Asha Kumar", html)
        self.assertIn("Ravi Shah", html)
        self.assertIn("Python 80", html)
        self.assertIn("No actual marks entered", html)
        self.assertIn("ML estimate", html)

    def test_old_database_is_upgraded_without_losing_rows(self):
        os.remove(self.db_path)
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, attendance REAL NOT NULL,
            study_hours REAL NOT NULL, predicted_marks REAL NOT NULL, pass_probability REAL NOT NULL,
            fail_probability REAL NOT NULL, result TEXT NOT NULL)""")
        conn.execute("INSERT INTO predictions VALUES (1,'2026-01-01 10:00:00',80,4,55.5,90,10,'PASS')")
        conn.commit()
        conn.close()
        html = self.client.get("/history").get_data(as_text=True)   # triggers the upgrade
        self.assertEqual(self.client.get("/history").status_code, 200)
        self.assertIn("55.50", html)
        self.analyse(**FULL)
        rows, err = app_module.load_history()
        self.assertIsNone(err)
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[1]["student_name"])           # old row kept, new columns empty
        self.assertEqual(rows[0]["student_name"], "Asha Kumar")
        self.assertIn("—", self.client.get("/history").get_data(as_text=True))

    def test_requested_text_removals(self):
        """The five requested text sections are gone; everything else stays."""
        for page in (self.client.get("/"), self.analyse(**FULL)):
            html = page.get_data(as_text=True)
            for removed in ["Demo models", "synthetic", "How to read the report", "Pass rules",
                            "Overall estimate uses a demo model", "Recent estimated marks</h3>",
                            "Last 10 saved reports", "separates <strong>actual marks</strong>"]:
                self.assertNotIn(removed, html, removed)
            self.assertIn("Student performance analysis", html)        # title stays
            self.assertIn("Analyse student", html)                      # form stays
            self.assertIn('id="trendChart"', html)                      # the chart itself stays
        html = self.analyse(**FULL).get_data(as_text=True)
        for kept in ["Print report", "ML estimate (overall)", "Actual result", "Weak subjects",
                     "Subject-wise performance", "Personalised improvement suggestions",
                     "Pass probability", "Fail probability", "tag-estimate", "tag-actual"]:
            self.assertIn(kept, html, kept)
        self.assertIn('href="/history"', html)

    def test_page_data_json_is_valid(self):
        html = self.analyse(**FULL).get_data(as_text=True)
        block = html.split('id="page-data" type="application/json">')[1].split("</script>")[0]
        data = json.loads(block)
        self.assertEqual(len(data["subjects"]), 5)
        self.assertEqual(data["subjects"][0]["actual"], 80)
        self.assertIsNone(data["subjects"][0]["estimate"])
        self.assertEqual(data["pass_mark"], 40)
        empty = json.loads(self.client.get("/").get_data(as_text=True)
                           .split('id="page-data" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(empty["subjects"], [])
        self.assertIsNone(empty["estimate"])


class SubjectModelTests(unittest.TestCase):
    """Uses a TEST FIXTURE of random numbers (see the note at the top of this file)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        n = 300
        att = rng.uniform(40, 100, n).round()
        hrs = rng.uniform(0.5, 8, n).round(1)
        data = {"Attendance": att, "Study_Hours": hrs}
        for i, col in enumerate(train_subject_model.TARGETS):
            data[col] = np.clip(0.4 * att + (2 + i) * hrs + rng.normal(0, 5, n), 0, 100).round()
        cls.csv = Path(cls.tmp.name) / "test_fixture_synthetic.csv"
        pd.DataFrame(data).to_csv(cls.csv, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_refuses_when_dataset_missing_and_creates_nothing(self):
        out = Path(self.tmp.name) / "none"
        code = train_subject_model.main(["--data", str(Path(self.tmp.name) / "nope.csv"), "--out-dir", str(out)])
        self.assertEqual(code, 1)
        self.assertFalse(out.exists())

    def test_refuses_wrong_columns_and_too_few_rows(self):
        bad = Path(self.tmp.name) / "bad.csv"
        pd.DataFrame({"Attendance": [1], "Marks": [2]}).to_csv(bad, index=False)
        self.assertEqual(train_subject_model.main(["--data", str(bad), "--out-dir", self.tmp.name]), 1)
        small = Path(self.tmp.name) / "small.csv"
        pd.read_csv(self.csv).head(20).to_csv(small, index=False)
        self.assertEqual(train_subject_model.main(["--data", str(small), "--out-dir", self.tmp.name]), 1)

    def test_training_saves_model_and_honest_info(self):
        out = Path(self.tmp.name) / "model_out"
        code = train_subject_model.main(["--data", str(self.csv), "--out-dir", str(out)])
        self.assertEqual(code, 0)
        info = json.loads((out / "subject_model_info.json").read_text())
        self.assertTrue(info["synthetic_data"])            # flagged because of the file name
        self.assertEqual(info["targets"], train_subject_model.TARGETS)
        self.assertEqual(info["train_rows"] + info["test_rows"], 300)
        self.assertEqual(info["random_seed"], 42)
        for key in ("test_mae", "test_r2", "baseline_mae", "pass_fail_accuracy", "per_subject"):
            self.assertIn(key, info)
        self.assertEqual(len(info["per_subject"]), 5)

        # The website can load and use it
        model, loaded_info, err = app_module.load_subject_model(out)
        self.assertIsNone(err)
        old = (app_module.subject_model, app_module.subject_info)
        app_module.subject_model, app_module.subject_info = model, loaded_info
        try:
            est = app_module.predict_subjects(90, 6)
            self.assertEqual(list(est), [k for k, _, _ in app_module.SUBJECTS])
            self.assertTrue(all(0 <= v <= 100 for v in est.values()))
            self.assertGreater(app_module.predict_subjects(95, 8)["python"],
                               app_module.predict_subjects(45, 1)["python"])
            rows = app_module.build_subject_rows(app_module.analyze_marks(
                {k: 60 for k, _, _ in app_module.SUBJECTS}), est)
            self.assertAlmostEqual(rows[0]["difference"], round(60 - est["python"], 1))

            client = app_module.app.test_client()
            fd, db = tempfile.mkstemp(suffix=".db")
            os.close(fd)
            os.remove(db)
            app_module.app.config["DATABASE"] = db
            html = client.post("/", data={"student_name": "A B", "roll_number": "1", "attendance": "90",
                                          "study_hours": "6", "python": "70", "machine_learning": "70",
                                          "java": "70", "artificial_intelligence": "70",
                                          "data_science": "70"}).get_data(as_text=True)
            self.assertIn("Estimated marks", html)
            self.assertIn("Actual minus estimate", html)
            if os.path.exists(db):
                os.remove(db)
        finally:
            app_module.subject_model, app_module.subject_info = old

    def test_out_of_range_values_are_refused_not_silently_fixed(self):
        base = pd.read_csv(self.csv)
        cases = {"Attendance": 101, "Study_Hours": 25, "Python": 120, "Java": -1}
        for column, value in cases.items():
            bad = base.copy()
            bad.loc[0, column] = value
            path = Path(self.tmp.name) / f"range_{column}.csv"
            bad.to_csv(path, index=False)
            out = Path(self.tmp.name) / f"range_out_{column}"
            self.assertEqual(train_subject_model.main(["--data", str(path), "--out-dir", str(out)]), 1, column)
            self.assertFalse(out.exists(), column)

    def test_duplicates_are_removed_and_reported(self):
        dup = pd.concat([pd.read_csv(self.csv), pd.read_csv(self.csv).head(10)], ignore_index=True)
        path = Path(self.tmp.name) / "dups.csv"
        dup.to_csv(path, index=False)
        out = Path(self.tmp.name) / "dups_out"
        self.assertEqual(train_subject_model.main(["--data", str(path), "--out-dir", str(out)]), 0)
        info = json.loads((out / "subject_model_info.json").read_text())
        self.assertEqual(info["duplicates_removed"], 10)
        self.assertEqual(info["records"], 300)

    def test_missing_values_dropped_and_text_values_handled(self):
        messy = pd.read_csv(self.csv).astype(object)
        messy.loc[0, "Python"] = None
        messy.loc[1, "Java"] = "abc"
        path = Path(self.tmp.name) / "messy.csv"
        messy.to_csv(path, index=False)
        out = Path(self.tmp.name) / "messy_out"
        self.assertEqual(train_subject_model.main(["--data", str(path), "--out-dir", str(out)]), 0)
        self.assertEqual(json.loads((out / "subject_model_info.json").read_text())["records"], 298)

    def test_three_candidate_models_compared_and_rmse_reported(self):
        out = Path(self.tmp.name) / "cmp_out"
        train_subject_model.main(["--data", str(self.csv), "--out-dir", str(out)])
        info = json.loads((out / "subject_model_info.json").read_text())
        self.assertIn(info["model"], ["Linear Regression", "Random Forest (MultiOutputRegressor)",
                                       "Extra Trees (MultiOutputRegressor)"])
        self.assertIn("test_rmse", info)
        for subject in info["per_subject"].values():
            for key in ("mae", "rmse", "r2", "baseline_mae", "pass_fail_accuracy"):
                self.assertIn(key, subject)
            self.assertGreaterEqual(subject["rmse"], subject["mae"])

    def test_mismatched_subject_model_is_rejected(self):
        out = Path(self.tmp.name) / "mismatch"
        out.mkdir()
        (out / "subject_model.pkl").write_bytes(b"not a model")
        (out / "subject_model_info.json").write_text(json.dumps({"targets": ["x"]}))
        model, info, err = app_module.load_subject_model(out)
        self.assertIsNone(model)
        self.assertIsNotNone(err)

    def test_missing_subject_model_is_normal(self):
        self.assertEqual(app_module.load_subject_model(Path(self.tmp.name) / "empty"), (None, None, None))


if __name__ == "__main__":
    unittest.main()
