"""
Tests for the REAL UCI Student Performance data and train_uci_model.py.
Run with:   python -m unittest discover -s tests -v
"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train_uci_model as t  # noqa: E402

DATA = ROOT / "dataset" / "uci_student_performance"


class UciDatasetTests(unittest.TestCase):

    def test_files_match_documented_size(self):
        for name, (filename, rows) in t.FILES.items():
            df = pd.read_csv(DATA / filename, sep=";")
            self.assertEqual(df.shape, (rows, 33), name)
            self.assertFalse(df.isnull().any().any(), name)
            self.assertTrue(df["G3"].between(0, 20).all(), name)

    def test_checksums_match_record(self):
        for line in (DATA / "SHA256SUMS.txt").read_text().strip().splitlines():
            digest, path = line.split()
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest, path)

    def test_documented_overlap_of_382_students(self):
        m = pd.read_csv(DATA / "student-mat.csv", sep=";")
        p = pd.read_csv(DATA / "student-por.csv", sep=";")
        keys = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
                "Mjob", "Fjob", "reason", "nursery", "internet"]
        self.assertEqual(len(m.merge(p, on=keys)), 382)

    def test_source_and_license_documented(self):
        text = (DATA / "SOURCE_AND_LICENSE.md").read_text()
        for needle in ["CC BY 4.0", "Cortez", "10.24432/C5TG7T", "NOT contain"]:
            self.assertIn(needle, text)

    def test_dataset_has_no_attendance_percent_or_cs_subjects(self):
        cols = [c.lower() for c in pd.read_csv(DATA / "student-por.csv", sep=";", nrows=1).columns]
        for missing in ["attendance", "python", "java", "machine_learning", "data_science"]:
            self.assertNotIn(missing, cols)


class UciTrainingTests(unittest.TestCase):

    def test_no_leakage_in_feature_sets(self):
        for features in t.VARIANTS.values():
            self.assertNotIn("G3", features)                  # the target is never an input
        self.assertNotIn("G1", t.VARIANTS["A: habits only (studytime, absences, failures)"])
        self.assertNotIn("G2", t.VARIANTS["A: habits only (studytime, absences, failures)"])

    def test_training_runs_and_reports_honest_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(t.main(["--out-dir", tmp]), 0)
            res = json.loads((Path(tmp) / "uci_results.json").read_text())
        self.assertEqual(res["random_seed"], 42)
        self.assertEqual(res["subjects"]["Mathematics"]["rows"], 395)
        self.assertEqual(res["subjects"]["Portuguese"]["rows"], 649)
        for subject in res["subjects"].values():
            for variant in subject["variants"].values():
                self.assertEqual(variant["train_rows"] + variant["test_rows"], subject["rows"])
                self.assertEqual(set(variant["models"]), {"Mean baseline", "Linear Regression", "Random Forest"})
                self.assertIn("majority_class_accuracy", variant)
                cm = variant["models"]["Random Forest"]["confusion_matrix"]
                self.assertEqual(sum(sum(row) for row in cm), variant["test_rows"])

    def test_results_are_reproducible(self):
        a = t.evaluate(t.load_subject("Portuguese"), t.VARIANTS["B: habits + earlier grades (G1, G2)"])
        b = t.evaluate(t.load_subject("Portuguese"), t.VARIANTS["B: habits + earlier grades (G1, G2)"])
        self.assertEqual(a, b)

    def test_habits_only_model_is_weak_as_expected(self):
        """Honesty check: study time/absences/failures alone should not give high R2."""
        res = t.evaluate(t.load_subject("Mathematics"), t.VARIANTS["A: habits only (studytime, absences, failures)"])
        for name in ("Linear Regression", "Random Forest"):
            self.assertLess(res["models"][name]["test_r2"], 0.5)

    def test_wrong_size_file_is_rejected(self):
        original = t.FILES["Mathematics"]
        t.FILES["Mathematics"] = (original[0], 999)
        try:
            with self.assertRaises(ValueError):
                t.load_subject("Mathematics")
        finally:
            t.FILES["Mathematics"] = original


if __name__ == "__main__":
    unittest.main()


class RealStudentDataFolderTests(unittest.TestCase):
    """The folder for the five-subject real dataset must hold no fabricated data."""

    FOLDER = ROOT / "dataset" / "real_student_data"

    def test_folder_holds_no_data_only_documentation_and_template(self):
        names = sorted(p.name for p in self.FOLDER.iterdir())
        self.assertEqual(names, ["DATASET_SEARCH_REPORT.md", "README.md", "collection_template.csv"])

    def test_template_is_header_only_with_the_seven_columns(self):
        df = pd.read_csv(self.FOLDER / "collection_template.csv")
        self.assertEqual(len(df), 0)
        self.assertEqual(list(df.columns), ["Attendance", "Study_Hours", "Python", "Machine_Learning", "Java",
                                            "Artificial_Intelligence", "Data_Science"])

    def test_report_states_result_and_blocked_hosts_honestly(self):
        text = (self.FOLDER / "DATASET_SEARCH_REPORT.md").read_text()
        for needle in ["none found", "Synthetic", "kaggle.com", "zenodo.org", "no files were downloaded", "700+"]:
            self.assertIn(needle, text)

    def test_five_subject_model_is_not_shipped(self):
        for name in ("subject_model.pkl", "subject_model_info.json", "dataset/students_subjects.csv"):
            self.assertFalse((ROOT / name).exists(), name)
