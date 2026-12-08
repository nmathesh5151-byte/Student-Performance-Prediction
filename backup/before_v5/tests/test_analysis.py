"""
Tests for analysis.py: validation, mark calculations, grades and recommendations.
Run with:   python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analysis as a  # noqa: E402


def marks(py=60, ml=60, java=60, ai=60, ds=60):
    return {"python": py, "machine_learning": ml, "java": java,
            "artificial_intelligence": ai, "data_science": ds}


def form(**overrides):
    base = {"student_name": "Asha Kumar", "roll_number": "CS-017",
            "attendance": "80", "study_hours": "3"}
    base.update(overrides)
    return base


FULL_MARKS = {"python": "80", "machine_learning": "70", "java": "60",
              "artificial_intelligence": "50", "data_science": "90"}


class MarksCalculationTests(unittest.TestCase):

    def test_total_average_percentage(self):
        r = a.analyze_marks(marks(80, 70, 60, 50, 90))
        self.assertEqual(r["total"], 350)
        self.assertEqual(r["max_total"], 500)
        self.assertEqual(r["average"], 70)
        self.assertEqual(r["percentage"], 70)

    def test_decimals_are_handled(self):
        r = a.analyze_marks(marks(80.5, 70.25, 60, 50, 90))
        self.assertEqual(r["total"], 350.75)
        self.assertEqual(r["percentage"], 70.15)

    def test_extremes(self):
        top = a.analyze_marks(marks(100, 100, 100, 100, 100))
        self.assertEqual((top["total"], top["percentage"], top["status"], top["grade"]), (500, 100, "PASS", "A+"))
        zero = a.analyze_marks(marks(0, 0, 0, 0, 0))
        self.assertEqual((zero["total"], zero["status"], zero["grade"]), (0, "FAIL", "F"))

    def test_pass_requires_every_subject_at_40(self):
        self.assertEqual(a.analyze_marks(marks(40, 40, 40, 40, 40))["status"], "PASS")
        r = a.analyze_marks(marks(100, 100, 100, 100, 39.99))
        self.assertEqual(r["status"], "FAIL")           # high percentage but one failed subject
        self.assertEqual(r["failed_subjects"], ["Data Science"])
        self.assertEqual(r["grade"], "F")               # grade never contradicts FAIL

    def test_grade_bands(self):
        cases = [(90, "A+"), (89.99, "A"), (80, "A"), (70, "B+"), (60, "B"), (50, "C"), (40, "D")]
        for pct, grade in cases:
            self.assertEqual(a.grade_for(pct, "PASS"), grade, pct)

    def test_weak_and_strong_subjects(self):
        r = a.analyze_marks(marks(80, 49.9, 75, 30, 50))
        self.assertEqual([s["label"] for s in r["weak"]], ["Artificial Intelligence", "Machine Learning"])  # lowest first
        self.assertEqual([s["label"] for s in r["strong"]], ["Python", "Java"])
        self.assertEqual(r["lowest"]["label"], "Artificial Intelligence")
        self.assertEqual(r["highest"]["label"], "Python")

    def test_five_subjects_in_order(self):
        labels = [s["label"] for s in a.analyze_marks(marks())["subjects"]]
        self.assertEqual(labels, ["Python", "Machine Learning", "Java", "Artificial Intelligence", "Data Science"])


class ValidationTests(unittest.TestCase):

    def test_valid_form_without_marks(self):
        c = a.validate_student_form(form())
        self.assertEqual(c["student_name"], "Asha Kumar")
        self.assertEqual(c["roll_number"], "CS-017")
        self.assertEqual((c["attendance"], c["study_hours"]), (80.0, 3.0))
        self.assertIsNone(c["marks"])

    def test_valid_form_with_all_marks(self):
        c = a.validate_student_form(form(**FULL_MARKS))
        self.assertEqual(c["marks"]["data_science"], 90.0)

    def test_name_rules(self):
        for bad in ["", "   ", "12345", "Bob<script>", "A" * 61, "Asha123"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                a.validate_student_form(form(student_name=bad))
        self.assertEqual(a.clean_name("  Mary   O'Neil-Smith Jr.  "), "Mary O'Neil-Smith Jr.")
        self.assertEqual(a.clean_name("Zoë Müller"), "Zoë Müller")

    def test_roll_rules(self):
        for bad in ["", " ", "-abc", "R#1", "X" * 21, "<b>"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                a.validate_student_form(form(roll_number=bad))
        for good in ["17", "CS2024-017", "21/CS/045", "A 12"]:
            self.assertEqual(a.clean_roll(good), good)

    def test_attendance_and_hours_bounds(self):
        for att in ["0", "100"]:
            a.validate_student_form(form(attendance=att))
        for hrs in ["0", "24"]:
            a.validate_student_form(form(study_hours=hrs))
        for bad in [{"attendance": "-1"}, {"attendance": "100.1"}, {"study_hours": "-0.5"},
                    {"study_hours": "24.5"}, {"attendance": "abc"}, {"attendance": "nan"},
                    {"study_hours": "inf"}, {"attendance": ""}]:
            with self.assertRaises(ValueError, msg=str(bad)):
                a.validate_student_form(form(**bad))

    def test_marks_bounds(self):
        for good in ["0", "100", "55.5"]:
            a.validate_student_form(form(**dict(FULL_MARKS, python=good)))
        for bad in ["-1", "100.01", "abc", "nan", "inf"]:
            with self.assertRaises(ValueError, msg=bad) as ctx:
                a.validate_student_form(form(**dict(FULL_MARKS, java=bad)))
            self.assertIn("Java", str(ctx.exception))   # error names the subject

    def test_partial_marks_rejected_with_missing_subjects_named(self):
        partial = dict(FULL_MARKS)
        partial["java"] = ""
        partial["data_science"] = "  "
        with self.assertRaises(ValueError) as ctx:
            a.validate_student_form(form(**partial))
        message = str(ctx.exception)
        self.assertIn("Java", message)
        self.assertIn("Data Science", message)
        self.assertNotIn("Python", message.split("Missing:")[1])


class RecommendationTests(unittest.TestCase):

    def texts(self, *args, **kwargs):
        return " ".join(t["text"] for t in a.build_recommendations(*args, **kwargs))

    def levels(self, area, *args, **kwargs):
        return [t["level"] for t in a.build_recommendations(*args, **kwargs) if t["area"] == area]

    def test_attendance_threshold_is_75(self):
        self.assertEqual(self.levels("Attendance", 74.9, 3), ["alert"])
        self.assertEqual(self.levels("Attendance", 75, 3), ["info"])
        self.assertEqual(self.levels("Attendance", 59, 3), ["alert"])
        self.assertEqual(self.levels("Attendance", 95, 3), ["good"])

    def test_low_attendance_advice_uses_the_actual_value(self):
        self.assertIn("62%", self.texts(62, 3))
        self.assertIn("13 points below", self.texts(62, 3))
        self.assertIn("68%", self.texts(68, 3))

    def test_study_hours_advice_levels_and_values(self):
        self.assertEqual(self.levels("Study time", 90, 0.5), ["alert"])
        self.assertEqual(self.levels("Study time", 90, 1.5), ["alert"])
        self.assertEqual(self.levels("Study time", 90, 3), ["info"])
        self.assertEqual(self.levels("Study time", 90, 5), ["good"])
        self.assertEqual(self.levels("Study time", 90, 12), ["info"])
        low = self.texts(90, 1.5)
        self.assertIn("1.5 hours", low)
        self.assertIn("gradually", low)
        self.assertIn("schedule", self.texts(90, 0.5))

    def test_different_inputs_give_different_advice(self):
        weak = a.analyze_marks(marks(30, 80, 80, 80, 80))
        other = a.analyze_marks(marks(80, 80, 80, 80, 20))
        t1 = self.texts(80, 3, weak)
        t2 = self.texts(80, 3, other)
        self.assertNotEqual(t1, t2)
        self.assertIn("Python", t1)
        self.assertNotIn("Data Science", t1)
        self.assertIn("Data Science", t2)

    def test_subject_specific_tips_for_every_subject(self):
        for key, label, _ in a.SUBJECTS:
            m = marks(80, 80, 80, 80, 80)
            m[key] = 30   # failing
            text = self.texts(80, 3, a.analyze_marks(m))
            self.assertIn(f"{label}", text)
            self.assertIn(a.SUBJECT_TIPS[key][0][:30], text)
            m[key] = 45   # weak but passing -> the other tip
            text = self.texts(80, 3, a.analyze_marks(m))
            self.assertIn(a.SUBJECT_TIPS[key][1][:30], text)

    def test_failing_overall_suggests_revision_and_practice(self):
        text = self.texts(70, 2, a.analyze_marks(marks(30, 35, 50, 45, 38))).lower()
        self.assertIn("revision timetable", text)
        self.assertIn("practice questions", text)
        self.assertIn("focus your preparation", text)

    def test_passing_but_low_overall(self):
        recs = a.build_recommendations(80, 3, a.analyze_marks(marks(52, 55, 51, 58, 54)))
        overall = [t for t in recs if t["area"] == "Overall result"][0]
        self.assertEqual(overall["level"], "info")
        self.assertIn("practice questions", overall["text"])

    def test_good_performance_gets_positive_feedback(self):
        recs = a.build_recommendations(92, 5, a.analyze_marks(marks(85, 90, 80, 88, 92)))
        overall = [t for t in recs if t["area"] == "Overall result"][0]
        self.assertEqual(overall["level"], "good")
        self.assertIn("maintain", overall["text"].lower())
        self.assertFalse([t for t in recs if t["level"] == "alert"])

    def test_good_attendance_but_low_marks_mentions_method(self):
        recs = a.build_recommendations(90, 3, a.analyze_marks(marks(45, 42, 41, 48, 44)))
        self.assertTrue([t for t in recs if t["area"] == "Study method"])

    def test_without_actual_marks_uses_labelled_estimate(self):
        low = self.texts(60, 1, None, estimated_marks=25.3)
        self.assertIn("estimate", low.lower())
        self.assertIn("25.3", low)
        self.assertIn("not an actual result", low)
        high = self.texts(90, 5, None, estimated_marks=70)
        self.assertIn("70", high)

    def test_never_empty_and_has_required_keys(self):
        for att in (0, 50, 75, 100):
            for hrs in (0, 1, 3, 6, 24):
                recs = a.build_recommendations(att, hrs, None, 50)
                self.assertGreaterEqual(len(recs), 2)
                for t in recs:
                    self.assertIn(t["level"], ("alert", "info", "good"))
                    self.assertTrue(t["text"])


if __name__ == "__main__":
    unittest.main()
