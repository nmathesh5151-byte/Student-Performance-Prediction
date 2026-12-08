# Student Performance Prediction System

A Flask web app that analyses a student's **actual marks** in five subjects, gives **ML estimates** from attendance and study hours, charts the results, produces personalised improvement suggestions, and keeps a history of every report.

> Learning project. ML outputs are weak estimates, not exam results, and must not be used for real decisions about students (see "The ML estimate: what it is and how reliable it is").

## Read first: what is real and what is not

| Item | Status |
|------|--------|
| Actual marks, total /500, percentage, grade, PASS/FAIL, weak subjects, suggestions | **Calculated from numbers you type.** Fully working. |
| Overall ML estimate (marks + pass/fail probability) | Trained on **real data only** (UCI Student Performance, 1,044 records) and internally consistent, but **statistically weak**: on held-out students it is no better than guessing the average. Details below. |
| Predicted marks for the five subjects (multi-output model) | **Code is ready, but no model is shipped**, because no suitable dataset exists (see below). The report says "not available" until you train one with real data. |
| **Real public dataset (UCI Student Performance, CC BY 4.0)** | Downloaded, verified and stored in `dataset/uci_student_performance/`. Evaluated by `train_uci_model.py`. **Not connected to the website form** (its columns do not match the form; see below). |
| Original `dataset/students.csv` (15 real rows) | Not available to the developer; keep your own copy. It is no longer used by `train_model.py`. |

## Dataset: search results and decision

**Goal:** a genuine public dataset with 700+ records, ideally with Python, Java, Machine Learning, AI and Data Science marks plus attendance and study hours.

**Result: no genuine public dataset with those subjects was found.** Every Kaggle candidate that mentioned attendance, study hours or computer subjects described itself as synthetic (for example a 1,000,000-row "Student Performance Dataset", a 1,000-row "Student Academic Performance Dataset", and a 1,000,000-row "Student's Academic Performance" set with a `computer_score` column). Others had only 100 rows or a single subject. None has the five requested subjects. Kaggle itself cannot be reached from the environment used for this upgrade, so these were judged from their public descriptions and not downloaded.

**Closest genuine dataset, downloaded and integrated:** UCI *Student Performance* (Cortez, 2008)

| Check | Result |
|-------|--------|
| Source | https://archive.ics.uci.edu/dataset/320/student+performance, DOI 10.24432/C5TG7T |
| Licence | CC BY 4.0 (credit required) |
| Files saved | `dataset/uci_student_performance/student-mat.csv` and `student-por.csv` |
| Rows x columns (verified by loading) | Mathematics **395 x 33**, Portuguese **649 x 33**; 1,044 records in total |
| Missing values | none |
| Overlap | 382 students appear in both files (as UCI documents) |
| Subjects present | **Only Mathematics and Portuguese**, one per file. **No** Python, Java, Machine Learning, AI or Data Science |
| Relevant columns | `studytime` (weekly category 1-4), `absences` (count), `failures`, `G1`, `G2`, `G3` (grades 0-20) |
| Missing for this app | attendance **percentage**, **daily** study hours, the five subjects |

How it was obtained: UCI and Kaggle are blocked in the build environment, so the files came from two independent public GitHub copies whose parsed contents were identical to each other and match UCI's documented sizes. They were not compared byte-for-byte with the official UCI zip, so please download `student.zip` from the UCI page and compare if you need certainty. Details and checksums: `dataset/uci_student_performance/SOURCE_AND_LICENSE.md`.

**Why it is not wired into the website form:** the form asks for attendance % and daily study hours. UCI has a weekly study-time category and a count of absences. Converting one to the other would require invented assumptions (for example the number of school days), so the form was left unchanged and the real data is evaluated separately.

### Real-data results (`python train_uci_model.py`, seed 42, 80/20 split per subject)

Each subject is split on its own because 382 students appear in both files. Scores below are grade points on the 0-20 scale; pass = G3 >= 10.

| Subject | Inputs | Best model | Test MAE | Test R2 | Pass/fail accuracy | Always-guess-majority accuracy |
|---------|--------|-----------|----------|---------|-------------------|-------------------------------|
| Mathematics (79 test rows) | studytime, absences, failures | Random Forest | 3.17 (baseline 3.32) | 0.10 | 58.2% | 67.1% |
| Portuguese (130 test rows) | studytime, absences, failures | Random Forest | 2.29 (baseline 2.55) | 0.18 | 80.0% | 84.6% |
| Mathematics | + G1, G2 earlier grades | Random Forest | 1.09 | 0.85 | 83.5% | 67.1% |
| Portuguese | + G1, G2 earlier grades | Linear Regression | 0.74 | 0.885 | 90.0% | 84.6% |

**Honest reading:** study time, absences and past failures barely predict final grades (R2 0.10 to 0.18, and the pass/fail accuracy does not beat always guessing the majority class). The high scores in the last two rows come from using G1 and G2, earlier grades of the same subject, which is a different and much easier task. Do not describe these as "highly accurate" models of study habits.

### Extended search (all sources)

A second, wider search covered GitHub, UCI, Kaggle, Zenodo, Mendeley Data, Hugging Face, IEEE DataPort and journal data articles, and tried Figshare, Dataverse, OpenML and Google Dataset Search. **No genuine dataset with the five subjects exists in anything found.** Full list of candidates, row counts, licences, which hosts were blocked, and a plan for collecting your own anonymous data: `dataset/real_student_data/DATASET_SEARCH_REPORT.md`. The folder `dataset/real_student_data/` deliberately holds no data, only the report and a header-only `collection_template.csv`.

`train_subject_model.py` is ready for real data: it refuses out-of-range values, drops missing rows and exact duplicates, compares Linear Regression, Random Forest and Extra Trees by cross-validation on training rows, and reports MAE, RMSE and R2 per subject.

### Options for the five-subject model (you choose)

1. **Your own real records (recommended):** anonymised, at least 700 rows, saved as `dataset/students_subjects.csv` with columns `Attendance, Study_Hours, Python, Machine_Learning, Java, Artificial_Intelligence, Data_Science`, then `python train_subject_model.py`.
2. **Rebuild the project around the real UCI data:** a Math + Portuguese secondary-school version with weekly study-time category and absences as inputs. Genuine data, but a different project.
3. **Clearly labelled synthetic demo data (700+ rows)** only to demonstrate the pipeline. Not created; it needs your approval.

## The ML estimate: what it is and how reliable it is

**Data:** UCI Student Performance, real (CC BY 4.0): Mathematics 395 + Portuguese 649 = **1,044 records**, 662 distinct students, two Portuguese secondary schools. No synthetic data is used for training.

**Target:** final grade G3 (0-20) x 5, i.e. marks 0-100. PASS = estimated marks >= 40 (the app's rule).

**Input mapping (what the dataset supports):**

| Website input | In the dataset | Used by the estimate? |
|---------------|----------------|-----------------------|
| Daily study hours | `studytime`: WEEKLY hours in 4 bands (<2, 2-5, 5-10, >10) | **Yes.** weekly = daily x 7, then placed in the band |
| Attendance % | none (only an `absences` count; the total number of classes is not given) | **No.** Not converted, because that would need an invented number. Absences also added no predictive value in testing. Attendance still appears in the report and drives the written suggestions |

Consequence: any student studying more than about 1.4 hours a day falls in the top band (over 10 hours a week), so the estimate takes at most four different values and does not react to attendance.

**Consistency (fixed):** PASS/FAIL is decided by the estimated marks. The pass probability is a logistic curve of the estimated marks that is exactly 50% at 40 marks, so marks >= 40 always means a pass probability >= 50% and vice versa. Pass and fail probabilities are each 0-100% and add up to 100%. Checked for study hours 0-24.

**Evaluation (`python train_model.py`, seed 42, 80/20 split, each student kept on one side only):**

| Measure | Result |
|---------|--------|
| Test MAE (marks out of 100) | 13.673 (mean-only baseline 13.133) |
| Test RMSE | 18.02 |
| Test R2 | -0.0798 (about 0 or below means no better than guessing the average) |
| Cross-validated R2 on all data, study-time band | 0.0121 |
| Pass/fail accuracy | 92.4% (always guessing "pass": 92.4%) |
| Brier score of the pass probability | 0.075 (constant pass-rate baseline 0.071; lower is better) |

**Honest conclusion:** with only the inputs this app can supply, the real data does **not** support a meaningful estimate. On unseen students the model does not beat predicting the average mark, and about 90% of records pass at 40 marks, so it predicts PASS for essentially everyone. The outputs are internally consistent and clearly flagged as estimates in the code (`is_estimate`, `outputs_are_estimates_not_exam_results`), but they should not be read as reliable. A better estimate needs real records that contain attendance %, daily study hours and marks for your own students (see the data-collection plan in `dataset/real_student_data/DATASET_SEARCH_REPORT.md`).

## Features

- Student name, roll number, attendance %, daily study hours (all validated)
- Optional actual marks out of 100 for Python, Machine Learning, Java, Artificial Intelligence, Data Science (enter all five or none)
- Actual analysis: total /500, average, overall percentage, grade, PASS/FAIL, subject-wise bands, weak and strong subjects
- Clear separation: blue **ACTUAL** labels versus dashed amber **ESTIMATE** labels, in cards, tables and charts
- Overall ML estimate with PASS/FAIL decided by estimated marks (>= 40) and separate pass/fail probabilities mapped by class label
- Optional five-subject multi-output model (Linear Regression or Random Forest via `MultiOutputRegressor`, chosen by cross-validation on training rows only)
- Personalised suggestions built by rules from the actual values (attendance, study hours, each weak subject, overall result)
- Responsive dashboard with printable report, Chart.js charts (subject marks, inputs, recent estimates)
- SQLite history (student, roll number, estimate, actual marks, result) with confirmed "Clear history"; older databases are upgraded automatically

## Rules used (documented assumptions)

- **Actual PASS:** every one of the five subjects is **>= 40**. Otherwise FAIL (the failed subjects are listed).
- **Grade:** from the overall percentage: A+ >= 90, A >= 80, B+ >= 70, B >= 60, C >= 50, D >= 40; any FAIL shows grade F.
- **Average marks = overall percentage** because every subject is out of 100.
- **Weak subject:** below 50. **Strong:** 75 or more.
- **Suggestion thresholds** (attendance target 75%; study hours <1, <2, <4, 4-8, >8) are common-sense heuristics, not research findings. Change them in `analysis.py`.

## Technologies

Python, Flask, Pandas, NumPy, scikit-learn, Joblib, SQLite, HTML, CSS, JavaScript, Chart.js 4.4.7 (bundled in `static/vendor/`).

Data credit: Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T (CC BY 4.0).

## ML models

1. `LinearRegression`: overall marks estimate from the study-time band (`train_model.py`, real UCI data)
2. `PassProbabilityModel` (in `estimate_features.py`): a one-parameter logistic curve on the estimated marks, so the probabilities always agree with PASS/FAIL
3. Multi-output regression for the five subjects (`train_subject_model.py`): candidates are `LinearRegression` and `MultiOutputRegressor(RandomForestRegressor)`; evaluated with a held-out test split (MAE, R2, pooled pass/fail accuracy, confusion matrix) against a "predict the average" baseline. Split happens before fitting, only attendance and study hours are inputs, seed 42.

## Folder structure

```
StudentMarkPrediction/
|-- app.py                     Flask routes, ML estimates, SQLite history
|-- analysis.py                Validation, marks analysis, grades, recommendations
|-- estimate_features.py       Shared mapping of the form inputs to the real dataset's features + pass-probability model
|-- train_model.py             Overall marks estimate, trained and evaluated on the real UCI data
|-- train_subject_model.py     Optional five-subject multi-output model
|-- train_uci_model.py         Evaluation on the REAL UCI data (separate from the website)
|-- uci_results.json           Results written by train_uci_model.py
|-- check_data.py              Dataset inspection
|-- generate_demo_data.py      Creates the SYNTHETIC demo dataset (kept for reference; NOT used for training)
|-- mark_model.pkl, pass_model.pkl, model_info.json
|-- subject_model.pkl, subject_model_info.json   (only after training with real data)
|-- predictions.db             Created automatically
|-- requirements.txt
|-- dataset/  students.csv (yours), students_subjects.csv (yours), students_demo_synthetic.csv, DATASET_README.md
|   `-- uci_student_performance/  student-mat.csv, student-por.csv, SOURCE_AND_LICENSE.md, SHA256SUMS.txt  (REAL, CC BY 4.0)
|-- templates/  base.html, index.html, history.html
|-- static/  style.css, js/charts.js, vendor/chart.umd.js
|-- tests/  test_app.py, test_analysis.py, test_report.py, test_uci_data.py
`-- backup/  original/ (first originals), before_v2/ (state before this upgrade)
```

## Setup (Windows)

```
cd StudentMarkPrediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```
python train_model.py
python train_subject_model.py     (only if dataset\students_subjects.csv exists)
python train_uci_model.py         (real UCI data experiment; not used by the website)
```

`train_model.py` trains on the real UCI files in `dataset\uci_student_performance\` only and prints the full evaluation. Retrain on your machine if scikit-learn shows a version warning.

## Run

```
python app.py
```

Open http://127.0.0.1:5000

## Use

1. Enter name, roll number, attendance and daily study hours.
2. Optionally enter all five actual marks, then press **Analyse student**.
3. Read the report: **Actual result** (your numbers), **ML estimate** (predictions), subject table, weak subjects, charts, suggestions. Use **Print report** if needed.
4. **History** lists saved reports. Names and roll numbers are stored locally in `predictions.db`; "Clear history" deletes everything after confirmation.

## Test

```
python -m unittest discover -s tests -v
```

Tests use temporary databases. The five-subject tests use a small table of **random numbers built only inside the test** (never shipped, never used for a real model) purely to check that the code runs.

## Limitations

- The ML estimate is statistically weak (see below). The five-subject model needs real data you supply.
- The real UCI data covers Portuguese secondary-school students, only two subjects, and no attendance % or daily study hours, so it cannot drive this form.
- Estimates use only attendance and study hours; real marks depend on many more factors.
- Small data gives unstable metrics; do not read any score as proof of accuracy.
- Suggestions come from simple rules and assumed thresholds.
- Refreshing right after a submit re-sends the form and saves another history row.
- Local development app: Flask debug mode on, placeholder secret key, personal data stored unencrypted in SQLite.
