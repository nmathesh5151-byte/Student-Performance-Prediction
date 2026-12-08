# Dataset search report (searched 2026-11-26)

**Goal:** a genuine public dataset with Attendance %, Daily Study Hours and marks (0-100) in Python, Machine Learning, Java,
Artificial Intelligence and Data Science.

**Result: none found.** No candidate had the five subjects, and the candidates that had attendance and study hours were synthetic,
fictional, tiny, or had other subjects. Model training for the five-subject model was therefore NOT performed.

## 1. Access from the build environment

Direct download was only possible from GitHub (github.com, raw.githubusercontent.com). These hosts did not respond to download
requests from the sandbox: archive.ics.uci.edu (UCI), kaggle.com, zenodo.org, figshare.com, huggingface.co, openml.org,
data.mendeley.com, dataverse.harvard.edu, osf.io, data.world, ieee-dataport.org, datasetsearch.research.google.com.
For those, only the public pages/descriptions returned by web search or page fetch were read; **no files were downloaded from them**,
and row counts below come from the dataset pages unless marked "verified by loading".

## 2. Sources searched

| Source | How searched | Outcome |
|--------|--------------|---------|
| GitHub | web search + direct raw downloads | Only small, fictional or synthetic student projects. UCI files found as copies (downloaded, see below) |
| UCI Machine Learning Repository | search + page reading | 3 education datasets checked (below); none has the 5 subjects |
| Kaggle | search + page reading (not downloadable here) | Self-described synthetic/fictional sets, or other subjects |
| Zenodo | search | One real course dataset (155 students, 1 course); others are papers |
| Mendeley Data | search + article reading | Real records exist, but different subjects/scales or tiny |
| Hugging Face | search + page reading | One 70-row set, looks synthetic |
| IEEE DataPort | search | Survey/course-log datasets, no five-subject marks |
| Figshare, Harvard Dataverse, OpenML, OSF, data.world, Google Dataset Search | general web search (hosts unreachable directly) | No relevant candidate surfaced |
| Journal data articles (Data in Brief etc.) | search + reading one in full | See Hanoi dataset |

## 3. Candidates

| Candidate (URL) | Rows x cols | Licence | Real? | Subjects | Attendance / study hours | Verdict |
|-----------------|-------------|---------|-------|----------|--------------------------|---------|
| **UCI Student Performance** https://archive.ics.uci.edu/dataset/320/student+performance | Math 395 x 33, Portuguese 649 x 33 (**verified by loading**) | CC BY 4.0 | Real (school reports + questionnaires, two Portuguese schools) | Mathematics, Portuguese only | `absences` count, `studytime` weekly category (no % / daily hours) | **Downloaded** to `dataset/uci_student_performance/`. Best legitimate dataset found, but not the five subjects |
| UCI Higher Education Students Performance Evaluation https://archive.ics.uci.edu/dataset/856 | 145 x 31 | CC BY 4.0 | Real (2019, Near East University) | none (output is a grade class 0-7) | weekly study hours and class attendance, both categorical | Not downloaded: blocked, under 700, no marks |
| UCI Student Academics Performance https://archive.ics.uci.edu/dataset/467 | 300 x 22 | CC BY 4.0 | Not verified | none (categorical attributes) | no | Unsuitable |
| Hanoi Univ. of Industry, "harmonized longitudinal academic records" https://data.mendeley.com/datasets/66m55bj4zp/5 | 1,656 x 56 | Article says CC BY-NC | Real administrative records | 50 automotive-engineering courses on a 4-point scale | none | Unsuitable, not downloaded |
| Edge Hill University, Student grade prediction https://data.mendeley.com/datasets/wf8568hxb7/1 | 160 x 20 | not checked | Described as anonymised real CS-module data | pass/fail class, no per-subject marks | not confirmed | Under 700, not downloaded |
| UTM, Student Performance Dataset in AI course https://data.mendeley.com/datasets/vzfyk22fhn/2 | not checked | not checked | Described as real | one AI course only | not confirmed | Single subject, not downloaded |
| Univ. of Granada, Multiview Educational Dataset https://zenodo.org/records/23403842 | 155 students | not checked | Real | one course (Software Development), grades 0-10 | lab attendance records | Under 700, single course, not downloaded |
| Kaggle "Student Performance Dataset" (nabeelqureshitiii) | 1,000,000 | n/a | **Synthetic** (stated) | none | weekly hours, attendance % | Rejected |
| Kaggle "Student Academic Performance Dataset" (shahsalmanahmad) | 1,000 x 12 | n/a | **Synthetic** (stated) | midterm/final only | attendance, daily hours | Rejected |
| Kaggle "Student's Academic Performance" (sharmajicoder) | 1,000,000 | n/a | **Synthetic** (stated) | math, science, english, history, computer | attendance, daily hours | Rejected |
| Kaggle "Student Performance Dataset" (kundanbedmutha) | not readable | not readable | Unverified | Math, Science, English | attendance %, daily hours | Wrong subjects; provenance unverifiable |
| Kaggle "Student Performance & Behavior" (mahmoudelhemaly) | 5,000 x 19 | not checked | **Claims** real, cannot be verified | exam components, not subjects | attendance %, weekly hours | Not the five subjects; label alone is not proof |
| Hugging Face akashsai008/studentsdata https://huggingface.co/datasets/akashsai008/studentsdata | 70 x 11 | unknown | Looks synthetic (marks spread evenly 50-100, GPA exactly 4% of the average) | Programming, DataStructures, Algorithms, Databases, ComputerNetworks | none | Rejected |
| GitHub nilendu404/student-performance-analytics | 20 | not checked | **Fictional** (stated) | Mathematics, Python, AI, English | attendance % | Rejected |
| Open University Learning Analytics Dataset (OULAD) | not examined | not checked | Real (per the literature) | distance-learning modules, not these subjects | click logs, no attendance/daily hours | Not examined or downloaded |

## 4. Downloaded and kept (research only)

`dataset/uci_student_performance/` (UCI Student Performance). **It is not used to claim the five-subject model is trained.**
Source, licence, checksums and caveats: `dataset/uci_student_performance/SOURCE_AND_LICENSE.md`.
Nothing was placed in this folder because no suitable dataset exists.

## 5. Best legitimate option today

UCI Student Performance (real, CC BY 4.0, 1,044 student-subject records) for a Mathematics/Portuguese project. It cannot
support the five computer-science subjects.

## 6. Practical plan to collect anonymous data for the five-subject model

1. **Permission first.** Get approval from your institution/department and, if required, an ethics or data-protection sign-off. Tell students how the data will be used and that taking part is voluntary.
2. **Collect only 7 fields** (`collection_template.csv`): Attendance (% from official records), Study_Hours (self-reported average hours per day), and the final marks (0-100) in Python, Machine Learning, Java, Artificial Intelligence, Data Science.
3. **No identifiers.** Do not collect names, roll numbers or emails in the training file. If you must join records from different sheets, do it with a temporary key and delete the key afterwards.
4. **Aim for 700+ rows** over several batches/years/sections so one class does not dominate. Smaller numbers still work but give unreliable metrics.
5. **Keep marks real.** Use official marks. Do not fill gaps with averages or guesses; leave out students with missing marks.
6. **Check privacy of small groups** (for example a section with 5 students) before sharing the file.
7. **Run** `python train_subject_model.py --data your_file.csv`. It refuses out-of-range values, drops missing rows and exact duplicates, compares Linear Regression, Random Forest and Extra Trees by cross-validation on training rows, and reports MAE, RMSE and R2 per subject against a baseline.
8. **Document** the source, collection method, consent and date in a file next to your data, as done for the UCI data.

Study hours are self-reported and attendance only partly reflects effort, so expect modest accuracy. Report test results honestly and do not call the model "highly accurate" without evidence.
