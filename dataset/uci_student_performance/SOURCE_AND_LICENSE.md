# UCI "Student Performance" dataset (REAL data)

| Item | Value |
|------|-------|
| Name | Student Performance |
| Creator | Paulo Cortez, University of Minho, Portugal |
| Citation | Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T |
| UCI page | https://archive.ics.uci.edu/dataset/320/student+performance |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0). Credit is required. |
| Paper | P. Cortez and A. Silva, "Using data mining to predict secondary school student performance", FUBUTEC 2008 |

Downloaded: 2026-11-26 (first downloaded earlier in this project; re-verified 2026-11-26).

## Files here (unchanged, original semicolon-separated format)

| File | Subject | Rows | Columns |
|------|---------|------|---------|
| `student-mat.csv` | Mathematics | 395 | 33 |
| `student-por.csv` | Portuguese language | 649 | 33 |

Verified in this project: row and column counts match UCI's documentation (649 Portuguese, 395 Math, 33 attributes),
there are no missing values, and 382 students appear in both files (as UCI documents). SHA-256 checksums are in `SHA256SUMS.txt`.

## How the files were obtained (and what could not be verified)

The sandbox used for this upgrade could not reach archive.ics.uci.edu, Kaggle or Zenodo. The files were downloaded from
two independent public GitHub copies of the UCI files. Their parsed contents were **identical** to each other and match the
UCI row/column counts. The files were NOT compared byte-for-byte with the official UCI zip. To be fully certain, download
`student.zip` from the UCI page yourself and compare the checksums or contents.

## Columns

school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, guardian, traveltime, studytime, failures,
schoolsup, famsup, paid, activities, nursery, higher, internet, romantic, famrel, freetime, goout, Dalc, Walc, health,
absences, G1, G2, G3.

Relevant to this project: `studytime` (WEEKLY study time, category 1 = under 2 h, 2 = 2-5 h, 3 = 5-10 h, 4 = over 10 h),
`absences` (number of school absences, 0-93 in the full description), `failures` (past class failures),
`G1`, `G2`, `G3` (period 1, period 2 and final grades, 0-20).

## What it does NOT contain

- No attendance percentage and no daily study hours (only a weekly category and an absence count).
- Only ONE subject per file (Mathematics or Portuguese). No Python, Java, Machine Learning, AI or Data Science marks.
- Secondary-school students in Portugal, not university computer-science students.
