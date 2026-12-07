# Student Performance Analysis in Python

Which factors are associated with statistics grades? This university project uses a teaching dataset of 300 simulated students to explore how grades relate to weekly study hours and academic track. It also tests whether housing is associated with attendance and whether academic track is associated with sex.

**Anas Benhaddou** · Hassan II University of Casablanca · 2026

## What the script does

- Inspects missing values and uses 294 complete records for the original analysis.
- Calculates Pearson correlation and fits a simple linear regression. It checks the residuals with a Q–Q plot and the Shapiro–Wilk test.
- Compares grades across three academic tracks using one-way ANOVA, followed by Tukey's pairwise comparisons.
- Tests associations between categorical variables using chi-square tests and reports Cramér's V.
- Checks hand calculations against SciPy and displays plots for each part of the analysis.

## Findings with the original data

| Question | Result |
| --- | --- |
| Are study hours associated with grades? | The fitted grade rose by about 0.183 points out of 20 for each additional weekly study hour. The model explained 15.57% of the variation. A single 95-hour observation influenced the fit, and the residuals departed from normality. |
| Do average grades differ by academic track? | One-way ANOVA detected a difference among the three tracks (`F = 29.61`, `p < 0.001`). Tukey's test detected a difference for each pair. |
| Are the categorical variables associated? | The housing and attendance test detected an association (`p < 0.001`). The sex and track test did not detect one at the 5% threshold (`p = 0.263`). |

These results describe associations in simulated data. The analysis does not establish causality.

## Get the CSV

The script expects a file called `donnees_projet.csv` in the same folder. If you have access to the course materials, download the original CSV from the course Drive. Otherwise, ask the project author for a copy or prepare a replacement from the schema below. In Google Drive, select the CSV and click **Download**, then move it next to the Python script.

## Use a replacement CSV

Save a comma-separated UTF-8 file as `donnees_projet.csv`. The **eight headers** below are required by the current script. Keep the original French spelling.

| Header | Expected value |
| --- | --- |
| `heures_etude` | Numeric weekly study hours, with a decimal point |
| `note_stat` | Numeric statistics grade out of 20 |
| `moyenne_bac` | Numeric baccalaureate grade out of 20 |
| `filiere` | Academic track, with exactly three categories after dropping incomplete rows |
| `logement` | Housing category |
| `assiduite` | Attendance category |
| `sexe` | Sex category |
| `reussite` | Pass or fail category |

The original CSV also contains `id` and `heures_sommeil`, which the script can run without. Use varied numeric values, at least three complete records per academic track for the normality checks, and enough observations in each categorical group for the chi-square tests. Missing values in the required columns cause the script to drop those rows from the analysis. With a replacement dataset, interpret the recalculated statistics and plots. Some printed notes, including the one about 95 study hours, refer to the original data.

## Run locally

Open a terminal in the project folder after adding the CSV. The analysis was verified with Python 3.12.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 matplotlib==3.10.8 seaborn==0.13.2
python projet_etudiant_ANAS_BENHADDOU.py
```

The script prints results in French and opens the plots one by one. Close each plot window to continue.
