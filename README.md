# Student Math Score Prediction

A baseline study: how much of a student's math score can be explained by background and socio-economic variables alone, using linear regression on the *Students Exam Scores: Extended Dataset*.

**Headline result: R² = 0.29 on held-out data.** That is modest. Background variables explain roughly a third of the variance in math scores and leave most of it unexplained. This repo is a clean, leakage-free baseline pipeline, not a strong predictor, and it should be read that way.

## Dataset

- Source: [Students Exam Scores: Extended Dataset](https://www.kaggle.com/datasets/desalegngeb/students-exam-scores) on Kaggle, file `Expanded_data_with_more_features.csv`.
- 30,641 rows and 15 columns: 11 features describing the student and their family, plus `MathScore`, `ReadingScore` and `WritingScore`.
- The data is fictional and intended for educational use only. The original generator credited on the Kaggle page is Mr. Royce Kimmons. Check the Kaggle page for the dataset's license and terms before reusing it.

Target: `MathScore` (0–100, mean 66.56, standard deviation 15.36, no missing values, skew −0.16).

## Results

Both models are evaluated on the same 6,129 held-out rows.

| Model | Split | MAE | RMSE | R² |
|---|---|---|---|---|
| Baseline (DummyRegressor, mean) | Train | 12.450 | 15.392 | 0.000 |
| Baseline (DummyRegressor, mean) | Test | 12.318 | 15.237 | −0.001 |
| Linear Regression | Train | 10.475 | 12.951 | 0.292 |
| Linear Regression | Test | 10.375 | 12.831 | 0.290 |

Reading the table:

- The baseline predicts the training mean (66.48) for every student, so its R² is ~0 by construction.
- Linear regression cuts the average error from 12.3 to 10.4 points, and R² goes from −0.001 to 0.290.
- Train and test scores are close (0.292 vs 0.290), so the model is not overfitting; the limit is how much signal the features carry, not model capacity.
- Residual standard deviation on the test set is 12.83 points, and predictions only span 42.5 to 90.9, well inside the actual 0–100 range. The model compresses toward the middle and misses extreme scores.

## Pipeline

1. **Drop leakage and index columns.** `Unnamed: 0` (a leftover row index), `ReadingScore` and `WritingScore` are removed. The other two exam scores would leak the target: they correlate strongly with `MathScore` and would not be known in advance in a real prediction setting. Remaining shape: 30,641 × 12.
2. **Text standardization.** All categorical columns are stripped, lowercased and collapsed to single spaces.
3. **EDA.** Target distribution and skewness, numeric distributions, categorical frequencies and missing-value maps.
4. **Train/test split.** 80/20 with `random_state=42`: 24,512 training rows and 6,129 test rows.
5. **Imputation, fitted on the training set only** and then applied to both sets:
   - Mode for the ordered categories: `ParentEduc`, `WklyStudyHours`, `PracticeSport`.
   - An explicit `Unknown` level for the unordered categories: `EthnicGroup`, `TestPrep`, `TransportMeans`, `ParentMaritalStatus`, `IsFirstChild`. A constant level is used rather than a guessed value, so the real category proportions are not distorted.
   - Median for `NrSiblings`.
6. **Encoding.**
   - Ordinal encoding with an explicit order for `ParentEduc` (some high school → master's degree), `WklyStudyHours` (`< 5`, `5 - 10`, `> 10`) and `PracticeSport` (never → sometimes → regularly).
   - One-hot encoding with `drop="first"` and `handle_unknown="ignore"` for the remaining seven categorical columns.
   - Result: 21 features, fully numeric, no missing values.
7. **Scaling.** `StandardScaler` on `NrSiblings` and the three ordinal columns, fitted on the training set only. One-hot columns are left unchanged.
8. **Correlation analysis.** Feature-target correlations, plus a check for feature pairs with |correlation| > 0.5. The pairs found are the complementary dummies of the same one-hot block (for example `IsFirstChild_no` / `IsFirstChild_yes` at −0.94), which is structural, not a data problem.
9. **Models.** `DummyRegressor(strategy="mean")` as the reference, then `LinearRegression`, scored with MAE, RMSE and R² on both splits, with prediction and residual plots and a coefficient ranking.

## What the coefficients suggest

The largest coefficients on the standardized features are `LunchType_standard` (+12.0), `EthnicGroup_group e` (+9.5) and `Gender_male` (+5.1). In plain terms, holding the other features fixed, a student on standard lunch is predicted about 12 points higher than one on free/reduced lunch. These are associations in a fictional dataset, not causal effects.

## How to run

```bash
git clone https://github.com/7asssoon-dev/student-math-score-prediction.git
cd student-math-score-prediction
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab student_math_score_prediction.ipynb
```

The notebook reads `Expanded_data_with_more_features.csv` from the same folder, so no path changes are needed. The first cell also installs the dependencies if they are missing.

## Files

| File | What it is |
|---|---|
| `student_math_score_prediction.ipynb` | The full notebook: inspection, cleaning, EDA, imputation, encoding, scaling, correlations, models and evaluation. |
| `Expanded_data_with_more_features.csv` | The dataset used by the notebook. |
| `requirements.txt` | Python dependencies. |
| `.gitignore` | Standard Python and Jupyter ignores. |
