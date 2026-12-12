# Home Credit Default Risk — Data Science Semester Project

Predict the binary payment-difficulty target using application-only data. The project follows the six phases in the supplied course rubric. All scores are computed from the supplied files, not Kaggle leaderboard values.

## Set up and run

1. Install Python 3.13 (tested) (the pinned libraries require a supported Python version). Create an environment with `python -m venv .venv`. On Windows activate with `.venv\Scripts\activate`; on Linux/macOS use `source .venv/bin/activate`.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Download the three CSV files **only from GCR**. Place `application_train.csv`, `application_test.csv`, and `HomeCredit_columns_description.csv` under `data/raw/`. The ZIP includes cleaned data separately; no raw CSVs should be committed.
4. From the repository root run `python -m src.run`. This regenerates the cleaned CSVs, audit, figures, split manifest, 5-fold CV scores, validation thresholds, held-out leaderboard and final model. Runtime depends on hardware; use at least 4 GB available RAM.
5. Run `python -m src.verify`. Open `notebooks/Home_Credit_Workflow.ipynb` in Jupyter with `jupyter notebook`; the notebook displays the saved measured outputs and can regenerate them. Run `python -m src.predict` for optional unlabelled inference (never treated as evaluation).
6. Regenerate report and slides with `python -m src.make_deliverables` after changing results or member information. Edit `TEAM_DETAILS.md` and fill the PDF first page (the build script reads team details). Publish source code on GitHub using actual team contributions. Submit URL, notebook/scripts, cleaned data and report to GCR.
7. Launch the interactive dashboard with `python -m streamlit run dashboard/app.py`. Use its notebook uploader to display the project notebook; the default notebook is `notebooks/Home_Credit_Workflow.ipynb`.

## Method

70/15/15 stratified split, seed 42. Every fold independently fits extreme-missingness exclusion, imputation, missingness indicators, robust scaling, one-hot and frequency encoding. No resampling; balanced decision tree and validation-based threshold tuning address imbalance. Models use a compact predeclared set of 41 application predictors (including seven engineered features); all columns are audited and retained in row-cleaned exports. IDs and TARGET never enter the model. Cleaned exports intentionally retain residual missing values, because globally imputing them would leak across folds. The data dictionary defines original columns; the new features and transformed units are documented in the report. The separate competition test file has no labels and is used only for inference.

## Repository structure

- `src/`: reusable preprocessing, training, evaluation, prediction and report generation.
- `notebooks/`: notebook showing the six lifecycle phases and results.
- `reports/`: consolidated report and generated figures.
- `outputs/`: audits, CV results, threshold metrics and predictions.
- `data/cleaned/`: gzip-compressed cleaned CSVs for digital submission (ignored by Git).
- `slides/`: viva presentation and guide.

## Limitations

Not a production credit decision system. Observational correlations are not causal, missingness mechanisms cannot be proved from observed data alone, probability estimates are not guaranteed calibrated, and use of demographic attributes requires fairness/legal review. A single random split does not establish temporal or external generalization. No actual GitHub repository or contribution history is created by the package.

## Final leaderboard (measured, seed 42)

| Model | 5-fold ROC-AUC (mean ± SD) | Held-out ROC-AUC | Tuned F1 |
|---|---:|---:|---:|
| LightGBM | 0.7593 ± 0.0061 | 0.7634 | 0.3116 |
| Lasso logistic | 0.7471 ± 0.0065 | 0.7492 | 0.2911 |
| Random forest | 0.7445 ± 0.0077 | 0.7497 | 0.3011 |
| Ridge logistic | 0.7461 ± 0.0065 | 0.7477 | 0.2909 |
| Weak logistic | 0.7461 ± 0.0065 | 0.7477 | 0.2908 |
| Decision tree | 0.7243 ± 0.0063 | 0.7300 | 0.2788 |

The winner is selected by validation ROC-AUC, not held-out AUC. See the full leaderboard CSV and PDF for threshold-specific metrics and calibration.
