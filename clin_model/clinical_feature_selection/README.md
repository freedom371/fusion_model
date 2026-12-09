# Clinical feature selection for postoperative OSCC recurrence

This package reproduces the manuscript's training-cohort clinical feature selection. The independent unit is one patient. The binary label is the recurrence indicator during observed follow-up. The input is the locked study workbook, which is available only through the study's data-access arrangements. The package contains no patient data.

## Run the reproduction

Use Python 3.12.14 with the versions in `requirements.txt`. From this folder, run:

```text
python -m pip install -r requirements.txt
python -m unittest -v test_selection
python run_selection.py --input /path/to/authorized_workbook.xlsx --output my_aggregate_results
```

`--output` must name a new directory. The program verifies the SHA-256 of the locked workbook and the analysis dictionary. The workbook uses sheet `总表` with the header in Excel row 2. It includes `ID`, `model_group`, `Recurrence`, and the columns in `feature_spec.json`. Only `训练集` rows supply predictors or labels. Row order is the training patients' order in the source sheet. The two validation cohorts contribute only to the cohort-size and duplicate-identifier checks. The program outputs summary statistics and coefficients. It does not export patient identifiers, individual labels, folds by patient, predictions, or design matrices.

## Analysis specification

- The fitting objective is the mean logistic negative log-likelihood plus `gamma/2 * sum(beta_fixed**2) + lambda * sum(abs(beta_candidates))`. The intercept has no penalty. Four prespecified factors (`pT`, `pN`, `pAJCC`, `Treatment`) use L2 shrinkage only. All design terms for the 29 other candidates use L1 shrinkage only.
- A fixed stratified five-fold split uses NumPy `default_rng(20261102)` on the source training row order. The same generator shuffles events first, then nonevents. Folds contain 84 patients, with 31, 31, 31, 31 and 30 events.
- For each fold, only the fitting partition determines imputations, encoding levels, means and population standard deviations (`ddof=0`). Continuous variables use the median. Categorical variables and binary PNI/LVI use the mode, with ties resolved by the lowest numeric code. Fractional PNI/LVI values from earlier imputation are restored to missing before these statistics are calculated. Categories absent from the fitting partition activate no indicator. Near-constant design columns use a scale of one. The full-training refit estimates new preprocessing values from all 420 training patients after tuning.
- The procedure evaluates all combinations of four `gamma` values (`0.0001`, `0.001`, `0.01`, `0.1`) and 90 logarithmically spaced `lambda` values from `0.1` to `0.00001`. Each fold's loss is twice the mean negative log-likelihood evaluated on that fold's held-out predictions. The combination with the smallest mean across all five folds is used for the full-training refit. Exact numerical ties are resolved by the first pair in the stated grid order. Candidate factors enter the selected set if any full-training term has absolute standardized coefficient greater than `1e-7`.
- The proximal optimizer requires a maximum KKT residual below `1e-9` for every fit. A failed fit stops the run. The program does not average partial results.

## Expected results and interpretation

The locked cohort contains 420 training patients and 154 events. The 360 parameter pairs require 1,800 cross-validation fits. The grid minimum is `gamma=0.1`, `lambda=0.035527266826243284`, with mean held-out binomial deviance `1.16728688527`. The full-training refit selects PNI and LVI in addition to the four prespecified factors. Their standardized coefficients are approximately `0.1466786203` and `0.0081059018`, respectively.

`gamma=0.1` is the upper boundary of the specified grid. PNI and LVI had nonzero terms in 5/5 and 2/5 fitting folds at the selected pair. The fitting folds overlap. These counts describe sensitivity to the five training partitions and do not establish independent selection stability. The minimum deviance is a tuning criterion. Independent performance evaluation and final Clinical/RPC model training are separate analyses. The coefficients in this package belong to the screening refit.

See [TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378) for reporting of predictor handling, tuning, and separating model development from evaluation.
