# Historical results (original notebook, November 2023)

Source: stored outputs of [`final.ipynb`](../final.ipynb), kept unchanged.

| Quantity (notebook cell) | Reported value |
|---|---|
| Training-set MSE, linear regression (cell 14) | 0.1077 |
| Training-set MAE (cell 14) | 0.2383 |
| Training-set RMSE (cell 14) | 0.3282 |
| 5-fold CV MSE on the training rows (cell 18) | 0.1149 |
| 5-fold CV MAE (cell 18) | 0.2470 |
| 5-fold CV RMSE (cell 18) | 0.3390 |

Status in December 2026: all values **replay exactly** with `python evaluate.py`
(`historical_replay` in `results/metrics.json`, checked by `tests/test_evaluate.py`).

How to read them: these are squared and absolute errors of a straight-line fit to a 0/1 label. They are not classification accuracy, and the test rows held out in cell 9 were never scored. Notes from the review:

- Cell 10 describes an 80/20 split; the code uses 70/30.
- The "varying K values" heading in cell 15 runs a single 5-fold CV.
- 172 rows record `Cholesterol` as 0 and one row records `RestingBP` as 0. These are missing measurements, not real values. The notebook's mean-imputation step found nothing to fill because the zeros are not blank.
