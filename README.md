# Linear and Logistic Baselines for a Binary Outcome

What goes wrong when ordinary linear regression is fitted to a yes/no label, and what does a probabilistic baseline add? This course exercise (November 2023) fitted linear regression to the `HeartDisease` label in a 918-row clinical table and reported its errors with and without cross-validation. The December 2026 re-evaluation keeps that model as a teaching comparison. It adds a logistic regression and scores both on patients held out from every fitting step.

**Educational comparison only.** No medical recommendation is made or implied.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/linear-outputs-dark.svg">
  <img alt="Histogram of 276 held-out linear-regression outputs. Most fall between 0 and 1, but 25 are below 0 (down to -0.16) and 19 are above 1 (up to 1.16)." src="assets/linear-outputs-light.svg" width="720">
</picture>

## Result on 276 held-out patients

| Model | Outputs outside 0 to 1 | Brier score (lower is better) | Log loss | ROC AUC | Accuracy at 0.5 |
|---|---|---|---|---|---|
| Base rate (55.3% with disease, from training rows) | 0 | 0.247 | 0.687 | 0.500 | 55.4% |
| Linear regression | 44 (25 below 0, 19 above 1) | 0.107 | 0.390* | 0.931 | 88.0% |
| Logistic regression | 0 | 0.098 | 0.331 | 0.930 | 88.0% |

\* Log loss is undefined for outputs at or beyond 0 and 1, so linear outputs were clipped to (0.000001, 0.999999) for this column.

How to read it: both models rank patients almost identically (AUC 0.93) and reach the same accuracy at a 0.5 cut-off. The difference is in what the numbers mean. A linear output of -0.16 or 1.16 cannot be read as a probability, and as probability estimates the linear outputs score worse on both Brier score and log loss. If the goal is a risk estimate rather than a ranking, the logistic model is the honest baseline. Better features or calibration checks on new data could change the margin. They would not make linear outputs into probabilities.

Method ([`evaluate.py`](evaluate.py)):

- stratified 70/30 split (`random_state=42`) before any fitting;
- one-hot encoding, median imputation and scaling inside one pipeline;
- zero values for `Cholesterol` (172 rows) and `RestingBP` (1 row) treated as missing measurements.

## Historical results (November 2023)

The original [`final.ipynb`](final.ipynb) reported linear-regression **errors on the training rows**: MSE 0.1077 and MAE 0.2383 on the full training set, then MSE 0.1149 and MAE 0.2470 with 5-fold cross-validation. All four values **replay exactly** today. They are regression errors on a 0/1 label, not classification accuracy, and the notebook never scored its held-out rows. See [docs/historical-results.md](docs/historical-results.md) for those details and the notebook's minor inconsistencies (for example, it describes an 80/20 split but uses 70/30).

## Data

[`heart.csv`](heart.csv): 918 patients and 11 clinical features (age, sex, chest-pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise angina, ST depression, ST slope) plus `HeartDisease` (508 yes, 410 no). The file's shape and columns match the public "Heart Failure Prediction" table on Kaggle (fedesoriano, 2021). That table combines five older heart-disease collections, including the Cleveland records. The original notebook does not cite a source, so treat this attribution as probable rather than confirmed.

Limitations: pooled historical sources with different measurement practices; missing cholesterol recorded as 0 in 19% of rows; one random split; no external validation.

## Reproduce

```bash
python -m pip install -r requirements.txt
python evaluate.py              # prints the table, writes results/metrics.json
python -m pytest -q             # 5 checks, including the historical replay
python scripts/make_chart.py    # redraws assets/
```

Tested with Python 3.14.6, scikit-learn 1.9.0 and pandas 3.0.3.

Related study: [decision-tree pruning on the Cleveland dataset](https://github.com/HafizZain502/High-Precision-Predictor-For-Heart-Patients). It uses a different 297-patient table and asks a different question: how much cost-complexity pruning helps a tree generalise.

Coursework by Hafiz Zain Waheed. More work: [zainwaheed.com](https://zainwaheed.com/).
