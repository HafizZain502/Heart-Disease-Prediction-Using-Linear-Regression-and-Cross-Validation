"""Linear versus logistic baselines for the binary HeartDisease label in heart.csv.

Educational comparison only. No medical recommendation is made or implied.

1. Validates heart.csv (918 rows, 12 columns, HeartDisease in {0, 1}).
2. Treats Cholesterol == 0 (172 rows) and RestingBP == 0 (1 row) as missing,
   imputed with the training median inside the pipeline.
3. Holds out a stratified 30% before fitting (random_state=42).
4. Fits the original linear regression and a logistic regression in the same
   pipeline, and compares them as probability estimates (Brier score, log loss,
   ROC AUC, share of predictions outside 0-1) with a base-rate baseline.
5. Replays the notebook's training-set and 5-fold CV error figures.

Run:  python evaluate.py   (writes results/metrics.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, log_loss,
                             mean_absolute_error, mean_squared_error,
                             roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "heart.csv"
TARGET = "HeartDisease"
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
NUMERIC = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
SEED = 42


def load(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(CATEGORICAL + NUMERIC + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("HeartDisease must be binary 0/1")
    return df


def with_missing_marked(df: pd.DataFrame) -> pd.DataFrame:
    """A recorded 0 for cholesterol or resting blood pressure is not a measurement."""
    out = df.copy()
    for col in ("Cholesterol", "RestingBP"):
        out[col] = out[col].astype(float).mask(out[col] == 0)
    return out


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def models() -> dict:
    return {
        "Linear regression": Pipeline([("prep", preprocessor()), ("model", LinearRegression())]),
        "Logistic regression": Pipeline([("prep", preprocessor()),
                                         ("model", LogisticRegression(max_iter=1000))]),
    }


def scores(model, X) -> np.ndarray:
    est = model.named_steps["model"]
    return model.predict_proba(X)[:, 1] if hasattr(est, "predict_proba") else model.predict(X)


def evaluate_scores(name: str, y, s) -> dict:
    s = np.asarray(s, dtype=float)
    clipped = np.clip(s, 1e-6, 1 - 1e-6)
    return {
        "model": name,
        "n_test": int(len(y)),
        "share_below_0": float((s < 0).mean()),
        "share_above_1": float((s > 1).mean()),
        "count_outside_0_1": int(((s < 0) | (s > 1)).sum()),
        "min_score": float(s.min()),
        "max_score": float(s.max()),
        "brier_raw": float(np.mean((s - np.asarray(y)) ** 2)),
        "brier_clipped": float(brier_score_loss(y, clipped)),
        "log_loss_clipped": float(log_loss(y, clipped)),
        "roc_auc": float(roc_auc_score(y, s)) if len(set(s)) > 1 else 0.5,
        "accuracy_at_0_5": float(accuracy_score(y, (s >= 0.5).astype(int))),
    }


def held_out(df: pd.DataFrame) -> dict:
    data = with_missing_marked(df)
    X, y = data.drop(columns=TARGET), data[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    base_rate = float(y_tr.mean())
    results = [evaluate_scores("Base rate (training share with disease)", y_te,
                               np.full(len(y_te), base_rate))]
    test_scores = {}
    for name, model in models().items():
        model.fit(X_tr, y_tr)
        s = scores(model, X_te)
        test_scores[name] = [float(v) for v in s]
        results.append(evaluate_scores(name, y_te, s))
    return {"split": "70/30 stratified, random_state=42", "n_train": int(len(y_tr)),
            "base_rate": base_rate, "results": results, "test_scores": test_scores,
            "test_labels": [int(v) for v in y_te]}


def historical_replay(df: pd.DataFrame) -> dict:
    """Notebook cells 5-20: get_dummies on all rows, unstratified 70/30, LinearRegression."""
    X = pd.get_dummies(df.drop(columns=TARGET))
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED)
    lr = LinearRegression().fit(X_tr, y_tr)
    pred_tr = lr.predict(X_tr)
    mse = mean_squared_error(y_tr, pred_tr)
    mse_cv = -cross_val_score(LinearRegression(), X_tr, y_tr, scoring="neg_mean_squared_error", cv=5).mean()
    mae_cv = -cross_val_score(LinearRegression(), X_tr, y_tr, scoring="neg_mean_absolute_error", cv=5).mean()
    return {
        "train_mse": float(mse), "train_mae": float(mean_absolute_error(y_tr, pred_tr)),
        "train_rmse": float(np.sqrt(mse)), "cv_mse": float(mse_cv), "cv_mae": float(mae_cv),
        "cv_rmse": float(np.sqrt(mse_cv)),
        "notebook_reported": {"train_mse": 0.10769, "train_mae": 0.23828, "cv_mse": 0.11492,
                              "cv_mae": 0.24704},
        "note": "These are regression errors on a 0/1 label, not classification accuracy.",
    }


def main() -> dict:
    df = load()
    out = {
        "dataset": {"rows": int(len(df)), "disease": int(df[TARGET].sum()),
                    "no_disease": int((df[TARGET] == 0).sum()),
                    "cholesterol_recorded_as_zero": int((df.Cholesterol == 0).sum()),
                    "resting_bp_recorded_as_zero": int((df.RestingBP == 0).sum())},
        "held_out": held_out(df),
        "historical_replay": historical_replay(df),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    for r in out["held_out"]["results"]:
        print(f"{r['model']:<42} outside 0-1: {r['count_outside_0_1']:>3}/{r['n_test']}  "
              f"Brier(raw) {r['brier_raw']:.4f}  log loss {r['log_loss_clipped']:.3f}  "
              f"AUC {r['roc_auc']:.3f}  acc@0.5 {r['accuracy_at_0_5']:.3f}  "
              f"range [{r['min_score']:.2f}, {r['max_score']:.2f}]")
    h = out["historical_replay"]
    print(f"Historical replay: train MSE {h['train_mse']:.5f}, MAE {h['train_mae']:.5f}; "
          f"CV MSE {h['cv_mse']:.5f}, MAE {h['cv_mae']:.5f}")
    return out


if __name__ == "__main__":
    main()
