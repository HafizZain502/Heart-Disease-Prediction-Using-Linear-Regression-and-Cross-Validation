"""Known-answer checks for evaluate.py (educational comparison, not a medical tool)."""
import numpy as np
import pytest

import evaluate as ev


@pytest.fixture(scope="module")
def df():
    return ev.load()


@pytest.fixture(scope="module")
def held(df):
    return ev.held_out(df)


def test_dataset_shape_and_binary_target(df):
    assert df.shape == (918, 12)
    assert df.HeartDisease.value_counts().to_dict() == {1: 508, 0: 410}


def test_zero_cholesterol_is_treated_as_missing(df):
    assert (df.Cholesterol == 0).sum() == 172
    marked = ev.with_missing_marked(df)
    assert marked.Cholesterol.isna().sum() == 172
    assert marked.RestingBP.isna().sum() == 1


def test_logistic_scores_are_probabilities(held):
    logit = held["test_scores"]["Logistic regression"]
    assert min(logit) > 0 and max(logit) < 1


def test_linear_regression_leaves_the_unit_interval(held):
    linear = np.array(held["test_scores"]["Linear regression"])
    assert ((linear < 0) | (linear > 1)).sum() == 44  # of 276 test rows


def test_notebook_error_figures_replay(df):
    h = ev.historical_replay(df)
    assert h["train_mse"] == pytest.approx(0.10769341198166363, abs=1e-9)
    assert h["train_mae"] == pytest.approx(0.23828437882444234, abs=1e-9)
    assert h["cv_mse"] == pytest.approx(0.11491806533741648, abs=1e-9)
    assert h["cv_mae"] == pytest.approx(0.2470438758241992, abs=1e-9)
