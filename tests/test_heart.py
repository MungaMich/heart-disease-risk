"""Checks on the pipelines and evaluation, using small made-up data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import heart


def made_up(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({c: rng.choice(["No", "Yes"], n) for c in heart.CATEGORICAL})
    frame["Sex"] = rng.choice(["Female", "Male"], n)
    frame["Race"] = rng.choice(["White", "Black", "Asian"], n)
    for column, levels in heart.ORDERED.items():
        frame[column] = rng.choice(levels, n)
    frame["BMI"] = rng.normal(28, 6, n)
    frame["SleepTime"] = rng.integers(3, 12, n)
    frame["PhysicalHealth"] = rng.integers(0, 31, n)
    frame["MentalHealth"] = rng.integers(0, 31, n)
    age = frame["AgeCategory"].map(heart.ORDERED["AgeCategory"].index)
    y = pd.Series((rng.random(n) < 0.02 + 0.04 * age).astype(int))
    return frame, y


@pytest.mark.parametrize("make", [heart.baseline_pipeline, heart.age_sex_pipeline,
                                  heart.logistic_pipeline, heart.boosting_pipeline])
def test_pipelines_return_probabilities(make):
    X, y = made_up()
    p = make().fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()


def test_preparation_learns_from_training_rows_only():
    X, y = made_up()
    extreme = X.copy()
    extreme.loc[1000:, ["BMI", "PhysicalHealth"]] = 10_000.0
    scaler = lambda frame: heart.logistic_pipeline().fit(
        frame.iloc[:1000], y.iloc[:1000]).named_steps["prepare"].named_transformers_["numbers"].mean_
    assert np.array_equal(scaler(X), scaler(extreme))


def test_unseen_category_does_not_break_the_final_model():
    X, y = made_up()
    model = heart.logistic_pipeline().fit(X, y)
    new = X.head(2).assign(Race="Not seen before")
    assert np.isfinite(model.predict_proba(new)).all()


def test_threshold_reaches_the_target_recall():
    y = np.r_[np.ones(100), np.zeros(900)].astype(int)
    p = np.random.default_rng(1).permutation(1000) / 1000
    cutoff = heart.threshold_for_recall(y, p, 0.75)
    assert heart.decision_summary(y, p, cutoff)["Recall"] == pytest.approx(0.75)


def test_decision_summary_by_hand():
    result = heart.decision_summary([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5)
    assert result == {"Flagged": 0.5, "Recall": 0.5, "Precision": 0.5, "Accuracy": 0.5}


def test_bootstrap_gap_is_zero_for_identical_models():
    X, y = made_up(500)
    p = np.random.default_rng(2).random(500)
    assert heart.bootstrap_gap(y, p, p, repeats=20) == (0, 0, 0)


def test_load_data_rejects_a_file_with_missing_columns(tmp_path):
    pd.DataFrame({"HeartDisease": ["No"], "BMI": [25]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        heart.load_data(tmp_path / "bad.csv")


def test_share_interval_matches_a_known_value():
    low, high = heart.share_interval(50, 100)
    assert (low, high) == pytest.approx((0.4038, 0.5962), abs=1e-4)


def test_headline_intervals_contain_the_result():
    X, y = made_up()
    p = heart.logistic_pipeline().fit(X, y).predict_proba(X)[:, 1]
    q = heart.age_sex_pipeline().fit(X, y).predict_proba(X)[:, 1]
    table = heart.headline_intervals(y, p, q, 0.2, 0.2, repeats=200)
    assert ((table["Low"] <= table["Result"]) & (table["Result"] <= table["High"])).all()


def test_cutoff_table_by_hand():
    table = heart.cutoff_table([1, 0, 1, 0], [0.9, 0.8, 0.2, 0.1], [0.5], ["a", "a", "b", "b"]).set_index("group")
    assert table.loc["a", ["people", "cases", "invited", "found"]].tolist() == [2, 1, 2, 1]
    assert table.loc["b", ["people", "cases", "invited", "found"]].tolist() == [2, 1, 0, 0]
