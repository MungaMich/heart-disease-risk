"""Checks on the rebuilding of later survey years, using made-up CDC codes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import heart
import later_survey

YEARS = [2020, 2022, 2025]


def coded(year, **changes):
    """One person's CDC codes: a woman aged 50 to 54 who answers "no" to most questions."""
    row = {column: 2 for column, _ in later_survey.sources(year).values()}
    row |= {later_survey.DRINKING[year]: 1, "_AGEG5YR": 7, "_IMPRACE": 1, "DIABETE4": 3, "GENHLTH": 2,
            "_BMI5": 2734, "PHYSHLTH": 88, "MENTHLTH": 5, "SLEPTIM1": 7, "_LLCPWT": 120.5}
    return pd.DataFrame([row | changes]).astype(float)


@pytest.mark.parametrize("year", YEARS)
def test_codes_become_the_training_wording(year):
    person = later_survey.recode(coded(year), year).iloc[0]
    assert person["HeartDisease"] == "No" and person["AlcoholDrinking"] == "No"
    assert (person["Sex"], person["AgeCategory"], person["Race"]) == ("Female", "50-54", "White")
    assert (person["Diabetic"], person["GenHealth"]) == ("No", "Very good")
    assert (person["BMI"], person["PhysicalHealth"], person["MentalHealth"]) == (27.34, 0, 5)


@pytest.mark.parametrize("year", YEARS)
def test_heavy_drinking_is_coded_the_other_way_round(year):
    codes = coded(year, **{later_survey.DRINKING[year]: 2})
    assert later_survey.recode(codes, year)["AlcoholDrinking"].item() == "Yes"


@pytest.mark.parametrize("column, code, answer", [
    ("SMOKE100", 7, "Smoking"), ("PHYSHLTH", 77, "PhysicalHealth"), ("PHYSHLTH", 99, "PhysicalHealth"),
    ("SLEPTIM1", 77, "SleepTime"), ("_AGEG5YR", 14, "AgeCategory"), ("_MICHD", np.nan, "HeartDisease")])
def test_no_answer_becomes_missing(column, code, answer):
    assert later_survey.recode(coded(2022, **{column: code}), 2022)[answer].isna().item()


def test_a_missing_column_is_reported():
    with pytest.raises(ValueError, match="SLEPTIM1"):
        later_survey.recode(coded(2025).drop(columns="SLEPTIM1"), 2025)


def test_rebuilt_answers_fit_the_model_columns():
    columns = set(later_survey.recode(coded(2025), 2025).columns)
    assert columns == {heart.TARGET, *heart.NUMERIC, *heart.ORDERED, *heart.CATEGORICAL, "Weight"}


def scored(n=4000):
    rng = np.random.default_rng(3)
    model = rng.beta(1, 9, n)
    y = (rng.random(n) < model).astype(int)
    return y, model, np.clip(model + rng.normal(0, 0.08, n), 0.001, 0.999)


def test_equal_share_saving_by_hand():
    # The rule invites 4 people to find both cases. The model finds both by inviting 2.
    y, model, rule = [1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], [0.5, 0.5, 0.5, 0.5]
    assert later_survey.equal_share_saving(y, model, rule, 0.5) == pytest.approx(50)


def test_a_rule_saves_nothing_against_itself():
    y, model, _ = scored()
    assert later_survey.equal_share_saving(y, model, model, 0.1) == pytest.approx(0, abs=0.5)


def test_year_results_contain_the_result():
    y, model, rule = scored()
    table = later_survey.year_results(y, model, rule, 0.1, 0.1, repeats=100)
    assert ((table["Low"] <= table["Result"]) & (table["Result"] <= table["High"])).all()


def test_shift_reaches_the_rate_and_keeps_the_order():
    _, model, _ = scored()
    moved = later_survey.apply_shift(model, later_survey.shift_for_rate(model, 0.05))
    assert moved.mean() == pytest.approx(0.05)
    assert np.array_equal(np.argsort(moved), np.argsort(model))


def test_weights_count_people_by_who_they_represent():
    result = later_survey.weighted_summary([1, 1, 0], [0.9, 0.1, 0.1], 0.5, np.array([3.0, 1.0, 4.0]))
    assert result == {"Invited": pytest.approx(3 / 8), "Cases found": pytest.approx(3 / 4)}
