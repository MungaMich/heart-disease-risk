"""Runs the web app without a browser and checks its numbers against the summary files."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
TABLE = pd.read_csv(APP / "data" / "model_cutoffs.csv")


def open_app():
    return AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=30).run()


@pytest.mark.parametrize("percent", [1.0, 10.0, 40.0])
def test_numbers_match_the_table(percent):
    app = open_app()
    app.slider[0].set_value(percent).run()
    assert not app.exception
    row = TABLE[(TABLE["view"] == "Everyone") & np.isclose(TABLE["cutoff"], percent / 100)].iloc[0]
    shown = [int(m.value) for m in app.metric]
    scale = 1000 / row.people
    invited, found, cases = (round(n * scale) for n in (row.invited, row.found, row.cases))
    assert shown == [invited, found, cases - found, invited - found]


@pytest.mark.parametrize("view", ["Sex", "Age group", "Race"])
def test_every_group_view_works(view):
    app = open_app()
    app.radio[0].set_value(view).run()
    assert not app.exception


def test_every_slider_step_has_data():
    steps = np.arange(1.0, 40.01, 0.5) / 100
    available = TABLE.loc[TABLE["view"] == "Everyone", "cutoff"].to_numpy()
    assert all(np.isclose(available, s).any() for s in steps)


def test_groups_add_up_to_everyone():
    totals = TABLE.groupby(["view", "cutoff"])[["people", "cases", "invited", "found"]].sum()
    for view in ["Sex", "Age group", "Race"]:
        assert (totals.loc[view] == totals.loc["Everyone"]).all().all()


def test_raising_the_cutoff_never_invites_more():
    everyone = TABLE[TABLE["view"] == "Everyone"].sort_values("cutoff")
    assert everyone["invited"].is_monotonic_decreasing and everyone["found"].is_monotonic_decreasing
