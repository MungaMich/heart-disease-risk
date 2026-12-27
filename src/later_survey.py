"""Rebuild the 17 answers from the CDC's original survey files, and test the 2020 model on later years.

Usage: python src/later_survey.py 2020 2022 2025
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

import heart

DATA = Path(__file__).resolve().parents[1] / "data"

# These two columns were renamed between years. Every other name is the same in all three files.
DRINKING = {2020: "_RFDRHV7", 2022: "_RFDRHV8", 2025: "_RFDRHV9"}
SKIN_CANCER = {2020: "CHCSCNCR", 2022: "CHCSCNC1", 2025: "CHCSCNC1"}

YES_NO = {1: "Yes", 2: "No"}
NO_YES = {1: "No", 2: "Yes"}
SAME_NAME = {
    "HeartDisease": ("_MICHD", YES_NO),
    "Smoking": ("SMOKE100", YES_NO),
    "Stroke": ("CVDSTRK3", YES_NO),
    "DiffWalking": ("DIFFWALK", YES_NO),
    "Sex": ("SEXVAR", {1: "Male", 2: "Female"}),
    "AgeCategory": ("_AGEG5YR", dict(enumerate(heart.ORDERED["AgeCategory"], start=1))),
    "Race": ("_IMPRACE", {1: "White", 2: "Black", 3: "Asian", 4: "American Indian/Alaskan Native",
                          5: "Hispanic", 6: "Other"}),
    "Diabetic": ("DIABETE4", {1: "Yes", 2: "Yes (during pregnancy)", 3: "No", 4: "No, borderline diabetes"}),
    "PhysicalActivity": ("_TOTINDA", YES_NO),
    "GenHealth": ("GENHLTH", {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}),
    "Asthma": ("ASTHMA3", YES_NO),
    "KidneyDisease": ("CHCKDNY2", YES_NO),
}
WEIGHT = "_LLCPWT"


def sources(year):
    """Which CDC column, and which codes, give each answer in this year."""
    return {**SAME_NAME, "AlcoholDrinking": (DRINKING[year], NO_YES), "SkinCancer": (SKIN_CANCER[year], YES_NO)}


def columns_needed(year):
    return [column for column, _ in sources(year).values()] + [
        "_BMI5", "PHYSHLTH", "MENTHLTH", "SLEPTIM1", WEIGHT]


def days(codes):
    """Days in the past 30: the code 88 means none, and 77 and 99 mean no answer."""
    return codes.where(codes.between(1, 30)).mask(codes == 88, 0)


def recode(raw, year):
    """Turn CDC codes into the wording of the 2020 training file. Unanswered questions become missing."""
    if missing := set(columns_needed(year)) - set(raw.columns):
        raise ValueError(f"Missing columns for {year}: {sorted(missing)}")
    answers = {name: raw[column].map(codes) for name, (column, codes) in sources(year).items()}
    return pd.DataFrame({**answers,
                         "BMI": raw["_BMI5"] / 100,
                         "PhysicalHealth": days(raw["PHYSHLTH"]),
                         "MentalHealth": days(raw["MENTHLTH"]),
                         "SleepTime": raw["SLEPTIM1"].where(raw["SLEPTIM1"].between(1, 24)),
                         "Weight": raw[WEIGHT]})


def read_cdc(year):
    """Read only the needed columns from the CDC's zipped SAS transport file."""
    with zipfile.ZipFile(DATA / f"LLCP{year}XPT.zip") as archive, archive.open(archive.namelist()[0]) as file:
        parts = pd.read_sas(file, format="xport", chunksize=50_000)
        return pd.concat([part[columns_needed(year)] for part in parts], ignore_index=True)


def load_year(year):
    """Return the answers, the 0/1 target and the survey weights for one rebuilt year."""
    X, y = heart.load_data(DATA / f"heart_{year}_from_cdc.csv")
    return X.drop(columns="Weight"), y, X["Weight"].to_numpy()


def equal_share_saving(y, model, rule, rule_cutoff):
    """How many fewer people the model invites (%) when it finds as many cases as the simple rule."""
    simple = heart.decision_summary(y, rule, rule_cutoff)
    matched = heart.threshold_for_recall(y, model, simple["Recall"] - 1e-12)
    return (1 - heart.decision_summary(y, model, matched)["Flagged"] / simple["Flagged"]) * 100


def year_results(y, model, rule, model_cutoff, rule_cutoff, repeats=300):
    """Main results for one year with 95% bootstrap intervals. Models and cut-offs stay fixed."""
    y, model, rule = map(np.asarray, (y, model, rule))

    def measure(i):
        a = heart.decision_summary(y[i], model[i], model_cutoff)
        b = heart.decision_summary(y[i], rule[i], rule_cutoff)
        return {"ROC AUC, model": roc_auc_score(y[i], model[i]),
                "ROC AUC, age and sex": roc_auc_score(y[i], rule[i]),
                "Invited per 1,000, model": a["Flagged"] * 1000,
                "Cases found, model (%)": a["Recall"] * 100,
                "Invited people who are cases, model (%)": a["Precision"] * 100,
                "Invited per 1,000, age and sex": b["Flagged"] * 1000,
                "Cases found, age and sex (%)": b["Recall"] * 100,
                "Fewer invitations for equal cases found (%)": equal_share_saving(y[i], model[i], rule[i], rule_cutoff),
                "Mean predicted minus observed rate (points)": (model[i].mean() - y[i].mean()) * 100}

    rng = np.random.default_rng(heart.SEED)
    draws = pd.DataFrame([measure(rng.integers(0, len(y), len(y))) for _ in range(repeats)])
    return pd.DataFrame({"Result": pd.Series(measure(np.arange(len(y)))),
                         "Low": draws.quantile(0.025), "High": draws.quantile(0.975)})


def shift_for_rate(probability, rate):
    """The shift in log-odds that makes the mean probability equal `rate`."""
    odds = logit(probability)
    return brentq(lambda shift: expit(odds + shift).mean() - rate, -10, 10)


def apply_shift(probability, shift):
    """Move every probability by the same log-odds. The order of people does not change."""
    return expit(logit(probability) + shift)


def weighted_summary(y, probability, cutoff, weight):
    """Shares invited and found when each person counts for the adults they represent."""
    y, invited = np.asarray(y), np.asarray(probability) >= cutoff
    return {"Invited": np.average(invited, weights=weight),
            "Cases found": np.average(invited[y == 1], weights=weight[y == 1])}


def main(years):
    for year in years:
        everyone = recode(read_cdc(year), year)
        complete = everyone.dropna()
        complete.to_csv(DATA / f"heart_{year}_from_cdc.csv", index=False)
        print(f"{year}: {len(everyone):,} people, {len(complete):,} answered every question")


if __name__ == "__main__":
    main([int(year) for year in sys.argv[1:]] or [2020, 2022, 2025])
