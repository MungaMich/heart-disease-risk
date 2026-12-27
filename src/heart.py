"""Data loading, modelling pipelines and evaluation for the heart disease project."""
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler

TARGET = "HeartDisease"
SEED = 42

NUMERIC = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]
ORDERED = {
    "AgeCategory": ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59",
                    "60-64", "65-69", "70-74", "75-79", "80 or older"],
    "GenHealth": ["Poor", "Fair", "Good", "Very good", "Excellent"],
}
CATEGORICAL = ["Smoking", "AlcoholDrinking", "Stroke", "DiffWalking", "Sex", "Race", "Diabetic",
               "PhysicalActivity", "Asthma", "KidneyDisease", "SkinCancer"]


def load_data(path):
    """Return the features and a 0/1 target, after checking the columns are as expected."""
    data = pd.read_csv(path)
    expected = {TARGET, *NUMERIC, *ORDERED, *CATEGORICAL}
    if missing := expected - set(data.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data[list(expected)].isna().any().any():
        raise ValueError("The file has missing values")
    return data.drop(columns=TARGET), data[TARGET].map({"No": 0, "Yes": 1}).astype(int)


def baseline_pipeline():
    """Predict the overall rate for everyone."""
    return Pipeline([("model", DummyClassifier(strategy="prior"))])


def age_sex_pipeline():
    """Logistic regression on age group and sex only: the simple rule to beat."""
    prepare = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), ["AgeCategory", "Sex"]),
    ])
    return Pipeline([("prepare", prepare), ("model", LogisticRegression(max_iter=1000))])


def logistic_pipeline(class_weight=None):
    """Logistic regression on every column, with curves for BMI and sleep."""
    prepare = ColumnTransformer([
        ("curves", Pipeline([("scale", StandardScaler()),
                             ("spline", SplineTransformer(n_knots=5, knots="quantile", extrapolation="linear"))]),
         ["BMI", "SleepTime"]),
        ("numbers", StandardScaler(), ["PhysicalHealth", "MentalHealth"]),
        ("categories", OneHotEncoder(handle_unknown="ignore"), [*ORDERED, *CATEGORICAL]),
    ])
    return Pipeline([("prepare", prepare),
                     ("model", LogisticRegression(max_iter=2000, class_weight=class_weight))])


def boosting_pipeline(**params):
    """Gradient boosted trees on every column."""
    prepare = ColumnTransformer([
        ("numbers", "passthrough", NUMERIC),
        ("ordered", OrdinalEncoder(categories=list(ORDERED.values())), list(ORDERED)),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prepare", prepare),
                     ("model", HistGradientBoostingClassifier(random_state=SEED, **params))])


def folds(n_splits=5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def split(X, y):
    """Set aside the same 20% test set everywhere: notebook, app and tests."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def tune_boosting(X, y, n_iter=15, n_splits=5):
    """Random search over the boosting settings, scored by average precision."""
    search = RandomizedSearchCV(
        boosting_pipeline(max_iter=200),
        {
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__max_leaf_nodes": [7, 15, 31, 63],
            "model__min_samples_leaf": [20, 50, 100, 200],
            "model__l2_regularization": loguniform(1e-3, 10),
        },
        n_iter=n_iter, scoring="average_precision", cv=folds(n_splits), random_state=SEED, n_jobs=4,
    )
    return search.fit(X, y)


def scores(y, probability):
    return {"ROC AUC": roc_auc_score(y, probability),
            "Average precision": average_precision_score(y, probability),
            "Brier score": brier_score_loss(y, probability)}


def threshold_for_recall(y, probability, recall=0.75):
    """Highest cut-off that still finds at least `recall` of the true cases."""
    cases = np.sort(np.asarray(probability)[np.asarray(y) == 1])[::-1]
    return cases[int(np.ceil(recall * len(cases))) - 1]


def decision_summary(y, probability, threshold):
    """What happens when everyone at or above the cut-off is flagged."""
    y, flagged = np.asarray(y), np.asarray(probability) >= threshold
    found = int((flagged & (y == 1)).sum())
    return {"Flagged": flagged.mean(), "Recall": found / (y == 1).sum(),
            "Precision": found / flagged.sum() if flagged.any() else np.nan,
            "Accuracy": (flagged == (y == 1)).mean()}


def bootstrap_gap(y, first, second, metric=average_precision_score, repeats=300):
    """Difference in a metric (first minus second) with a 95% bootstrap interval."""
    y, first, second = map(np.asarray, (y, first, second))
    rng = np.random.default_rng(SEED)
    gaps = []
    for _ in range(repeats):
        i = rng.integers(0, len(y), len(y))
        gaps.append(metric(y[i], first[i]) - metric(y[i], second[i]))
    low, high = np.percentile(gaps, [2.5, 97.5])
    return metric(y, first) - metric(y, second), low, high


def headline_intervals(y, first, second, first_cutoff, second_cutoff, repeats=1000):
    """Main results for two fixed rules, with 95% bootstrap intervals over the people tested.

    Both rules are scored on the same resampled people, so the gap between them is paired.
    The models and cut-offs stay fixed, so uncertainty from retraining is not included.
    """
    y, first, second = map(np.asarray, (y, first, second))

    def measure(i):
        a = decision_summary(y[i], first[i], first_cutoff)
        b = decision_summary(y[i], second[i], second_cutoff)
        return {"Invited per 1,000, model": a["Flagged"] * 1000,
                "Invited per 1,000, age and sex": b["Flagged"] * 1000,
                "Fewer invitations (%)": (1 - a["Flagged"] / b["Flagged"]) * 100,
                "Cases found, model (%)": a["Recall"] * 100,
                "Cases found, age and sex (%)": b["Recall"] * 100,
                "Difference in cases found (points)": (a["Recall"] - b["Recall"]) * 100,
                "Invited people who are cases, model (%)": a["Precision"] * 100,
                "ROC AUC, model": roc_auc_score(y[i], first[i]),
                "Average precision, model": average_precision_score(y[i], first[i])}

    rng = np.random.default_rng(SEED)
    draws = pd.DataFrame([measure(rng.integers(0, len(y), len(y))) for _ in range(repeats)])
    return pd.DataFrame({"Result": pd.Series(measure(np.arange(len(y)))),
                         "Low": draws.quantile(0.025), "High": draws.quantile(0.975)})


def share_interval(found, total, z=1.96):
    """95% Wilson interval for a share, which behaves well in small groups."""
    share = found / total
    middle = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return middle - half, middle + half


def cutoff_table(y, probability, cutoffs, groups):
    """Count people, cases, invitations and cases found at each cut-off, for each group."""
    y, probability = np.asarray(y), np.asarray(probability)
    rows = []
    for cutoff in cutoffs:
        invited = probability >= cutoff
        frame = pd.DataFrame({"group": np.asarray(groups), "people": 1, "cases": y,
                              "invited": invited.astype(int), "found": (invited & (y == 1)).astype(int)})
        rows.append(frame.groupby("group").sum().reset_index().assign(cutoff=cutoff))
    return pd.concat(rows, ignore_index=True)


def group_report(X, y, probability, threshold, column):
    """Compare performance across the groups in one column."""
    rows = {}
    for group, index in X.groupby(column).groups.items():
        truth, score = y.loc[index], pd.Series(probability, index=X.index).loc[index]
        summary = decision_summary(truth, score, threshold)
        low, high = share_interval(summary["Recall"] * truth.sum(), truth.sum())
        rows[group] = {"People": len(index), "Cases": int(truth.sum()), "Observed rate": truth.mean(),
                       "Mean predicted": score.mean(), "ROC AUC": roc_auc_score(truth, score),
                       "Flagged": summary["Flagged"], "Recall": summary["Recall"],
                       "Recall low": low, "Recall high": high, "Precision": summary["Precision"]}
    return pd.DataFrame(rows).T
