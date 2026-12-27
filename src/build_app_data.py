"""Rebuild the small summary files that the web app reads. No individual answers are saved."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

import heart

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "app" / "data"
CUTOFFS = np.round(np.arange(0.01, 0.4001, 0.005), 3)
GROUPS = {"Sex": "Sex", "Age group": "AgeCategory", "Race": "Race"}


def main():
    X, y = heart.load_data(ROOT / "data" / "heart_2020_cleaned.csv")
    X_train, X_test, y_train, y_test = heart.split(X, y)
    model, simple = heart.logistic_pipeline(), heart.age_sex_pipeline()

    held_out = cross_val_predict(model, X_train, y_train, cv=heart.folds(), method="predict_proba", n_jobs=-1)[:, 1]
    chosen = heart.threshold_for_recall(y_train, held_out, recall=0.75)
    p_model = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    p_simple = simple.fit(X_train, y_train).predict_proba(X_test)[:, 1]

    everyone = np.repeat("Everyone", len(X_test))
    tables = [heart.cutoff_table(y_test, p_model, CUTOFFS, everyone).assign(view="Everyone")]
    for view, column in GROUPS.items():
        tables.append(heart.cutoff_table(y_test, p_model, CUTOFFS, X_test[column]).assign(view=view))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = ["view", "group", "cutoff", "people", "cases", "invited", "found"]
    pd.concat(tables)[columns].to_csv(OUTPUT / "model_cutoffs.csv", index=False)

    # The age and sex rule has few distinct scores, so every one of them is kept
    steps = np.r_[np.unique(p_simple), 1.01]
    heart.cutoff_table(y_test, p_simple, steps, everyone).drop(columns="group").to_csv(
        OUTPUT / "age_sex_cutoffs.csv", index=False)
    print(f"Cut-off chosen in the notebook: {chosen:.4f}")


if __name__ == "__main__":
    main()
