# Who is likely to report heart disease?

**A model using 17 simple survey answers finds about three in four people who report heart disease, with about 30% fewer invitations than a rule based on age and sex** (95% interval 29% to 31%). Per 1,000 people, that is 271 invitations instead of 386. You can explore the trade-off in a small [web app](https://heart-check-invitations.streamlit.app/).

![Precision and recall for three models, and predicted against observed rates](images/model_performance.png)

> The model recognises people who already report heart disease. It does not predict who will develop it, and it is not a medical tool.

## The app

**[Open the live app](https://heart-check-invitations.streamlit.app/)**

Move the cut-off to see how many people are invited, how many cases are found, and which groups are missed. The app shows results for groups and does not estimate anyone's own risk.

![The web app showing invitations, cases found and cases missed at a 10% cut-off](images/app.png)

## What I did

- Used 319,795 responses from the 2020 US health survey run by the CDC. Only 8.6% report heart disease.
- Built scikit-learn pipelines, so that scaling and encoding are learned from training data only.
- Compared an age and sex rule, logistic regression, and boosted trees tuned with a random search and cross-validation.
- Chose the model and the cut-off on training data, and used the test set once at the end.
- Checked calibration, repeated rows, class weights, and results by sex and race.

## Results on the test set

| Model | ROC AUC | Average precision | Invited | Cases found |
| --- | --- | --- | --- | --- |
| Age and sex | 0.760 | 0.206 | 38.6% | 73.5% |
| **Logistic regression (final)** | 0.837 | 0.350 | 27.1% | 74.5% |
| Boosted trees | 0.841 | 0.352 | 26.9% | 74.6% |

The 95% intervals for the final model are 0.832 to 0.842 for ROC AUC, 0.337 to 0.364 for average precision, and 73.2% to 75.6% for cases found. They cover chance in who was tested, not retraining or a new population.

- **The simpler model is enough.** Boosted trees did not clearly improve on logistic regression.
- **One cut-off does not treat everyone alike.** It finds 80% of cases in men (79% to 82%) but 66% in women (64% to 68%).
- **Most people flagged do not report heart disease.** About one in four does, so the model could support an invitation to a check but not a diagnosis.

## Does it still work on later surveys?

I tested the unchanged 2020 model on 339,264 people surveyed in 2022 and 279,559 surveyed in 2025, rebuilt from the CDC's original files.

![Invitations in 2020, 2022 and 2025, and predicted against observed rates in 2025](images/later_survey.png)

| Survey year | ROC AUC | Invited per 1,000 | Cases found | Fewer invitations than age and sex, for equal cases found |
| --- | --- | --- | --- | --- |
| 2020 test set | 0.837 | 271 | 74.5% | 32% |
| 2022 | 0.840 | 293 | 77.0% | 29% |
| 2025 | 0.835 | 327 | 80.1% | 29% |

- **It still ranks people well**, and keeps most of its advantage over age and sex.
- **Its probabilities drift.** By 2025 it predicts 10.2% on average when 8.9% report heart disease, so the same cut-off invites more people than planned.
- **A small update is enough.** Lowering every probability by one fixed amount works as well as retraining the model.
- **The gap between men and women remains**, at about 14 points.

The full test is in [notebooks/later_survey_test.ipynb](notebooks/later_survey_test.ipynb).

## Limits

The answers are self-reported and collected at one time, so some may be results of heart disease. The cleaned file has no survey weights, so the rates describe the respondents, not the US population. The later test covers the same survey in the same country, so the model would need testing on local data before use elsewhere.

## Run it yourself

Tested with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
streamlit run app/streamlit_app.py
jupyter notebook notebooks/heart_disease_risk.ipynb
```

The app and the tests run without the full dataset. The notebook needs it: see [data/README.md](data/README.md). It takes a few minutes because it tunes a model. The later survey test has its own notebook and needs three more files from the CDC, described in the same place.

## Files

| Path | Contents |
| --- | --- |
| `notebooks/heart_disease_risk.ipynb` | The full analysis with explanations |
| `notebooks/later_survey_test.ipynb` | The test on the 2022 and 2025 surveys |
| `src/heart.py` | Pipelines and evaluation |
| `src/later_survey.py` | Rebuilds later survey years from the CDC files and scores them |
| `src/build_app_data.py` | Rebuilds the summary files the app reads |
| `app/streamlit_app.py` | The web app |
| `tests/` | Checks, including that preparation never learns from held-out rows |

## Licence and data credit

The code is under the [MIT licence](LICENSE). The summary files in `app/data/` are derived from the data below and keep its licence.

Kumar and Pande, [BRFSS 2020 Heart Disease Dataset (Cleaned Version)](https://zenodo.org/records/15364962), CC BY 4.0, from the CDC's [2020 Behavioral Risk Factor Surveillance System](https://www.cdc.gov/BRFSS/annual_data/annual_2020.html). The later survey years come directly from the CDC: [2022](https://www.cdc.gov/brfss/annual_data/annual_2022.html) and [2025](https://www.cdc.gov/brfss/annual_data/annual_2025.html). This is an independent project, not a CDC product.
