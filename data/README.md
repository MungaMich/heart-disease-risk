# Data

Download `heart_2020_cleaned.csv` (23 MB) from [Zenodo](https://zenodo.org/records/15364962) and save it in this folder.

- **Rows:** 319,795 adults. **Columns:** 18.
- **Cleaned version:** Koushal Kumar and BP Pande, *BRFSS 2020 Heart Disease Dataset (Cleaned Version)*, version 3, 2025, DOI 10.5281/zenodo.15364962, licence CC BY 4.0.
- **Original source:** the CDC's [2020 Behavioral Risk Factor Surveillance System](https://www.cdc.gov/BRFSS/annual_data/annual_2020.html), a telephone survey of US adults.

`HeartDisease` is "Yes" when a person reports ever having had coronary heart disease or a heart attack.

## Later survey years

`notebooks/later_survey_test.ipynb` needs three more files from the CDC, about 217 MB in total. Save the zip files in this folder without unpacking them:

- [LLCP2020XPT.zip](https://www.cdc.gov/brfss/annual_data/2020/files/LLCP2020XPT.zip)
- [LLCP2022XPT.zip](https://www.cdc.gov/brfss/annual_data/2022/files/LLCP2022XPT.zip)
- [LLCP2025XPT.zip](https://www.cdc.gov/brfss/annual_data/2025/files/LLCP2025XPT.zip)

Then run `python src/later_survey.py` from the project folder. It takes about a minute, needs a few GB of memory, and writes one `heart_<year>_from_cdc.csv` file per year. The rebuilt 2020 file has the same answers as the cleaned version above.
