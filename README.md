# Credit Card Fraud Detection

A re-evaluation of my 2019 project: how much do model results and rankings change
when the evaluation reflects time order, the real class ratio and the cost of errors?

## Run

1. Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. `pip install -r requirements.txt`
3. `python fraud_pipeline.py --data creditcard.csv --out results`

## Protocol

- Exact duplicate rows are removed.
- 60/20/20 train, validation, test: chronological, and stratified random (5 seeds).
- Scaling and SMOTE are fitted on training data only.
- The alert threshold is chosen on validation data by cost, then applied once to test.
- Cost = amount of missed fraud + review cost per alert (5 EUR is an assumption).

## Limitations

- The data covers about two days, so long-term drift and realistic label delay cannot be studied.
- V1 to V28 are anonymised PCA components, and how that PCA was fitted is unknown to me.
- There are very few frauds in each test set, so intervals are wide.

## Credits

- Dataset: Machine Learning Group, Universite Libre de Bruxelles (see the Kaggle page for terms).
- Earlier exploratory notebooks adapted from public Kaggle work are credited in `ATTRIBUTION.md`.
