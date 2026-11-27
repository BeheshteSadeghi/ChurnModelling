# Bank Customer Churn

Evaluates a weighted churn classifier on an imbalanced bank customer sample.

[Run the project](#quick-start) · [Verification](#verification) · [Files](#repository-map)

| | |
| --- | --- |
| Stack | Python · scikit-learn · pandas |
| Entry point | [`baseline.py`](baseline.py) |
| Focus | customer-churn · classification · imbalanced-data · scikit-learn |

## How it works

`Customer records → stratified split → train-only preprocessing → classification metrics`

## Quick start

```sh
python -m pip install -r requirements.txt
python baseline.py
```

The benchmark removes record IDs and surnames, then fits encoding and scaling on training rows only. It reports F1, precision, recall, and average precision because the positive class is less common.

[ChurnModelling.ipynb](ChurnModelling.ipynb) contains the original EDA and exploratory comparison of CatBoost, Gradient Boosting, AdaBoost, Random Forest, and Extra Trees. Its experimental numbers use a different evaluation protocol.

## Verification

Weighted logistic regression achieved F1 0.499 and average precision 0.468 on the bundled holdout.

## Repository map

| Path | Purpose |
| --- | --- |
| [`baseline.py`](baseline.py) | Holdout benchmark |
| [`ChurnModelling.ipynb`](ChurnModelling.ipynb) | Exploration and model comparison |
| [`Churn.csv`](Churn.csv) | Sample |

## Scope

The benchmark is a supervised study on one sample. Operating thresholds would need evaluation for any real use.
