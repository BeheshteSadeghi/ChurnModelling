# Bank Customer Churn Analysis

Estimate whether a bank customer exits. The reproducible benchmark compares a weighted classifier with a majority-class baseline on a stratified holdout.

```sh
python -m pip install -r requirements.txt
python baseline.py
```

The benchmark removes record IDs and surnames, then fits encoding and scaling on training rows only. It reports F1, precision, recall, and average precision because the positive class is less common.

[ChurnModelling.ipynb](ChurnModelling.ipynb) contains the original EDA and exploratory comparison of CatBoost, Gradient Boosting, AdaBoost, Random Forest, and Extra Trees. Its experimental numbers use a different evaluation protocol.

## Example result

On the bundled holdout, weighted logistic regression achieved **0.499 F1** with **0.700 recall**. Average precision was **0.468** versus a positive-class prevalence of **0.203**.
