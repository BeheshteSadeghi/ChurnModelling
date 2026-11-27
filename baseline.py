from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

data = pd.read_csv(Path(__file__).with_name('Churn.csv'))
target = data.pop('Exited')
features = data.drop(columns=['RowNumber', 'CustomerId', 'Surname'])
train_x, test_x, train_y, test_y = train_test_split(features, target, test_size=.2, stratify=target, random_state=42)
preprocess = ColumnTransformer([
    ('numeric', StandardScaler(), make_column_selector(dtype_include='number')),
    ('categorical', OneHotEncoder(handle_unknown='ignore'), make_column_selector(dtype_exclude='number')),
])
models = {
    'majority class': DummyClassifier(strategy='most_frequent'),
    'weighted logistic regression': make_pipeline(preprocess, LogisticRegression(class_weight='balanced', max_iter=1000)),
}
for name, model in models.items():
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    scores = model.predict_proba(test_x)[:, 1]
    print(f'{name:30} F1 {f1_score(test_y, predicted):.3f} | '
          f'precision {precision_score(test_y, predicted, zero_division=0):.3f} | '
          f'recall {recall_score(test_y, predicted):.3f} | AP {average_precision_score(test_y, scores):.3f}')
