"""Predicting the income class of adults (simple variant)"""
import pandas as pd
from sklearn import compose, preprocessing, tree, pipeline

raw_data = pd.read_csv("adult_train.csv", na_values='', index_col=0)
data = raw_data.dropna()

labels = preprocessing.label_binarize(data['income-per-year'], classes=['>50K', '<=50K'])

feature_transformation = compose.ColumnTransformer(transformers=[
    ('categorical', preprocessing.OneHotEncoder(handle_unknown='ignore'), ['education', 'workclass']),
    ('numeric', preprocessing.StandardScaler(), ['age', 'hours-per-week'])
])

income_pipeline = pipeline.Pipeline([
    ('features', feature_transformation),
    ('classifier', tree.DecisionTreeClassifier())])

income_pipeline.fit(data, labels)
print(income_pipeline.score(data, labels))
