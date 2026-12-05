import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def prepare_matrix(df, features):
    if not features or len(features) < 2:
        raise ValueError('Select at least two attributes for clustering.')
    X = df[features].copy()
    categorical = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    numerical = [c for c in X.columns if c not in categorical]
    transformers = []
    if numerical:
        num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
        transformers.append(('num', num_pipe, numerical))
    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown='ignore', sparse=True)
        cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), ('onehot', encoder)])
        transformers.append(('cat', cat_pipe, categorical))
    transformer = ColumnTransformer(transformers, remainder='drop')
    matrix = transformer.fit_transform(X)
    return matrix, transformer, numerical, categorical
