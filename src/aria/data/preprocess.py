import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def preprocess(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Drop zero-variance cols, encode target, return X, y."""
    df = df.drop(columns=config["data"]["drop_columns"], errors="ignore")
    y = (df[config["data"]["target"]] == "Yes").astype(int)
    X = df.drop(columns=[config["data"]["target"]])
    # encode OverTime and other binary cats
    X["OverTime"] = (X["OverTime"] == "Yes").astype(int)
    X["Gender"] = (X["Gender"] == "Male").astype(int)
    # one-hot for multi-class categoricals
    cat_cols = X.select_dtypes("object").columns.tolist()
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    return X, y


def build_sklearn_pipeline(numeric_features: list, categorical_features: list) -> Pipeline:
    """Return a sklearn ColumnTransformer pipeline."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])
    return preprocessor
