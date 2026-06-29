from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def get_classifiers(seed: int = 42) -> dict:
    """Return a dictionary of baseline classifiers with balanced class weights."""
    return {
        "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=200, scale_pos_weight=5, random_state=seed, eval_metric="logloss"),
        "LightGBM": LGBMClassifier(n_estimators=200, class_weight="balanced", random_state=seed, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=200, auto_class_weights="Balanced", random_seed=seed, verbose=0),
    }
