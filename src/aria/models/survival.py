import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv


def fit_kaplan_meier(df: pd.DataFrame, duration_col: str, event_col: str, group_col: str = None):
    """Fit Kaplan-Meier estimator, optionally stratified by group."""
    kmf = KaplanMeierFitter()
    if group_col:
        groups = df[group_col].unique()
        fitters = {}
        for g in groups:
            mask = df[group_col] == g
            kmf_g = KaplanMeierFitter()
            kmf_g.fit(df.loc[mask, duration_col], df.loc[mask, event_col], label=str(g))
            fitters[g] = kmf_g
        return fitters
    kmf.fit(df[duration_col], df[event_col])
    return kmf


def fit_cox(df: pd.DataFrame, duration_col: str, event_col: str) -> CoxPHFitter:
    """Fit penalized Cox Proportional Hazards model."""
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df, duration_col=duration_col, event_col=event_col)
    return cph


def fit_rsf(X_train, y_train, seed: int = 42) -> RandomSurvivalForest:
    """Fit Random Survival Forest."""
    rsf = RandomSurvivalForest(n_estimators=200, random_state=seed, n_jobs=-1)
    rsf.fit(X_train, y_train)
    return rsf
