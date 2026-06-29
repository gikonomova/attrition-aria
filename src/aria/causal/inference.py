import pandas as pd
import numpy as np


def estimate_ate_dowhy(df: pd.DataFrame, treatment: str, outcome: str, common_causes: list) -> dict:
    """Estimate ATE using DoWhy backdoor adjustment.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    treatment : str
        Name of the treatment column.
    outcome : str
        Name of the outcome column.
    common_causes : list
        List of common cause (confounder) column names.

    Returns
    -------
    dict with keys: ate, ci_lower, ci_upper (or error).
    """
    try:
        import dowhy
        from dowhy import CausalModel
        model = CausalModel(
            data=df,
            treatment=treatment,
            outcome=outcome,
            common_causes=common_causes,
        )
        identified = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            identified,
            method_name="backdoor.linear_regression",
            confidence_intervals=True,
        )
        return {
            "ate": estimate.value,
            "ci_lower": estimate.get_confidence_intervals()[0],
            "ci_upper": estimate.get_confidence_intervals()[1],
        }
    except Exception as e:
        return {"error": str(e)}
