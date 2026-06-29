import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


def fairness_report(y_true: pd.Series, y_pred: pd.Series, sensitive_col: pd.Series) -> pd.DataFrame:
    """Compute TPR, FPR, precision per sensitive group.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth binary labels.
    y_pred : pd.Series
        Predicted binary labels.
    sensitive_col : pd.Series
        Sensitive attribute column (e.g., Gender, AgeGroup).

    Returns
    -------
    pd.DataFrame with per-group fairness metrics.
    """
    results = []
    for group in sensitive_col.unique():
        mask = sensitive_col == group
        yt, yp = y_true[mask], y_pred[mask]
        if len(yt) < 10:
            continue
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        results.append({
            "group": group,
            "n": len(yt),
            "attrition_rate": yt.mean().round(3),
            "predicted_rate": yp.mean().round(3),
            "tpr": (tp / (tp + fn) if (tp + fn) > 0 else np.nan),
            "fpr": (fp / (fp + tn) if (fp + tn) > 0 else np.nan),
            "precision": (tp / (tp + fp) if (tp + fp) > 0 else np.nan),
        })
    return pd.DataFrame(results)
