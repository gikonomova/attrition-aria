import numpy as np
import pandas as pd


def run_pc_algorithm(data: np.ndarray, alpha: float = 0.05):
    """Run PC algorithm using causal-learn with Fisher-Z independence test.

    Parameters
    ----------
    data : np.ndarray
        Numeric data matrix (n_samples, n_features).
    alpha : float
        Significance level for conditional independence tests.

    Returns
    -------
    cg : causal-learn CausalGraph object
    """
    try:
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.utils.cit import fisherz
        cg = pc(data, alpha=alpha, indep_test=fisherz)
        return cg
    except ImportError:
        raise ImportError("Install causal-learn: pip install causal-learn")
