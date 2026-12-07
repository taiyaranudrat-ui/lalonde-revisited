"""Step 4: double/debiased ML (Chernozhukov et al. 2018), interactive regression model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from doubleml import DoubleMLData, DoubleMLIRM
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from common import BASE_COVS, OBS_SAMPLES, SEED, load_clean, save_estimates

# Forests find nonlinearities on their own, so the hand-built squares are dropped;
# the zero-earnings dummies stay, since they are the same information trees would
# otherwise have to rediscover from a point mass at zero.
DML_COVS = BASE_COVS + ["u74", "u75"]


def dml_att(df: pd.DataFrame, covs: list[str] = DML_COVS, seed: int = SEED,
            outcome: str = "re78") -> dict:
    """ATT from DoubleMLIRM with score='ATTE', random-forest nuisances, 5-fold cross-fitting.

    The ATTE score needs only E[Y | D=0, X] and the propensity score: with the
    estimand being the ATT, controls are what we must model, not the treated.
    Cross-fitting removes the own-observation overfitting bias of flexible learners,
    and the orthogonal score makes first-stage errors enter only second order.
    """
    # DoubleML draws its fold assignment from NumPy's global RNG.
    np.random.seed(seed)
    data = DoubleMLData(df, y_col=outcome, d_cols="treat", x_cols=covs)
    forest = {"n_estimators": 500, "min_samples_leaf": 5, "random_state": seed, "n_jobs": -1}
    model = DoubleMLIRM(
        data, ml_g=RandomForestRegressor(**forest), ml_m=RandomForestClassifier(**forest),
        n_folds=5, score="ATTE",
        # Propensities are truncated at [0.01, 0.99] (package default). This
        # matters in PSID/CPS, where many controls have near-zero propensity scores.
        trimming_threshold=0.01,
    ).fit()
    return {"estimate": model.coef[0], "se": model.se[0],
            "n_treated": int(df.treat.sum()), "n_control": int((df.treat == 0).sum())}


def main() -> None:
    rows = [{"sample": name, "trimmed": False, "estimator": "DML (IRM, ATTE)",
             **dml_att(load_clean(name))} for name in OBS_SAMPLES]
    save_estimates(rows, "dml")
    print(pd.DataFrame(rows)[["sample", "estimator", "estimate", "se"]].round(0))


if __name__ == "__main__":
    main()
