"""Step 2: experimental benchmark and naive OLS on the observational samples."""
from __future__ import annotations

import pandas as pd
import statsmodels.api as sm

from common import COVS, OBS_SAMPLES, load_clean, save_estimates


def ols_att(df: pd.DataFrame, covs: list[str], outcome: str = "re78") -> dict:
    """Coefficient on `treat` from OLS of `outcome` on treat + covs, with HC1 robust SEs.

    With no covariates this is the difference in means, which identifies the ATT
    (and ATE) under randomisation. With covariates it equals the ATT only if
    effects are homogeneous: otherwise OLS gives a conditional-variance-weighted
    average of effects, which is a second reason naive OLS need not hit the ATT.
    """
    X = sm.add_constant(df[["treat"] + covs].astype(float))
    fit = sm.OLS(df[outcome], X).fit(cov_type="HC1")
    return {"estimate": fit.params["treat"], "se": fit.bse["treat"],
            "n_treated": int(df.treat.sum()), "n_control": int((df.treat == 0).sum())}


def main() -> None:
    nsw = load_clean("nsw")
    rows = [
        # The benchmark is the ATT: randomisation happened among applicants, so
        # the experiment speaks only for the kind of people who enrolled.
        {"sample": "nsw", "trimmed": False, "estimator": "Difference in means", **ols_att(nsw, [])},
        {"sample": "nsw", "trimmed": False, "estimator": "OLS + covariates", **ols_att(nsw, COVS)},
    ]
    for name in OBS_SAMPLES:
        rows.append({"sample": name, "trimmed": False, "estimator": "Naive OLS",
                     **ols_att(load_clean(name), COVS)})
    save_estimates(rows, "benchmark_ols")
    print(pd.DataFrame(rows)[["sample", "estimator", "estimate", "se"]].round(0))


if __name__ == "__main__":
    main()
