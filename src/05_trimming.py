"""Step 5: propensity-score overlap trimming, then re-run the estimators.

Rule: estimate a logit propensity score e(x) and keep only controls whose e(x)
lies within [min, max] of the treated units' scores. All treated units are kept,
so the estimand is still the ATT for the full DW treated sample and the $1,794
benchmark remains the right yardstick.

Why not Crump et al. (2009)'s 0.1 <= e(x) <= 0.9 rule? It also drops treated
units with high e(x), so trimmed estimates would target the ATT of a selected
subpopulation, not the experimental ATT. Any rule that drops treated units
changes the estimand; this one deliberately does not.
"""
from __future__ import annotations

import pandas as pd
import statsmodels.api as sm

from common import CLEAN, COVS, OBS_SAMPLES, load_clean, load_step, save_estimates

ols = load_step("02_benchmark_ols")
eb = load_step("03_entropy_balancing")
dml = load_step("04_dml")


def propensity_score(df: pd.DataFrame, covs: list[str]) -> pd.Series:
    """Fitted P(treat=1 | X) from a logit on the DW covariate set."""
    X = sm.add_constant(df[covs].astype(float))
    fit = sm.Logit(df["treat"], X).fit(method="newton", maxiter=200, disp=False)
    return pd.Series(fit.predict(X), index=df.index, name="pscore")


def support_trim(df: pd.DataFrame, ps: pd.Series) -> pd.Series:
    """Boolean keep-mask: all treated, plus controls inside the treated e(x) support."""
    lo, hi = ps[df.treat == 1].min(), ps[df.treat == 1].max()
    return (df.treat == 1) | ps.between(lo, hi)


def main() -> None:
    rows = []
    for name in OBS_SAMPLES:
        df = load_clean(name)
        ps = propensity_score(df, COVS)
        keep = support_trim(df, ps)
        # Saved for the overlap figure and the balance table.
        df.assign(pscore=ps, keep=keep)[["treat", "pscore", "keep"]].to_csv(
            CLEAN / f"pscore_{name}.csv", index=False)
        trimmed = df[keep].reset_index(drop=True)
        trimmed.to_csv(CLEAN / f"{name}_trimmed.csv", index=False)
        print(f"{name}: kept {int((trimmed.treat == 0).sum())} of "
              f"{int((df.treat == 0).sum())} controls, all {int(df.treat.sum())} treated")

        res_eb = eb.eb_att(trimmed, COVS)
        res_eb.pop("weights")
        for estimator, res in [("Naive OLS", ols.ols_att(trimmed, COVS)),
                               ("Entropy balancing", res_eb),
                               ("DML (IRM, ATTE)", dml.dml_att(trimmed))]:
            rows.append({"sample": name, "trimmed": True, "estimator": estimator, **res})
    save_estimates(rows, "trimmed")
    print(pd.DataFrame(rows)[["sample", "estimator", "estimate", "se"]].round(0))


if __name__ == "__main__":
    main()
