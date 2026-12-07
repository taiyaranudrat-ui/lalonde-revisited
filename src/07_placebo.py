"""Step 7: two placebo tests, each with a known true effect of zero.

Matching the $1,794 benchmark cannot validate a non-experimental method: a biased
method can land close by chance, especially with CIs this wide. A placebo test asks
the identifying assumption (no unobserved confounding given X) to predict a zero.

1. Placebo treatment (in the spirit of Heckman & Hotz 1989): the 260 NSW experimental
   controls were never trained but come from the same applicant pool as the treated.
   Labelled "treated" and compared with PSID/CPS respondents, their true ATT is 0.
2. Placebo outcome (Imbens & Xu 2024): the real treated vs. PSID/CPS, but with 1975
   earnings as the outcome. Training started after 1975, so the true effect is 0.
   re75 and u75 must leave the covariate set, or the outcome would control for itself;
   the test therefore asks whether 1974 earnings plus demographics are enough.
"""
from __future__ import annotations

import pandas as pd

from common import COVS, OBS_SAMPLES, TABLES, load_clean, load_step, save_estimates

ols = load_step("02_benchmark_ols")
eb = load_step("03_entropy_balancing")
dml = load_step("04_dml")
trim = load_step("05_trimming")
viz = load_step("06_tables_figures")

PRE75 = {"re75", "u75"}
TESTS = {
    # test: (outcome, covariates for OLS/EB/propensity score, covariates for DML)
    "Placebo treatment": ("re78", COVS, dml.DML_COVS),
    "Placebo outcome": ("re75", [c for c in COVS if c not in PRE75],
                        [c for c in dml.DML_COVS if c not in PRE75]),
}


def placebo_sample(test: str, name: str) -> pd.DataFrame:
    """Analysis sample for one test and one observational comparison group."""
    obs = load_clean(name)
    if test == "Placebo outcome":
        return obs
    nsw_controls = load_clean("nsw").query("treat == 0").assign(treat=1)
    return pd.concat([nsw_controls, obs.query("treat == 0")], ignore_index=True)


def estimate_all(df: pd.DataFrame, outcome: str, covs: list[str], dml_covs: list[str]) -> list:
    """The three non-experimental estimators of step 2-4 for a given outcome and covariate set."""
    res_eb = eb.eb_att(df, covs, outcome=outcome)
    res_eb.pop("weights")
    return [("Naive OLS", ols.ols_att(df, covs, outcome=outcome)), ("Entropy balancing", res_eb),
            ("DML (IRM, ATTE)", dml.dml_att(df, dml_covs, outcome=outcome))]


def main() -> None:
    rows = []
    # Experimental reference for the placebo outcome: under randomisation the
    # treated-control gap in re75 should itself be close to zero.
    rows.append({"test": "Placebo outcome", "sample": "nsw", "trimmed": False,
                 "estimator": "Difference in means", **ols.ols_att(load_clean("nsw"), [], "re75")})
    for test, (outcome, covs, dml_covs) in TESTS.items():
        for name in OBS_SAMPLES:
            df = placebo_sample(test, name)
            # Same support rule as step 5, re-estimated on this test's sample and covariates.
            keep = trim.support_trim(df, trim.propensity_score(df, covs))
            for trimmed, sample in [(False, df), (True, df[keep].reset_index(drop=True))]:
                for estimator, res in estimate_all(sample, outcome, covs, dml_covs):
                    rows.append({"test": test, "sample": name, "trimmed": trimmed,
                                 "estimator": estimator, **res})
    save_estimates(rows, "placebo")

    # The truth is 0 in both tests, so each estimate is itself the bias.
    table = pd.DataFrame(rows)
    table["sample"] = table["sample"].map(viz.LABELS)
    table["specification"] = table.trimmed.map({False: "Full", True: "Trimmed"})
    table["ci_low"] = table.estimate - 1.96 * table.se
    table["ci_high"] = table.estimate + 1.96 * table.se
    table = table[["test", "sample", "estimator", "specification", "estimate", "se", "ci_low",
                   "ci_high", "n_treated", "n_control", "ess_control", "boot_failures"]]
    table.to_csv(TABLES / "placebo_results.csv", index=False)
    viz.to_latex(table.drop(columns="boot_failures"), TABLES / "placebo_results.tex",
                 "Placebo tests (true effect = 0 in both)",
                 {c: "{:,.0f}" for c in ["estimate", "se", "ci_low", "ci_high"]}
                 | {"ess_control": "{:,.1f}", "n_treated": "{:,}", "n_control": "{:,}"})
    for test, stem, what in [("Placebo treatment", "fig3_placebo_treatment",
                              "'Effect' of NSW control status on 1978 earnings"),
                             ("Placebo outcome", "fig4_placebo_outcome",
                              "'Effect' of training on 1975 (pre-programme) earnings")]:
        viz.fig_coefplot(table[table.test == test], benchmark=0.0, ref_label="True effect",
                         path_stem=stem, xlabel=f"{what} (1982 US$), 95% CI")
    print(table[["test", "sample", "estimator", "specification", "estimate", "se"]]
          .round(0).to_string(index=False))


if __name__ == "__main__":
    main()
