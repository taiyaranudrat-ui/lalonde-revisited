"""Step 6: assemble the main results table, the balance table and both figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed for reproducibility
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BASE_COVS, CLEAN, FIGURES, OBS_SAMPLES, TABLES, load_clean

LABELS = {"nsw": "NSW experimental", "psid": "PSID-1", "cps": "CPS-1"}
ESTIMATORS = ["Difference in means", "OLS + covariates", "Naive OLS", "Entropy balancing",
              "DML (IRM, ATTE)"]
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#8a8a8a"


def main_table() -> pd.DataFrame:
    """Every estimator x {full, trimmed}, with CIs and the gap from the experimental ATT."""
    est = pd.concat([pd.read_csv(TABLES / f"est_{n}.csv") for n in
                     ["benchmark_ols", "entropy_balancing", "dml", "trimmed"]], ignore_index=True)
    benchmark = est.loc[est.estimator == "Difference in means", "estimate"].item()
    est["ci_low"], est["ci_high"] = est.estimate - 1.96 * est.se, est.estimate + 1.96 * est.se
    est["gap_vs_benchmark"] = est.estimate - benchmark
    est["specification"] = np.where(est.trimmed, "Trimmed", "Full")
    # Ordered categoricals give a reading order (benchmark first) rather than alphabetical.
    est["sample"] = pd.Categorical(est["sample"].map(LABELS), list(LABELS.values()), ordered=True)
    est["estimator"] = pd.Categorical(est.estimator, ESTIMATORS, ordered=True)
    cols = ["sample", "estimator", "specification", "estimate", "se", "ci_low", "ci_high",
            "gap_vs_benchmark", "n_treated", "n_control", "ess_control", "boot_failures"]
    return est.sort_values(["sample", "specification", "estimator"])[cols].reset_index(drop=True)


def balance_table() -> pd.DataFrame:
    """Treated means vs. raw, entropy-balanced and trimmed control means, per sample."""
    out = []
    covs = BASE_COVS + ["u74", "u75"]
    for name in OBS_SAMPLES:
        df = load_clean(name)
        ctrl = df[df.treat == 0]
        w = pd.read_csv(CLEAN / f"eb_weights_{name}.csv", index_col=0)["eb_weight"]
        trimmed = load_clean(f"{name}_trimmed")
        out.append(pd.DataFrame({
            "sample": LABELS[name], "covariate": covs,
            "treated": df.loc[df.treat == 1, covs].mean().values,
            "control_raw": ctrl[covs].mean().values,
            "control_entropy_balanced": (ctrl.loc[w.index, covs].mul(w, axis=0)).sum().values,
            "control_trimmed": trimmed.loc[trimmed.treat == 0, covs].mean().values,
        }))
    return pd.concat(out, ignore_index=True)


def to_latex(df: pd.DataFrame, path, caption: str, fmt: dict) -> None:
    """Booktabs LaTeX with per-column number formats; NaNs print as blanks."""
    # Display headers: raw column names contain underscores, which break LaTeX.
    names = {"ci_low": "CI low", "ci_high": "CI high", "gap_vs_benchmark": "Gap",
             "n_treated": "$N_T$", "n_control": "$N_C$", "ess_control": "ESS$_C$",
             "se": "SE", "estimate": "ATT", "control_raw": "Raw", "specification": "Sample def.",
             "control_entropy_balanced": "Ent. bal.", "control_trimmed": "Trimmed"}
    fmt = {names.get(k, k.capitalize()): v for k, v in fmt.items()}
    df = df.rename(columns=lambda c: names.get(c, c.capitalize()))
    df = df.replace(r"_", r"\\_", regex=True)  # escape underscores in cell text too
    body = df.style.hide(axis="index").format(fmt, na_rep="").to_latex(
        hrules=True, caption=caption, position="htbp", position_float="centering")
    path.write_text(body)


def fig_overlap() -> None:
    """Figure 1: propensity-score overlap on the log-odds scale.

    Log-odds, because on the probability scale nearly all PSID/CPS controls pile
    up at zero and the region that matters (where treated units live) is invisible.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, name in zip(axes, OBS_SAMPLES):
        ps = pd.read_csv(CLEAN / f"pscore_{name}.csv")
        ps["logit"] = np.log(ps.pscore / (1 - ps.pscore)).clip(-20, 6)
        bins = np.linspace(-20, 6, 53)
        for treat, color, label in [(0, ORANGE, "Controls"), (1, BLUE, "NSW treated")]:
            ax.hist(ps.loc[ps.treat == treat, "logit"], bins=bins, density=True, color=color,
                    alpha=0.55, label=label, edgecolor="white", linewidth=0.5)
        lo, hi = ps.loc[ps.treat == 1, "logit"].agg(["min", "max"])
        for x in (lo, hi):
            ax.axvline(x, color=INK, ls="--", lw=1)
        kept = int(((ps.treat == 0) & ps.keep).sum())
        ax.set_title(f"{LABELS[name]}: {kept:,} of {int((ps.treat == 0).sum()):,} controls "
                     f"inside treated support (dashed)", fontsize=10, color=INK)
        ax.set_xlabel("Estimated propensity score, log-odds (clipped at -20)")
        ax.set_ylabel("Density")
    axes[0].legend(frameon=False)
    _style(fig, axes)
    fig.savefig(FIGURES / "fig1_pscore_overlap.png", dpi=200)
    fig.savefig(FIGURES / "fig1_pscore_overlap.pdf")


def fig_coefplot(table: pd.DataFrame) -> None:
    """Figure 2: every estimate with its 95% CI against the experimental benchmark."""
    benchmark = table.loc[table.estimator == "Difference in means", "estimate"].item()
    rows = [("NSW experimental", e) for e in ESTIMATORS[:2]]
    rows += [(LABELS[s], e) for s in OBS_SAMPLES for e in ESTIMATORS[2:]]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    styles = {"Full": dict(color=BLUE, marker="o", mfc=BLUE, dy=-0.15),
              "Trimmed": dict(color=ORANGE, marker="s", mfc="white", dy=0.15)}
    for i, (sample, estimator) in enumerate(rows):
        for spec, st in styles.items():
            r = table[(table["sample"] == sample) & (table.estimator == estimator) &
                      (table.specification == spec)]
            if r.empty:
                continue
            color = MUTED if sample == "NSW experimental" else st["color"]
            y = i + (0 if sample == "NSW experimental" else st["dy"])
            ax.errorbar(r.estimate, y, xerr=1.96 * r.se, fmt=st["marker"], color=color,
                        mfc=MUTED if sample == "NSW experimental" else st["mfc"],
                        ms=7, lw=1.5, capsize=0,
                        label=spec if (i == 2) else None)
    ax.axvline(benchmark, color=INK, ls="--", lw=1)
    ax.text(benchmark, -0.9, f" Experimental ATT = ${benchmark:,.0f}", color=INK, fontsize=9)
    for y in (1.5, 4.5):
        ax.axhline(y, color="#d9d9d9", lw=0.8)
    ax.set_yticks(range(len(rows)), [f"{s}: {e}" for s, e in rows])
    ax.set_ylim(len(rows) - 0.5, -1.2)
    ax.set_xlabel("Estimated ATT on 1978 earnings (1982 US$), 95% CI")
    ax.legend(frameon=False, loc="upper left", title="Observational estimates")
    _style(fig, [ax])
    fig.savefig(FIGURES / "fig2_coefplot.png", dpi=200)
    fig.savefig(FIGURES / "fig2_coefplot.pdf")


def _style(fig, axes) -> None:
    """Recessive axes so the data carries the ink."""
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=9)
        ax.grid(axis="x", color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    table = main_table()
    table.to_csv(TABLES / "main_results.csv", index=False)
    money = "{:,.0f}"
    to_latex(table.drop(columns=["boot_failures"]), TABLES / "main_results.tex",
             "ATT of NSW training on 1978 earnings: experimental benchmark vs. "
             "non-experimental estimators",
             {c: money for c in ["estimate", "se", "ci_low", "ci_high", "gap_vs_benchmark"]}
             | {"ess_control": "{:,.1f}", "n_treated": "{:,}", "n_control": "{:,}"})
    bal = balance_table()
    bal.to_csv(TABLES / "balance.csv", index=False)
    to_latex(bal, TABLES / "balance.tex", "Covariate means: NSW treated vs. control groups",
             {c: "{:,.2f}" for c in bal.columns[2:]})
    fig_overlap()
    fig_coefplot(table)
    print(table[["sample", "estimator", "specification", "estimate", "se",
                 "gap_vs_benchmark"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
