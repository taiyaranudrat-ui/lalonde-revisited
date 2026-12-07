"""Step 3: entropy balancing (Hainmueller 2012), implemented from scratch."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import CLEAN, COVS, OBS_SAMPLES, SEED, load_clean, save_estimates

N_BOOT = 500


def entropy_balance(X_c: np.ndarray, target: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    r"""Control weights whose weighted moments match `target` exactly, with minimal entropy loss.

    Primal problem, with base weights q_j = 1/n_c and balance functions c(x_j)
    (the columns of `X_c`; squares of age and educ give second moments):

        min_w  \sum_j w_j \log(w_j / q_j)
        s.t.   \sum_j w_j c(x_j) = \bar c_T,   \sum_j w_j = 1,   w_j > 0.

    The first-order conditions give w_j(\lambda) \propto q_j \exp(\lambda' (c_j - \bar c_T)),
    and substituting back yields an unconstrained, convex dual in R^K:

        \lambda^* = \arg\min_\lambda  \log \sum_j q_j \exp(\lambda' (c_j - \bar c_T)).

    Its gradient, \sum_j w_j(\lambda)(c_j - \bar c_T), is exactly the imbalance, so
    the optimum balances perfectly; the Hessian is the w-weighted covariance of c
    (PSD), so Newton-type methods converge fast. A solution exists only if
    \bar c_T lies inside the convex hull of the control moments, which is itself
    an overlap diagnostic.

    Returns weights that sum to one. Raises RuntimeError if balance is not reached.
    """
    # Standardise so that dollar-scale earnings and 0/1 dummies get comparable
    # step sizes; balance in standardised units is equivalent to balance in levels.
    scale = X_c.std(axis=0)
    scale[scale == 0] = 1.0
    Z = (X_c - target) / scale

    def weights(lam: np.ndarray) -> np.ndarray:
        a = Z @ lam
        w = np.exp(a - a.max())  # shift for numerical stability; cancels on normalising
        return w / w.sum()

    def dual(lam: np.ndarray) -> tuple[float, np.ndarray]:
        a = Z @ lam
        m = a.max()
        w = np.exp(a - m)
        return m + np.log(w.mean()), (w / w.sum()) @ Z

    def hessian(lam: np.ndarray) -> np.ndarray:
        w = weights(lam)
        g = w @ Z
        return (Z * w[:, None]).T @ Z - np.outer(g, g)

    res = minimize(dual, np.zeros(Z.shape[1]), jac=True, hess=hessian, method="trust-exact",
                   options={"gtol": tol * 1e-2, "maxiter": 1000})
    w = weights(res.x)
    if np.abs(w @ Z).max() > tol:
        raise RuntimeError("Entropy balancing did not converge: target outside the control hull?")
    return w


def effective_sample_size(w: np.ndarray) -> float:
    """Kish ESS: how many equally weighted controls the reweighted sample is 'worth'."""
    return 1.0 / np.sum((w / w.sum()) ** 2)


def eb_att(df: pd.DataFrame, covs: list[str], n_boot: int = N_BOOT, seed: int = SEED,
           outcome: str = "re78") -> dict:
    """ATT = treated mean of `outcome` minus EB-weighted control mean, with bootstrap SE.

    Only controls are reweighted, towards the treated means, which is exactly what
    the ATT needs; the treated sample stays as it is. The bootstrap resamples treated
    and controls separately (mirroring the two-sample design) and re-solves the
    weights each time, so the SE reflects estimation of the weights.
    """
    t, c = df[df.treat == 1], df[df.treat == 0]
    Xt, Xc = t[covs].to_numpy(float), c[covs].to_numpy(float)
    yt, yc = t[outcome].to_numpy(), c[outcome].to_numpy()

    w = entropy_balance(Xc, Xt.mean(axis=0))
    estimate = yt.mean() - w @ yc

    rng = np.random.default_rng(seed)
    draws, failures = [], 0
    for _ in range(n_boot):
        it, ic = rng.integers(0, len(yt), len(yt)), rng.integers(0, len(yc), len(yc))
        try:
            wb = entropy_balance(Xc[ic], Xt[it].mean(axis=0))
        except RuntimeError:
            failures += 1  # infeasible resample; reported rather than silently dropped
            continue
        draws.append(yt[it].mean() - wb @ yc[ic])
    return {"estimate": estimate, "se": np.std(draws, ddof=1), "n_treated": len(yt),
            "n_control": len(yc), "ess_control": effective_sample_size(w),
            "boot_failures": failures, "weights": pd.Series(w, index=c.index)}


def main() -> None:
    rows = []
    for name in OBS_SAMPLES:
        df = load_clean(name)
        res = eb_att(df, COVS)
        # Saved for the balance table in step 6.
        res.pop("weights").rename("eb_weight").to_csv(CLEAN / f"eb_weights_{name}.csv")
        rows.append({"sample": name, "trimmed": False, "estimator": "Entropy balancing", **res})
        print(f"{name}: ATT={res['estimate']:,.0f} (SE {res['se']:,.0f}), "
              f"ESS={res['ess_control']:,.1f} of {res['n_control']} controls, "
              f"bootstrap failures={res['boot_failures']}")
    save_estimates(rows, "entropy_balancing")


if __name__ == "__main__":
    main()
