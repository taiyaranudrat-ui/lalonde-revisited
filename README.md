# Revisiting LaLonde (1986): Can non-experimental methods recover an experimental benchmark?

## Question

LaLonde (1986) took the National Supported Work (NSW) job-training experiment,
replaced its randomised control group with survey respondents, and showed that the
econometric estimators of the time could not recover the experimental effect. This
project asks the same question with modern tools: on the Dehejia–Wahba (1999) NSW
subsample, do **entropy balancing** and **double/debiased machine learning**,
with and without **overlap trimming**, recover the experimental estimate of the
effect of training on 1978 earnings?

The estimand throughout is the **average treatment effect on the treated (ATT)**.
The experiment randomised among people who applied for the programme, so the
benchmark is the effect for people like the participants. The non-experimental
estimators are therefore all set up to target the ATT as well.

## Data

| Sample | Treated | Controls | Role |
|---|---|---|---|
| NSW experimental | 185 DW treated | 260 NSW randomised controls | Benchmark |
| PSID-1 | 185 DW treated | 2,490 PSID respondents | Observational |
| CPS-1 | 185 DW treated | 15,992 CPS respondents | Observational |

The raw files are Dehejia & Wahba's originals (`nsw_dw.dta`, `psid_controls.dta`,
`cps_controls.dta`). The canonical source is
<https://users.nber.org/~rdehejia/data/.nswdata2.html>.

The files are committed, unmodified, in `data/raw/`, so the pipeline runs offline.
If a file is missing, `src/01_load_clean.py` downloads it again from the Imbens & Xu
replication repository, pinned to commit
[`c179a80`](https://github.com/xuyiqing/lalonde/tree/c179a80e397178185983c272e1c1105d7ca53bf3/data/lalonde).
It then checks a SHA-256 checksum, so you get identical bytes either way.

Earnings are in 1982 US dollars.

**Covariates (DW specification):**
- Demographics: age, age², education, education², black, hispanic, married, no degree.
- Prior earnings: earnings in 1974 and 1975.
- Zero-earnings indicators: u74 and u75 equal 1 if earnings in that year were zero.

## How to run

Python 3.13. From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python run_all.py
```

```bash
python -m pytest tests
```

`run_all.py` runs the six steps in order and takes about 2–3 minutes on 4 cores.
Every output in `output/` is regenerated.

Each step also runs on its own, e.g. `python src/03_entropy_balancing.py`. A step
reads only the files written by the steps before it.

All randomness (bootstrap draws, DML cross-fitting folds, random forests) uses one
seed, set in `src/common.py`.

## Methods

| Step | Estimator | Notes |
|---|---|---|
| `02_benchmark_ols.py` | Difference in means; OLS with covariates (NSW) | Experimental benchmark; HC1 SEs |
| `02_benchmark_ols.py` | Naive OLS (PSID, CPS) | `re78` on treatment + DW covariates |
| `03_entropy_balancing.py` | Entropy balancing (Hainmueller 2012), **written from scratch** | Convex dual solved with Newton's method (`scipy`, trust region); 500 stratified bootstrap reps |
| `04_dml.py` | DML, `DoubleMLIRM(score="ATTE")` | Random-forest nuisance models, 5-fold cross-fitting |
| `05_trimming.py` | Propensity-score support trimming, then steps 2–4 re-run | Logit propensity score |

**Entropy balancing**
- **Balance targets.** The control weights match the treated means of every covariate exactly. Including age² and education² means second moments are matched for those two variables.
- **Diagnostic.** The effective sample size of the controls (Kish) is reported.
- **Bootstrap failures.** When a bootstrap resample's treated means fall outside the range the controls can be reweighted to reach, the dual has no solution. Those draws are counted and reported, not silently dropped.

**Trimming rule**
- **What is dropped.** Controls whose propensity score lies outside the range of the treated units' scores. Every treated unit is kept, so the estimand is still the ATT and $1,794 is still the right benchmark.
- **Why not Crump et al. (2009).** Their 0.1–0.9 rule would also drop treated units with high scores. The estimates would then be for a subpopulation, not the experimental ATT.

## Results

Full table: `output/tables/main_results.csv` (and `.tex`). Balance table:
`output/tables/balance.csv` (and `.tex`).

The benchmark is **$1,794** (SE 671). Gap = estimate − benchmark.

| Sample | Estimator | Full: ATT (SE) | Gap | Trimmed: ATT (SE) | Gap |
|---|---|---|---|---|---|
| NSW experimental | Difference in means | **1,794** (671) | — | | |
| NSW experimental | OLS + covariates | 1,586 (665) | −208 | | |
| PSID-1 | Naive OLS | 239 (851) | −1,556 | 716 (933) | −1,079 |
| PSID-1 | Entropy balancing | 2,267 (839) | +473 | 2,177 (861) | +382 |
| PSID-1 | DML (IRM, ATTE) | 1,799 (740) | +5 | 2,045 (779) | +251 |
| CPS-1 | Naive OLS | 1,184 (628) | −611 | 1,293 (633) | −502 |
| CPS-1 | Entropy balancing | 1,467 (799) | −328 | 1,461 (708) | −333 |
| CPS-1 | DML (IRM, ATTE) | 1,454 (743) | −341 | 1,545 (735) | −249 |

![Coefficient plot](output/figures/fig2_coefplot.png)

![Propensity-score overlap](output/figures/fig1_pscore_overlap.png)

### Summary of findings

1. **Naive OLS misses, worst on PSID.** Even with the full DW covariate set,
   OLS on PSID-1 recovers only $239 of the $1,794. PSID respondents are older,
   mostly married, mostly white, and earned around $19,000 in 1974–75. The treated
   earned around $2,000 (see the balance table). A linear model has to extrapolate
   across that gap.
2. **Methods that reweight towards the treated do much better.** Entropy
   balancing and DML land within about $500 of the benchmark on both samples.
   DML's $1,799 on PSID is essentially exact. That closeness is partly luck,
   though: every 95% CI is roughly ±$1,500 wide.
3. **Overlap is the real constraint.**
   - **Weights concentrated on a few controls.** On PSID, entropy balancing achieves
     exact balance, but the weighted controls are worth only about 23 equally
     weighted controls (ESS 22.5 out of 2,490).
   - **Some bootstrap resamples cannot be balanced.** 14 of 500 PSID resamples
     (29 of 500 after trimming) have treated means that no reweighting of the
     controls can reach.
   - **The PSID bootstrap SEs condition on feasibility.** They are computed from
     the successful draws only, and so are probably somewhat optimistic.
   - **CPS is easier.** Its larger pool of low-income controls gives an ESS of
     about 122, with no infeasible resamples.
4. **Trimming helps the weak estimator, not the strong ones.** Dropping controls
   outside the treated support (1,406 of the PSID controls and 11,534 of the CPS
   controls) moves naive OLS on PSID from $239 to $716. It barely changes entropy
   balancing or DML, which already gave those controls almost no weight. After
   trimming, the raw control means are still far from the treated means. Trimming
   removes controls with no comparable treated units, but it does not create
   balance.
5. **Caveat.** Getting close to the benchmark here does not show that
   unconfoundedness holds. Imbens & Xu (2024) show that modern estimators mainly
   agree *with each other* once overlap is handled. Whether they match the
   experiment depends on the sample, and placebo tests (e.g. using re75 as the
   outcome) cast doubt on the assumption. Those placebo tests are not run here, so
   treat this exercise as a check on the estimators, not on the identifying
   assumption.

## Repository layout

```
run_all.py                   one command reproduces everything
src/common.py                paths, covariate lists, seed, helpers
src/01_load_clean.py         verify/fetch raw data; build u74, u75, age², educ²
src/02_benchmark_ols.py      experimental benchmark; naive OLS
src/03_entropy_balancing.py  entropy balancing from scratch + bootstrap
src/04_dml.py                DoubleML IRM, ATTE score
src/05_trimming.py           propensity score, support trimming, re-estimation
src/06_tables_figures.py     main/balance tables (CSV, LaTeX), figures
tests/                       entropy-balancing unit tests (toy data)
data/raw/                    original Dehejia–Wahba files (untouched)
data/clean/                  derived analysis files (rebuilt, not committed)
output/tables/, output/figures/
```

## References

- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
- Crump, R. K., Hotz, V. J., Imbens, G. W., & Mitnik, O. A. (2009). Dealing with limited overlap in estimation of average treatment effects. *Biometrika*, 96(1), 187–199.
- Dehejia, R. H., & Wahba, S. (1999). Causal effects in nonexperimental studies: Reevaluating the evaluation of training programs. *Journal of the American Statistical Association*, 94(448), 1053–1062.
- Hainmueller, J. (2012). Entropy balancing for causal effects: A multivariate reweighting method to produce balanced samples in observational studies. *Political Analysis*, 20(1), 25–46.
- Imbens, G. W., & Xu, Y. (2024). LaLonde (1986) after nearly four decades: Lessons learned. arXiv:2406.00827.
- LaLonde, R. J. (1986). Evaluating the econometric evaluations of training programs with experimental data. *American Economic Review*, 76(4), 604–620.
- Bach, P., Chernozhukov, V., Kurz, M. S., & Spindler, M. (2022). DoubleML: An object-oriented implementation of double machine learning in Python. *Journal of Machine Learning Research*, 23(53), 1–6.
