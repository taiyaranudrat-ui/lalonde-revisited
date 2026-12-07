"""Shared paths, covariate definitions and helpers used by every pipeline step."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd

# Paths are anchored to the repository root, so the scripts work from any cwd.
ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
TABLES, FIGURES = ROOT / "output" / "tables", ROOT / "output" / "figures"

SEED = 1986  # one seed for every stochastic step (bootstrap, cross-fitting, forests)

# Dehejia & Wahba (1999) specification. The zero-earnings dummies matter because
# a large share of the treated were unemployed in 1974-75 (an "Ashenfelter dip").
BASE_COVS = ["age", "educ", "black", "hispanic", "married", "nodegree", "re74", "re75"]
COVS = BASE_COVS + ["u74", "u75", "age2", "educ2"]
OBS_SAMPLES = ["psid", "cps"]  # observational comparison groups (PSID-1, CPS-1)


def load_clean(name: str) -> pd.DataFrame:
    """Read a cleaned analysis sample written by 01_load_clean.py."""
    return pd.read_csv(CLEAN / f"{name}.csv")


def load_step(stem: str) -> ModuleType:
    """Import a numbered step (e.g. '03_entropy_balancing') so its functions can be reused.

    Module names cannot start with a digit, so a plain `import` does not work.
    """
    spec = importlib.util.spec_from_file_location(stem[3:], ROOT / "src" / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_estimates(rows: list[dict], name: str) -> None:
    """Write estimator results in long format; 06_tables_figures.py assembles them."""
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / f"est_{name}.csv", index=False)
