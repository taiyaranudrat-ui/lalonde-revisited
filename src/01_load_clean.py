"""Step 1: fetch (if missing), verify and clean the NSW, PSID-1 and CPS-1 files.

The raw files are Dehejia & Wahba's originals (canonical source:
https://users.nber.org/~rdehejia/data/.nswdata2.html). They are committed in data/raw/
so the pipeline runs offline; if one is missing it is re-downloaded from a mirror
pinned to a fixed commit, and the checksum guarantees identical bytes either way.
"""
from __future__ import annotations

import hashlib
import urllib.request

import pandas as pd

from common import CLEAN, RAW

MIRROR = ("https://raw.githubusercontent.com/xuyiqing/lalonde/"
          "c179a80e397178185983c272e1c1105d7ca53bf3/data/lalonde/")
SHA256 = {
    "nsw_dw.dta": "d1bd2680a1c6f799f1c6d2455bf29633fdf19be01cb19490621c20a560b4e072",
    "psid_controls.dta": "7beebae8928035d6abf662b994ce77a4fbea7ae6575037ff94e92fe099b43e14",
    "cps_controls.dta": "80f0123eaf723870bd060ba9f8569617a7cb519a462dc20badbfb3443cd8374b",
}


def fetch(fname: str) -> pd.DataFrame:
    """Return a raw file as a DataFrame, downloading it first if absent; fail on checksum mismatch."""
    path = RAW / fname
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIRROR + fname, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[fname]:
        raise ValueError(f"{fname}: checksum mismatch; the raw data is not the published file")
    return pd.read_stata(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonise names and types and add the derived DW covariates."""
    out = df.drop(columns="data_id").rename(columns={"education": "educ"})
    out = out.astype({c: int for c in ["treat", "age", "educ", "black", "hispanic",
                                       "married", "nodegree"]})
    # Zero-earnings indicators separate "unemployed" from "low earner", which a
    # linear earnings term cannot do.
    out["u74"] = (out["re74"] == 0).astype(int)
    out["u75"] = (out["re75"] == 0).astype(int)
    out["age2"], out["educ2"] = out["age"] ** 2, out["educ"] ** 2
    return out


def main() -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    nsw = clean(fetch("nsw_dw.dta"))
    assert (nsw.treat == 1).sum() == 185 and (nsw.treat == 0).sum() == 260
    nsw.to_csv(CLEAN / "nsw.csv", index=False)

    # Observational samples: the same 185 treated units, with the randomised
    # controls swapped for survey respondents. This is LaLonde's design.
    treated = nsw[nsw.treat == 1]
    for name, fname, n_ctrl in [("psid", "psid_controls.dta", 2490),
                                ("cps", "cps_controls.dta", 15992)]:
        controls = clean(fetch(fname))
        assert len(controls) == n_ctrl and (controls.treat == 0).all()
        pd.concat([treated, controls], ignore_index=True).to_csv(CLEAN / f"{name}.csv", index=False)
    print("Clean samples written: nsw (185/260), psid (185/2490), cps (185/15992)")


if __name__ == "__main__":
    main()
