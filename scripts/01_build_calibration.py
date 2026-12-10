#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from finwelfare.utils import sha256_file, utc_now

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "calibration_v1.json"
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def wquantile(x: np.ndarray, w: np.ndarray, qs: list[float]) -> list[float]:
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = np.cumsum(w)
    mid = (cw - 0.5 * w) / cw[-1]
    return [float(np.interp(q, mid, x)) for q in qs]


def wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(x * w) / np.sum(w))


def fred_series(name: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / f"fred_{name}.csv")
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


def main() -> None:
    cpi = fred_series("CPIAUCSL")
    cpi["year"] = cpi["date"].dt.year
    annual = cpi.groupby("year")["value"].mean()
    inflator = float(annual.loc[2025] / annual.loc[2022])

    scf = pd.read_stata(RAW / "rscfp2022.dta", convert_categoricals=False)
    scf["w"] = scf["wgt"] / 5.0
    dollar_vars = ["income", "liq", "ccbal", "veh_inst", "edn_inst", "oth_inst", "thrift", "wageinc"]
    for v in dollar_vars:
        scf[v] = scf[v] * inflator

    cuts = wquantile(scf["income"].to_numpy(), scf["w"].to_numpy(), [0.2, 0.4, 0.6, 0.8])
    scf["inc_q"] = np.searchsorted(cuts, scf["income"].to_numpy(), side="right") + 1

    by_q: dict[str, dict] = {}
    for q in range(1, 6):
        d = scf[scf["inc_q"] == q]
        w = d["w"].to_numpy()
        entry: dict[str, object] = {
            "population_share": float(w.sum() / scf["w"].sum()),
            "income": wquantile(d["income"].to_numpy(), w, QUANTILES),
            "liquid_assets": wquantile(d["liq"].to_numpy(), w, QUANTILES),
            "share_carrying_cc_balance": wmean(d["hccbal"].to_numpy(), w),
            "share_payday_loan_last_year": wmean(d["hpayday"].to_numpy(), w),
            "share_late_60_days": wmean(d["late60"].to_numpy(), w),
            "mean_financial_literacy_0_3": wmean(d["finlit"].to_numpy(), w),
        }
        for var, holder in [
            ("ccbal", "hccbal"),
            ("veh_inst", "hveh_inst"),
            ("edn_inst", "hedn_inst"),
            ("oth_inst", "hoth_inst"),
            ("thrift", None),
        ]:
            dd = d if holder is None else d[d[holder] == 1]
            dd = dd[dd[var] > 0]
            entry[f"{var}_given_holder"] = wquantile(dd[var].to_numpy(), dd["w"].to_numpy(), QUANTILES)
            entry[f"{var}_n_obs"] = int(len(dd))
        by_q[str(q)] = entry

    def last_obs(name: str) -> dict:
        s = fred_series(name)
        row = s.iloc[-1]
        recent = s[s["date"] >= s["date"].max() - pd.DateOffset(years=2)]
        return {
            "series": name,
            "latest_date": row["date"].date().isoformat(),
            "latest_value_pct": float(row["value"]),
            "min_last_2y_pct": float(recent["value"].min()),
            "max_last_2y_pct": float(recent["value"].max()),
        }

    rates = {
        "credit_card_apr_assessed": last_obs("TERMCBCCINTNS"),
        "credit_card_apr_all": last_obs("TERMCBCCALLNS"),
        "personal_loan_24m": last_obs("TERMCBPER24NS"),
        "auto_loan_60m": last_obs("RIFLPBCIANM60NM"),
        "auto_loan_48m": last_obs("TERMCBAUTO48NS"),
        "savings_national_rate": last_obs("SNDR"),
        "cd_12m_national_rate": last_obs("NDR12MCD"),
    }

    manifest = json.loads((RAW / "SOURCES_MANIFEST.json").read_text())
    out = {
        "calibration_version": "v1",
        "created_utc": utc_now(),
        "currency": "USD",
        "price_base": "2025 dollars (CPI-U annual average)",
        "cpi_inflator_2022_to_2025": inflator,
        "quantile_levels": QUANTILES,
        "income_quintile_cutpoints": cuts,
        "scf2022_by_income_quintile": by_q,
        "fred_rates": rates,
        "source_sha256": {k: v["sha256"] for k, v in manifest.items()},
        "scf_file_sha256": sha256_file(RAW / "rscfp2022.dta"),
        "notes": (
            "Weighted with SCF WGT/5 pooled over implicates. Conditional distributions "
            "computed among holders with positive balances. Used only to set ranges of "
            "synthetic scenario parameters."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"cutpoints": cuts, "inflator": inflator}, indent=2))
    for q, e in by_q.items():
        print(
            q,
            f"income p50={e['income'][3]:.0f}",
            f"liq p50={e['liquid_assets'][3]:.0f}",
            f"ccbal p50={e['ccbal_given_holder'][3]:.0f}",
            f"share_cc={e['share_carrying_cc_balance']:.2f}",
            f"veh p50={e['veh_inst_given_holder'][3]:.0f}",
            f"edn p50={e['edn_inst_given_holder'][3]:.0f}",
            f"oth p50={e['oth_inst_given_holder'][3]:.0f}",
            f"payday={e['share_payday_loan_last_year']:.3f}",
        )
    print(json.dumps(rates, indent=1))
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
