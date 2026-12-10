from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

DEFAULT_B = 2000


@dataclass
class Estimate:
    estimate: float
    lo: float
    hi: float
    se: float
    n_clusters: int
    p_value: float | None = None
    boots: np.ndarray | None = field(default=None, repr=False)

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}est": self.estimate, f"{prefix}lo": self.lo, f"{prefix}hi": self.hi,
                f"{prefix}se": self.se, f"{prefix}n_clusters": self.n_clusters,
                f"{prefix}p": self.p_value if self.p_value is not None else np.nan}

    def interval(self, alpha: float) -> tuple[float, float]:
        if self.boots is None:
            raise ValueError("bootstrap replicates were not kept")
        lo, hi = np.quantile(self.boots, [alpha / 2, 1 - alpha / 2])
        return float(lo), float(hi)


def boot_p_value(boots: np.ndarray, null: float = 0.0) -> float:
    b = np.asarray(boots, dtype=float)
    B = len(b)
    lower = (1 + np.sum(b <= null)) / (B + 1)
    upper = (1 + np.sum(b >= null)) / (B + 1)
    return float(min(1.0, 2 * min(lower, upper)))


def tost_p_value(boots: np.ndarray, sesoi: float) -> float:
    b = np.asarray(boots, dtype=float)
    B = len(b)
    p_low = (1 + np.sum(b <= -sesoi)) / (B + 1)
    p_high = (1 + np.sum(b >= sesoi)) / (B + 1)
    return float(max(p_low, p_high))


def _strata_weights(strata: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    n = len(strata)
    W = np.zeros((B, n))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=B)
    return W


def cluster_mean(df: pd.DataFrame, value: str, cluster: str = "base_id", strata: str | None = "task",
                 B: int = DEFAULT_B, seed: int = 12345, alpha: float = 0.05, keep_boots: bool = False) -> Estimate:
    d = df[[cluster, value] + ([strata] if strata else [])].dropna(subset=[value])
    g = d.groupby(cluster)
    sums = g[value].sum().to_numpy(dtype=float)
    cnts = g[value].count().to_numpy(dtype=float)
    st = g[strata].first().to_numpy() if strata else np.zeros(len(sums))
    est = sums.sum() / cnts.sum()
    rng = np.random.default_rng(seed)
    W = _strata_weights(st, B, rng)
    boots = (W @ sums) / (W @ cnts)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    se = float(np.std(boots, ddof=1))
    p = boot_p_value(boots) if np.any(boots != 0) else 1.0
    return Estimate(float(est), float(lo), float(hi), se, int(len(sums)), p, boots if keep_boots else None)


def cluster_group_difference(df: pd.DataFrame, value: str, group_col: str, group_a, group_b,
                             cluster: str = "base_id", strata: str | None = "task", B: int = DEFAULT_B,
                             seed: int = 12345, alpha: float = 0.05, keep_boots: bool = False) -> Estimate:
    d = df[[cluster, value, group_col] + ([strata] if strata else [])].dropna(subset=[value])
    d = d[d[group_col].isin([group_a, group_b])]
    d = d.assign(_a=(d[group_col] == group_a).astype(float), _b=(d[group_col] == group_b).astype(float))
    d["_va"] = d[value].astype(float) * d["_a"]
    d["_vb"] = d[value].astype(float) * d["_b"]
    g = d.groupby(cluster)
    sa, ca = g["_va"].sum().to_numpy(), g["_a"].sum().to_numpy()
    sb, cb = g["_vb"].sum().to_numpy(), g["_b"].sum().to_numpy()
    st = g[strata].first().to_numpy() if strata else np.zeros(len(sa))
    est = sa.sum() / ca.sum() - sb.sum() / cb.sum()
    W = _strata_weights(st, B, np.random.default_rng(seed))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = (W @ sa) / (W @ ca) - (W @ sb) / (W @ cb)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(est), float(lo), float(hi), float(np.std(boots, ddof=1)), int(len(sa)),
                    boot_p_value(boots), boots if keep_boots else None)


def paired_difference(df: pd.DataFrame, value: str, arm_col: str, arm_a, arm_b, cluster: str = "base_id",
                      pair_on: tuple[str, ...] = ("base_id",), strata: str | None = "task", B: int = DEFAULT_B,
                      seed: int = 12345, alpha: float = 0.05, keep_boots: bool = False) -> Estimate:
    cols = list(dict.fromkeys(list(pair_on) + [cluster] + ([strata] if strata else [])))
    a = df[df[arm_col] == arm_a][cols + [value]].rename(columns={value: "_a"})
    b = df[df[arm_col] == arm_b][list(pair_on) + [value]].rename(columns={value: "_b"})
    m = a.merge(b, on=list(pair_on), how="inner").dropna(subset=["_a", "_b"])
    m["_d"] = m["_a"].astype(float) - m["_b"].astype(float)
    if m.empty:
        return Estimate(np.nan, np.nan, np.nan, np.nan, 0, None)
    return cluster_mean(m, "_d", cluster=cluster, strata=strata, B=B, seed=seed, alpha=alpha, keep_boots=keep_boots)


def equivalence(est: Estimate, sesoi: float, df_boot_ci90: tuple[float, float] | None = None) -> bool:
    lo, hi = df_boot_ci90 if df_boot_ci90 is not None else (est.lo, est.hi)
    return bool(lo > -sesoi and hi < sesoi)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()


def bh(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * m / (rank + 1))
        adj[i] = prev
    return adj.tolist()


def fe_ols(df: pd.DataFrame, y: str, x: list[str], fe: str, cluster: str = "base_id") -> pd.DataFrame:
    cols = list(dict.fromkeys([y, fe, cluster] + x))
    d = df[cols].dropna().copy()
    grp = d[fe].copy()
    for c in [y] + x:
        d[c] = d[c].astype(float) - d.groupby(grp)[c].transform("mean")
    X = d[x].to_numpy()
    model = sm.OLS(d[y].to_numpy(), X)
    n_fe = df[fe].nunique()
    res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]})
    out = pd.DataFrame({"term": x, "coef": res.params, "se": res.bse, "p": res.pvalues})
    out["lo"] = out["coef"] - 1.959964 * out["se"]
    out["hi"] = out["coef"] + 1.959964 * out["se"]
    out["n_obs"] = len(d)
    out["n_fe"] = n_fe
    out["n_clusters"] = d[cluster].nunique()
    return out.reset_index(drop=True)


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(x * w) / np.sum(w))
