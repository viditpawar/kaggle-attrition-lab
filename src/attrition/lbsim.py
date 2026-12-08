"""Private-leaderboard simulation for final-pick selection (T028; reviews #8-5, #8-6).

    uv run python -m attrition.lbsim --runs B0003 B0004 B0005 B0006 --anchor B0003 --anchor-public 0.83888 \
        --lb <public leaderboard csv> [--draws 300] [--out artifacts/lbsim/<name>.json]

What is simulated (and what is assumed):
1. Our candidates: pseudo test sets are drawn from OUR OOF rows (n_test rows without replacement), split into public/private
   by `public_share`. Every candidate is scored on the SAME rows, so paired dependence between candidates is kept. The OOF rows
   stand in for test rows (no train/test shift measured: adversarial AUC 0.501). Candidate differences relative to the anchor are
   additionally penalised by `opt_per_weight` × (fitted weights − anchor's), a scenario for unequal stacking optimism.
2. Competitors: NOT identifiable (no access to their predictions). Each competitor k is modelled relative to the anchor's TRUE
   score: observed public gap d_k = score_k − anchor_public = Δ_k + e_k, e_k ~ N(0, σ_pub²) (paired public noise, scenario).
   Δ_k gets an empirical-Bayes normal prior fitted to the observed gaps (mean μ, variance τ² = max(var(d) − σ_pub², floor)),
   minus `lb_bias` for teams in the tied top cluster (public-LB-tuned files, scenario). Private score of k = anchor private +
   Δ_k + η_k, η_k = √ρ·c + √(1−ρ)·z_k with sd σ_priv = σ_pub·√(public_share/(1−public_share)) (shared component c: competitors
   built from the same public files are not independent).
3. Ranks: rank of candidate = 1 + #competitors whose private score beats it. Two final picks: the better (lower) rank counts —
   the Kaggle platform convention (rules text only says "up to two Final Submissions"); the single-pick case is reported too.
Outputs are scenario-conditional; they are not probabilities of the real outcome.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from attrition import TARGET, ensemble, paths

N_TEST = 299_867


@dataclass(frozen=True)
class Scenario:
    sigma_pub: float  # sd of paired public-score difference competitor vs anchor
    rho: float  # shared fraction of competitors' private noise
    lb_bias: float  # true-score penalty for teams in the tied top public cluster
    opt_per_weight: float  # stacking optimism per fitted weight (relative to anchor)
    public_share: float = 0.2


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def paired_draws(y: np.ndarray, P: np.ndarray, draws: int, public_share: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """P: rows × candidates. Returns (public, private) AUC arrays of shape draws × candidates, scored on identical rows."""
    rng = np.random.default_rng(seed)
    n_pub = int(round(N_TEST * public_share))
    pub, prv = np.zeros((draws, P.shape[1])), np.zeros((draws, P.shape[1]))
    for b in range(draws):
        idx = rng.choice(len(y), N_TEST, replace=False)
        a, c = idx[:n_pub], idx[n_pub:]
        for j in range(P.shape[1]):
            pub[b, j], prv[b, j] = fast_auc(y[a], P[a, j]), fast_auc(y[c], P[c, j])
    return pub, prv


def eb_posterior(d: np.ndarray, sigma: float, tau_floor: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Normal-normal empirical Bayes: d_k = Δ_k + e_k. Returns posterior mean and sd of Δ_k."""
    mu = d.mean()
    tau2 = max(d.var() - sigma**2, tau_floor**2)
    w = tau2 / (tau2 + sigma**2)
    return mu + w * (d - mu), np.full(len(d), np.sqrt(w * sigma**2))


def simulate(prv: np.ndarray, anchor: int, n_weights: np.ndarray, gaps: np.ndarray, top_cluster: np.ndarray,
             sc: Scenario, seed: int = 0) -> np.ndarray:
    """Ranks (draws × candidates) of each candidate among competitors under a scenario."""
    rng = np.random.default_rng(seed)
    draws, k = prv.shape
    m, s = eb_posterior(gaps, sc.sigma_pub)
    m = m - sc.lb_bias * top_cluster
    sigma_priv = sc.sigma_pub * np.sqrt(sc.public_share / (1 - sc.public_share))
    ranks = np.zeros((draws, k), dtype=int)
    for b in range(draws):
        delta = rng.normal(m, s)
        eta = sigma_priv * (np.sqrt(sc.rho) * rng.normal() + np.sqrt(1 - sc.rho) * rng.normal(size=len(gaps)))
        comp = prv[b, anchor] + delta + eta
        ours = prv[b] - sc.opt_per_weight * (n_weights - n_weights[anchor])
        ranks[b] = 1 + (comp[None, :] > ours[:, None]).sum(axis=1)
    return ranks


def summarize(ranks: np.ndarray, names: list[str]) -> dict:
    out = {"single": {}, "pairs": {}}
    for j, n in enumerate(names):
        r = ranks[:, j]
        out["single"][n] = {"p_top3": float((r <= 3).mean()), "p_top10": float((r <= 10).mean()), "median_rank": float(np.median(r))}
    for i, j in itertools.combinations(range(len(names)), 2):
        r = np.minimum(ranks[:, i], ranks[:, j])
        out["pairs"][f"{names[i]}+{names[j]}"] = {"p_top3": float((r <= 3).mean()), "p_top10": float((r <= 10).mean()),
                                                   "median_rank": float(np.median(r))}
    return out


def competitors(lb_csv: str, anchor_public: float, window: float = 0.0006, cluster_tol: float = 2e-5):
    lb = pd.read_csv(lb_csv)
    s = lb["Score"].to_numpy(float)
    own = np.where(np.isclose(s, anchor_public, atol=5e-7))[0]
    keep = np.ones(len(s), bool)
    if len(own):
        keep[own[0]] = False  # drop one row at our score (our own team)
    s = s[keep & (s >= anchor_public - window)]
    mode = pd.Series(np.round(s, 5)).mode().iloc[0]
    return s - anchor_public, (np.abs(s - mode) <= cluster_tol).astype(float), float(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--anchor-public", type=float, required=True)
    ap.add_argument("--lb", required=True)
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    oof, _ = ensemble.load(a.runs)
    y, P = oof[TARGET].to_numpy(), oof[a.runs].to_numpy()
    reg = {}
    for line in paths.registry_jsonl().read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        reg[r["run_id"]] = r
    n_w = np.array([len(reg.get(r, {}).get("runs", [])) for r in a.runs], float)  # fitted stack weights (0 = single)
    anchor = a.runs.index(a.anchor)
    gaps, cluster, mode = competitors(a.lb, a.anchor_public)
    report = {"runs": a.runs, "n_competitors": int(len(gaps)), "cluster_score": mode, "n_cluster": int(cluster.sum()),
              "scenarios": []}
    for share in (0.2, 0.3):
        pub, prv = paired_draws(y, P, a.draws, share)
        diff = prv - prv[:, [anchor]]
        report[f"paired_private_diff_share{share}"] = {r: {"mean": float(diff[:, j].mean()), "sd": float(diff[:, j].std()),
                                                         "p_beats_anchor": float((diff[:, j] > 0).mean())}
                                                     for j, r in enumerate(a.runs)}
        report[f"abs_private_sd_share{share}"] = float(prv[:, anchor].std())
        report[f"paired_public_sd_share{share}"] = {r: float((pub[:, j] - pub[:, anchor]).std()) for j, r in enumerate(a.runs)}
        for sp, rho, bias, opt in itertools.product((0.00008, 0.00016, 0.0003), (0.0, 0.7), (0.0, 0.00008), (0.0, 5e-7)):
            sc = Scenario(sp, rho, bias, opt, share)
            res = summarize(simulate(prv, anchor, n_w, gaps, cluster, sc), a.runs)
            report["scenarios"].append({"scenario": asdict(sc), **res})
    if a.out:
        p = paths.ROOT / a.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=1), encoding="utf-8")
    rows = [{**s["scenario"], **{f"{k}_top3": v["p_top3"] for k, v in s["single"].items()},
             "best_pair": max(s["pairs"], key=lambda q: s["pairs"][q]["p_top3"]),
             "best_pair_top3": max(v["p_top3"] for v in s["pairs"].values())} for s in report["scenarios"]]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
