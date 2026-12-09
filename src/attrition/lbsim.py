"""Private-leaderboard simulation for final-pick selection (T028; reviews #8-5, #8-6).

    uv run python -m attrition.lbsim --runs B0003 B0004 B0005 B0006 --anchor B0003 --anchor-public 0.83888 \
        --lb <public leaderboard csv> [--draws 300] [--out artifacts/lbsim/<name>.json]

What is simulated (and what is assumed):
1. Our candidates: pseudo test sets are drawn from OUR OOF rows, split into public/private by `public_share`. Default
   `iid`: public and private rows are drawn WITH replacement (fresh-test sampling variance; T029 audit #1). `finite`: one
   without-replacement draw of n_test rows (understates fresh-test SD by √(1−n/N): 0.956 public / 0.811 private at 20/80)
   — kept as a sensitivity case. Every candidate is scored on the SAME rows, so paired dependence between candidates is kept. The OOF rows
   stand in for test rows (no train/test shift measured: adversarial AUC 0.501). Candidate differences relative to the anchor are
   additionally penalised by `opt_per_weight` × (fitted weights − anchor's), an UNCALIBRATED scenario for unequal stacking
   optimism (audit #4); `reversal_shift` reports the OOF→test shift that would reverse each comparison with the anchor.
2. Competitors: NOT identifiable (no access to their predictions). Each competitor k is modelled relative to the anchor's TRUE
   score: observed public gap d_k = score_k − anchor_public = Δ_k + e_k, e_k ~ N(0, σ_pub²) (paired public noise, scenario).
   Δ_k gets an empirical-Bayes normal prior fitted to the observed gaps (mean μ, variance τ² = max(var(d) − σ_pub², floor)),
   minus `lb_bias` for teams in the tied top cluster (public-LB-tuned files, scenario). Private score of k = anchor private +
   Δ_k + η_k, η_k = √ρ·c + √(1−ρ)·z_k with sd σ_priv = σ_pub·√(public_share/(1−public_share)) (shared component c: competitors
   built from the same public files are not independent).
3. Ranks: rank of candidate = 1 + #competitors whose private score beats it. Two final picks: the better (lower) rank counts —
   the Kaggle platform convention (rules text only says "up to two Final Submissions"); the single-pick case is reported too.
Outputs are scenario-conditional; they are not probabilities of the real outcome. A pair "wins" a scenario only if it beats
the runner-up by > 2 Monte Carlo SE on common draws; otherwise the scenario is reported as a tie (audit #6).
Known limitations (audit #2/#3, deferred to T033): EB prior fitted to a truncated, public-selected board; no joint
public/private competitor error model; no explicit LB-tuning (max-of-trials) model for competitors.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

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
    r = rankdata(s)  # midranks: ties count 0.5, as in sklearn
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def paired_draws(y: np.ndarray, P: np.ndarray, draws: int, public_share: float, seed: int = 0,
                 sampling: str = "iid") -> tuple[np.ndarray, np.ndarray]:
    """P: rows × candidates. Returns (public, private) AUC arrays of shape draws × candidates, scored on identical rows."""
    if draws < 1 or not 0 < public_share < 1 or sampling not in ("iid", "finite"):
        raise ValueError("bad draws/public_share/sampling")
    if len(y) != len(P) or not set(np.unique(y)) <= {0, 1} or not np.isfinite(P).all():
        raise ValueError("y must be binary and aligned with finite P")
    rng = np.random.default_rng(seed)
    n_pub = int(round(N_TEST * public_share))
    pub, prv = np.zeros((draws, P.shape[1])), np.zeros((draws, P.shape[1]))
    for b in range(draws):
        idx = rng.choice(len(y), N_TEST, replace=sampling == "iid")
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
    if not (0 <= sc.rho <= 1 and sc.sigma_pub > 0 and 0 < sc.public_share < 1):
        raise ValueError(f"bad scenario {sc}")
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
    """Per single/pair: p_top3, p_top10, median rank; plus the best pair, judged on common draws (paired MC SE)."""
    out = {"single": {}, "pairs": {}}
    hits = {}
    for j, n in enumerate(names):
        r = ranks[:, j]
        out["single"][n] = {"p_top3": float((r <= 3).mean()), "p_top10": float((r <= 10).mean()), "median_rank": float(np.median(r))}
    for i, j in itertools.combinations(range(len(names)), 2):
        r = np.minimum(ranks[:, i], ranks[:, j])
        hits[f"{names[i]}+{names[j]}"] = (r <= 3).astype(float)
        out["pairs"][f"{names[i]}+{names[j]}"] = {"p_top3": float((r <= 3).mean()), "p_top10": float((r <= 10).mean()),
                                                   "median_rank": float(np.median(r))}
    if hits:
        order = sorted(hits, key=lambda q: -hits[q].mean())
        best = order[0]
        p = hits[best].mean()
        out["best_pair"] = best
        out["best_pair_mc_se"] = float(np.sqrt(p * (1 - p) / len(ranks)))
        if len(order) > 1:
            d = hits[best] - hits[order[1]]
            se = d.std(ddof=1) / np.sqrt(len(d)) if d.std() > 0 else 0.0
            out["runner_up"], out["gap_to_runner_up"], out["gap_se"] = order[1], float(d.mean()), float(se)
            out["best_pair_clear"] = bool(d.mean() > 2 * se and d.mean() > 0)
        single = max(range(len(names)), key=lambda j: (ranks[:, j] <= 3).mean())
        u = hits[best] - (ranks[:, single] <= 3)
        out["uplift_over_best_single"] = float(u.mean())
        out["uplift_se"] = float(u.std(ddof=1) / np.sqrt(len(u))) if len(u) > 1 else 0.0
    return out


def competitors(lb_csv: str, anchor_public: float, window: float = 0.0006, cluster_tol: float = 2e-5,
                cluster_score: float | None = None, on_lb: bool = True):
    """Competitor public gaps vs our anchor. Drops ONE row at exactly our score (scores are exchangeable, so which team does
    not matter); refuses if none matches. The tied top cluster is the most frequent exact score at/above the anchor unless
    given explicitly."""
    s = pd.read_csv(lb_csv)["Score"].to_numpy(float)
    if not len(s) or not np.isfinite(s).all():
        raise ValueError("empty or non-finite leaderboard")
    keep = np.ones(len(s), bool)
    if on_lb:
        own = np.where(np.isclose(s, anchor_public, rtol=0, atol=5e-7))[0]
        if not len(own):
            raise ValueError(f"no leaderboard row at {anchor_public}; pass on_lb=False if our team is not listed")
        keep[own[0]] = False
    s = s[keep & (s >= anchor_public - window)]
    if cluster_score is None:
        top = pd.Series(s[s >= anchor_public])
        cluster_score = float(top.mode().iloc[0]) if len(top) else float(s.max())
    return s - anchor_public, (np.abs(s - cluster_score) <= cluster_tol).astype(float), float(cluster_score)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--anchor-public", type=float, required=True)
    ap.add_argument("--lb", required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--sampling", choices=("iid", "finite"), default="iid")
    ap.add_argument("--cluster-score", type=float, default=None)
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
    gaps, cluster, mode = competitors(a.lb, a.anchor_public, cluster_score=a.cluster_score)
    report = {"runs": a.runs, "lb_snapshot": a.lb.replace("\\", "/").rsplit("/", 1)[-1], "sampling": a.sampling,
              "draws": a.draws, "n_competitors": int(len(gaps)), "cluster_score": mode, "n_cluster": int(cluster.sum()),
              "scenarios": []}
    for share in (0.2, 0.3):
        pub, prv = paired_draws(y, P, a.draws, share, sampling=a.sampling)
        diff, dpub = prv - prv[:, [anchor]], pub - pub[:, [anchor]]
        report[f"share{share}"] = {
            "abs_sd": {"public": float(pub[:, anchor].std()), "private": float(prv[:, anchor].std())},
            "paired": {r: {"private_mean": float(diff[:, j].mean()), "private_sd": float(diff[:, j].std()),
                           "public_sd": float(dpub[:, j].std()), "p_beats_anchor": float((diff[:, j] > 0).mean()),
                           "reversal_shift": float(diff[:, j].mean())} for j, r in enumerate(a.runs)}}
        for sp, rho, bias, opt in itertools.product((0.00008, 0.00016, 0.0003), (0.0, 0.7), (0.0, 0.00008), (0.0, 5e-7)):
            sc = Scenario(sp, rho, bias, opt, share)
            res = summarize(simulate(prv, anchor, n_w, gaps, cluster, sc), a.runs)
            report["scenarios"].append({"scenario": asdict(sc), **res})
    if a.out:
        p = paths.ROOT / a.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=1), encoding="utf-8")
    rows = [{**s["scenario"], **{f"{k}_top3": v["p_top3"] for k, v in s["single"].items()},
             "best_pair": s["best_pair"] if s.get("best_pair_clear") else "tie",
             "best_pair_top3": s["pairs"][s["best_pair"]]["p_top3"], "mc_se": s["best_pair_mc_se"],
             "uplift": s["uplift_over_best_single"]} for s in report["scenarios"]]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
