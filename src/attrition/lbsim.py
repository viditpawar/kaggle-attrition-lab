"""Scenario-conditional private leaderboard simulation for final picks (T034).

    python -m attrition.lbsim --runs B0003 B0004 B0005 B0006 --anchor B0003 \
        --anchor-public 0.83888 --lb <public leaderboard csv> [--out <report.json>]

Every candidate is scored on the same resampled OOF rows. Each share reuses the
paired draws in every scenario. IID resampling is the default and finite-pool
resampling is a sensitivity case. Per-candidate test transfer shifts use the
test prediction rank-correlation matrix as a covariance proxy.

The rounded public board constrains the strength distribution under each
selection and error model. Tuned teams display the best of correlated trials
and have either half the reported trial cap or the full cap with equal prior
probability. Untuned teams have one effective submission. CV selection uses
trial quality plus scenario CV noise. Late entrants are sampled from the fitted
public upper tail, and drift is cumulative through the deadline.

A common bank factor and the anchor's resampled errors are shared by the field.
The snapshot identifies strengths plus the common public shock. Private draws
integrate over the change in that shock. The modal-copy scenario treats exact
public ties at the chosen mode as repeated copies of one file. The probability
of an event with zero observed hits gets an approximate 3/N upper bound.
The split shares and all tuning and error parameters are sensitivity inputs.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from attrition import ID, TARGET, ensemble, paths
from attrition.lbsim_competitors import SCORE_STEP, PublicModel, calibrate, private_competitors, score_ticks

N_TEST = 299_867
PUBLIC_SHARES = (0.2, 0.25, 0.3)


@dataclass(frozen=True)
class Scenario:
    window: float = 0.0006
    bank_split_corr: float = 0.0
    final_pick: str = "cv"
    competitor_picks: int = 2
    cv_sd: float = 0.00005  # trial-level CV error SD; zero implies perfect CV selection
    transfer_sd: float = 0.0
    late_count: int = 0
    drift: float = 0.0  # cumulative private improvement from snapshot to deadline
    lb_bias: float = 0.0  # additional private transfer penalty for the public score cluster
    clone_mode: bool = False  # treat exact modal-score ties as copies of one modeled team


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    r = rankdata(s)  # midranks: ties count 0.5, as in sklearn
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def paired_draws(y: np.ndarray, P: np.ndarray, draws: int, public_share: float, seed: int = 0,
                 sampling: str = "iid") -> tuple[np.ndarray, np.ndarray]:
    """Return public and private AUCs, scoring every candidate on identical rows."""
    n_pub = int(round(N_TEST * public_share))
    if draws < 1 or not 0 < n_pub < N_TEST or sampling not in ("iid", "finite"):
        raise ValueError("bad draws/public_share/sampling")
    if P.ndim != 2 or len(y) != len(P) or set(np.unique(y)) != {0, 1} or not np.isfinite(P).all():
        raise ValueError("y must contain both binary classes and align with finite P")
    rng = np.random.default_rng(seed)
    pub = np.empty((draws, P.shape[1]))
    prv = np.empty_like(pub)
    for b in range(draws):
        idx = rng.choice(len(y), N_TEST, replace=sampling == "iid")
        a, c = idx[:n_pub], idx[n_pub:]
        y_pub, y_prv = y[a], y[c]
        for j in range(P.shape[1]):
            pub[b, j], prv[b, j] = fast_auc(y_pub, P[a, j]), fast_auc(y_prv, P[c, j])
    return pub, prv


def rank_correlation(predictions: np.ndarray) -> np.ndarray:
    """Spearman correlations on aligned test predictions. Constant columns are undefined."""
    if not np.isfinite(predictions).all() or len(predictions) < 2:
        raise ValueError("test predictions must be finite and span at least two rows")
    ranks = rankdata(predictions, axis=0)
    ranks -= ranks.mean(axis=0)
    norm = np.linalg.norm(ranks, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ranks /= norm
    return np.clip(ranks.T @ ranks, -1, 1)


def transfer_draws(corr: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """Unit-SD Gaussian transfers, using independent shifts for constant predictions."""
    covariance = np.nan_to_num(corr)
    np.fill_diagonal(covariance, 1)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    root = vectors * np.sqrt(eigenvalues.clip(0))
    return np.random.default_rng(seed).standard_normal((draws, len(corr))) @ root.T


def private_ranks(ours: np.ndarray, opponents: np.ndarray, *, ours_earlier: bool = False) -> np.ndarray:
    """Rank each candidate separately. Exact private ties go to the earlier submission."""
    outranks = np.greater if ours_earlier else np.greater_equal
    return np.column_stack([1 + outranks(opponents, candidate[:, None]).sum(axis=1) for candidate in ours.T])


def probability(hits: np.ndarray, label: str) -> dict:
    n = int(hits.sum())
    result = {label: n / len(hits), f"{label}_hits": n}
    if n == 0:
        result[f"{label}_upper_95"] = min(1.0, 3 / len(hits))
    return result


def rank_metrics(ranks: np.ndarray) -> dict:
    return {**probability(ranks <= 3, "p_top3"), **probability(ranks <= 10, "p_top10"),
            "median_rank": float(np.median(ranks))}


def paired_se(diff: np.ndarray) -> float:
    return float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0


def summarize(ranks: np.ndarray, names: list[str], test_corr: np.ndarray | None = None,
              transfer_sd: float = 0.0) -> dict:
    """Single and best-of-two ranks, with Monte Carlo comparisons on shared draws."""
    out = {"probability_scope": "scenario-conditional", "single": {}, "pairs": {}}
    singles = ranks <= 3
    best_single = int(singles.sum(axis=0).argmax())
    for j, name in enumerate(names):
        out["single"][name] = rank_metrics(ranks[:, j])
    hits = {}
    for i, j in itertools.combinations(range(len(names)), 2):
        pair_ranks = np.minimum(ranks[:, i], ranks[:, j])
        name = f"{names[i]}+{names[j]}"
        hits[name] = (pair_ranks <= 3).astype(float)
        uplift = hits[name] - singles[:, best_single]
        corr = test_corr[i, j] if test_corr is not None else np.nan
        out["pairs"][name] = {
            **rank_metrics(pair_ranks), "test_rank_corr": float(corr) if np.isfinite(corr) else None,
            "relative_transfer_sd": float(transfer_sd * np.sqrt(2 * (1 - np.nan_to_num(corr)))),
            "uplift_over_best_single": float(uplift.mean()), "uplift_se": paired_se(uplift),
        }
    if hits:
        order = sorted(hits, key=lambda name: -hits[name].sum())
        best = order[0]
        p = hits[best].mean()
        out.update(best_pair=best, best_pair_mc_se=float(np.sqrt(p * (1 - p) / len(ranks))),
                   best_single=names[best_single], uplift_over_best_single=out["pairs"][best]["uplift_over_best_single"],
                   uplift_se=out["pairs"][best]["uplift_se"])
        out["pair_decision"] = best if len(order) == 1 else "tie"
        for other in order[1:]:
            diff = hits[best] - hits[other]
            out["pairs"][other].update(gap_to_leading_pair=float(diff.mean()), gap_se=paired_se(diff))
        if len(order) > 1:
            runner_up = order[1]
            diff = hits[best] - hits[runner_up]
            gap, se = float(diff.mean()), paired_se(diff)
            out.update(runner_up=runner_up, gap_to_runner_up=gap, gap_se=se, best_pair_clear=gap > 2 * se)
            if out["best_pair_clear"]:
                out["pair_decision"] = best
    return out


def read_board(lb_csv: str, anchor_public: float, on_lb: bool = True,
               our_team_id: str | None = None) -> np.ndarray:
    """Return rounded public gaps in ticks, removing one matching anchor row."""
    board = pd.read_csv(lb_csv, dtype={"TeamId": str})
    scores = board["Score"].to_numpy(float)
    if not len(scores) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("leaderboard scores must be finite AUCs")
    if on_lb:
        own = np.isclose(scores, anchor_public, rtol=0, atol=5e-7)
        if our_team_id is not None:
            own &= board["TeamId"].eq(our_team_id).to_numpy()
        matches = np.flatnonzero(own)
        if not len(matches) or (our_team_id is not None and len(matches) != 1):
            raise ValueError(f"no unique matching anchor row at {anchor_public}; check team ID or --not-on-lb")
        scores = np.delete(scores, matches[0])
    if not len(scores):
        raise ValueError("leaderboard has no competitor rows")
    return score_ticks(scores) - score_ticks(anchor_public)


def standardized(draws: np.ndarray) -> np.ndarray:
    sd = draws.std()
    return (draws - draws.mean()) / sd if sd > 0 else np.zeros_like(draws)


def collapse_mode(scores: np.ndarray, mode: int) -> tuple[np.ndarray, np.ndarray]:
    """Map tied copies to the same simulated opponent while counting each team in ranks."""
    copies = np.flatnonzero(scores == mode)
    keep = np.ones(len(scores), bool)
    keep[copies[1:]] = False
    index = keep.cumsum() - 1
    if len(copies):
        index[copies] = copies[0]
    return keep, index


def scenario_grid(windows: list[float], loadings: list[float]) -> list[tuple[PublicModel, Scenario]]:
    """Vary inputs around one baseline and cross the high shared-noise and tuning stresses."""
    model = PublicModel(sigma_pub=0.00016, loading=loadings[0], trial_corr=0.65,
                        tuned_fraction=0.5, trials=8, trial_sd=0.00005)
    base = Scenario(window=windows[0])
    public_cases = [
        *(replace(model, sigma_pub=v) for v in (0.00008, 0.0003)),
        *(replace(model, loading=v) for v in loadings[1:]),
        replace(model, tuned_fraction=0),
        replace(model, tuned_fraction=0.85),
        replace(model, trials=16),
        replace(model, tuned_fraction=0.85, trials=16),
        replace(model, trial_corr=0.25),
        replace(model, trial_sd=0.0001),
    ]
    private_cases = [
        *(replace(base, window=v) for v in windows[1:]),
        replace(base, final_pick="public"),
        replace(base, cv_sd=0),
        replace(base, competitor_picks=1),
        replace(base, bank_split_corr=0.6),
        *(replace(base, transfer_sd=v) for v in (0.00010, 0.00025, 0.001)),
        replace(base, late_count=10),
        replace(base, drift=0.00008),
        replace(base, lb_bias=0.00008),
        replace(base, clone_mode=True),
        replace(base, late_count=10, drift=0.00008, window=max(windows)),
    ]
    high = replace(model, sigma_pub=0.0003, loading=max(loadings), tuned_fraction=0.85, trials=16)
    return list(dict.fromkeys([
        (model, base), *((case, base) for case in public_cases), *((model, case) for case in private_cases),
        (high, base), (high, replace(base, final_pick="public", transfer_sd=0.00025)),
        (high, replace(base, bank_split_corr=0.6, late_count=10, drift=0.00008, window=max(windows))),
    ]))


def print_report(report: dict) -> None:
    print(f"Scenario-conditional probabilities from {report['draws']} draws per scenario. "
          "Zero hits use the approximate 95% upper bound min(1, 3/N).")
    if report["test_rank_corr"]:
        print("Test-prediction Spearman rank correlations")
        for pair, corr in report["test_rank_corr"].items():
            print(f"  {pair}  {corr:.8f}" if corr is not None else f"  {pair}  undefined")

    def show_probability(stats: dict) -> str:
        if "p_top3_upper_95" in stats:
            return f"0 hits (UB {stats['p_top3_upper_95']:.3g})"
        return f"{stats['p_top3']:.3g}"

    rows = []
    for result in report["scenarios"]:
        row = {**result["scenario"], "teams": result["n_competitors"],
               "fit_cdf_error": result["calibration"]["max_cdf_error"],
               "nearby_cdf_error": result["calibration"]["focus_max_cdf_error"],
               **{f"{name}_top3": show_probability(stats) for name, stats in result["single"].items()}}
        if result["pairs"]:
            row.update(best_pair=result["pair_decision"],
                       best_pair_top3=show_probability(result["pairs"][result["best_pair"]]),
                       mc_se=result["best_pair_mc_se"], uplift=result["uplift_over_best_single"])
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:.3g}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--anchor-public", type=float, required=True)
    ap.add_argument("--lb", required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--sampling", choices=("iid", "finite"), default="iid")
    ap.add_argument("--cluster-score", type=float, default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--windows", type=float, nargs="+", default=[0.0006, 0.00035, 0.001],
                    help="competitor window widths below the anchor, baseline first")
    ap.add_argument("--calibration-window", type=float, default=0.0025,
                    help="wider calibration window below the anchor; lower scores are censored")
    ap.add_argument("--loadings", type=float, nargs="+", default=[0.45, 0.0, 0.84],
                    help="common anchor/bank error amplitudes in [0, 1), baseline first")
    ap.add_argument("--our-team-id", help="TeamId of the anchor row to remove when known")
    ap.add_argument("--not-on-lb", action="store_true", help="keep every leaderboard row")
    ap.add_argument("--ours-earlier", action="store_true", help="award exact private ties to our candidates")
    ap.add_argument("--workers", type=int, default=3, help="parallel OOF resampling jobs, one per public share")
    a = ap.parse_args()
    if a.anchor not in a.runs or len(set(a.runs)) != len(a.runs):
        ap.error("--runs must list distinct candidates including --anchor")
    if not (0 <= a.anchor_public <= 1 and a.draws > 0 and a.workers > 0):
        ap.error("invalid anchor AUC, draws, or worker count")
    if not (0 < a.calibration_window <= 1 and all(
            0 < window < a.calibration_window and score_ticks(window) < score_ticks(a.calibration_window)
            for window in a.windows)):
        ap.error("--calibration-window must exceed all competitor windows by at least one display tick")
    if not all(0 <= v < 1 for v in a.loadings):
        ap.error("--loadings must be in [0, 1)")
    if a.not_on_lb and a.our_team_id is not None:
        ap.error("--not-on-lb and --our-team-id are mutually exclusive")
    if a.cluster_score is not None and not 0 <= a.cluster_score <= 1:
        ap.error("--cluster-score must be a valid AUC")

    oof, test = ensemble.load(a.runs)
    if oof[ID].duplicated().any() or test[ID].duplicated().any() or len(test) != N_TEST:
        raise ValueError("prediction IDs must be unique and cover the full test set")
    y, P = oof[TARGET].to_numpy(), oof[a.runs].to_numpy()
    corr = rank_correlation(test[a.runs].to_numpy())
    transfers = transfer_draws(corr, a.draws, seed=1)
    anchor = a.runs.index(a.anchor)
    scores = read_board(a.lb, a.anchor_public, not a.not_on_lb, a.our_team_id)
    widest = score_ticks(max(a.windows))
    competitor_scores = scores[scores >= -widest]
    if not len(competitor_scores) or not len(scores[scores >= -score_ticks(a.windows[0])]):
        ap.error("empty baseline competitor window")
    top = pd.Series(competitor_scores[competitor_scores >= 0])
    cluster_tick = int(top.mode().iloc[0]) if len(top) else int(competitor_scores.max())
    if a.cluster_score is not None:
        cluster_tick = score_ticks(a.cluster_score) - score_ticks(a.anchor_public)
    cluster = np.abs(competitor_scores - cluster_tick) <= 2
    baseline = competitor_scores >= -score_ticks(a.windows[0])
    grid = scenario_grid(a.windows, a.loadings)
    report = {
        "runs": a.runs, "anchor": a.anchor, "anchor_public": a.anchor_public,
        "lb_snapshot": a.lb.replace("\\", "/").rsplit("/", 1)[-1], "sampling": a.sampling,
        "probability_scope": "scenario-conditional", "zero_hit_upper_95": min(1, 3 / a.draws), "draws": a.draws,
        "n_competitors": int(baseline.sum()), "n_cluster": int(cluster[baseline].sum()),
        "cluster_score": round(a.anchor_public + float(cluster_tick) * SCORE_STEP, 5),
        "calibration_window": a.calibration_window, "ties": "ours_earlier" if a.ours_earlier else "competitors_earlier",
        "late_entrant_public_window": 0.00035,
        "tuned_trial_counts": "half or full trial cap with equal prior probability",
        "test_rank_corr": {f"{a.runs[i]}+{a.runs[j]}": float(corr[i, j]) if np.isfinite(corr[i, j]) else None
                           for i, j in itertools.combinations(range(len(a.runs)), 2)},
        "scenarios": [],
    }
    calibrations = {}
    field_keep, _ = collapse_mode(scores, cluster_tick)
    opponent_keep, opponent_index = collapse_mode(competitor_scores, cluster_tick)
    # Resampling dominates runtime. Cache one future per share and reuse its result for the entire grid.
    with ThreadPoolExecutor(max_workers=min(a.workers, len(PUBLIC_SHARES))) as pool:
        paired = {share: pool.submit(paired_draws, y, P, a.draws, share, sampling=a.sampling)
                  for share in PUBLIC_SHARES}
        for share, pending in paired.items():
            pub, prv = pending.result()
            diff, dpub = prv - prv[:, [anchor]], pub - pub[:, [anchor]]
            report[f"share{share}"] = {
                "probability_scope": "scenario-conditional", "transfer_sd": 0.0,
                "abs_sd": {"public": float(pub[:, anchor].std()), "private": float(prv[:, anchor].std())},
                "paired": {r: {"private_mean": float(diff[:, j].mean()), "private_sd": float(diff[:, j].std()),
                               "public_sd": float(dpub[:, j].std()),
                               **probability(diff[:, j] > 0, "p_beats_anchor"),
                               # Subtract this signed shift from the candidate to reach a tie.
                               "reversal_shift": float(diff[:, j].mean())} for j, r in enumerate(a.runs)},
            }
            anchor_pub, anchor_prv = standardized(pub[:, anchor]), standardized(prv[:, anchor])
            scale = np.sqrt(share / (1 - share))
            private_cache = {}
            for model, scenario in grid:
                calibration_key = (model, scenario.clone_mode)
                if calibration_key not in calibrations:
                    fit_scores, copies = (
                        (scores[field_keep], scores[~field_keep]) if scenario.clone_mode else (scores, None)
                    )
                    calibrations[calibration_key] = calibrate(
                        fit_scores, -score_ticks(a.calibration_window), model, copies,
                        focus_cutoff=-score_ticks(a.windows[0]),
                    )
                board = calibrations[calibration_key]
                key = (model, scenario.bank_split_corr, scenario.final_pick, scenario.competitor_picks,
                       scenario.cv_sd, scenario.late_count, scenario.clone_mode)
                simulated_scores = competitor_scores[opponent_keep] if scenario.clone_mode else competitor_scores
                if key not in private_cache:
                    private_cache[key] = private_competitors(
                        board, model, simulated_scores, anchor_pub, anchor_prv, scale=scale,
                        split_corr=scenario.bank_split_corr, final_pick=scenario.final_pick,
                        picks=scenario.competitor_picks, late_count=scenario.late_count,
                        late_cutoff=-score_ticks(report["late_entrant_public_window"]), seed=2, cv_sd=scenario.cv_sd,
                    )
                keep = competitor_scores >= -score_ticks(scenario.window)
                current = opponent_index[keep] if scenario.clone_mode else np.flatnonzero(keep)
                late = len(simulated_scores) + np.arange(scenario.late_count)
                opponents = private_cache[key][:, np.r_[current, late]]
                opponents[:, :int(keep.sum())] -= scenario.lb_bias * cluster[keep]
                ours = diff + scenario.transfer_sd * (transfers - transfers[:, [anchor]])
                ranks = private_ranks(ours, opponents + scenario.drift, ours_earlier=a.ours_earlier)
                report["scenarios"].append({
                    "scenario": {**asdict(model), **asdict(scenario), "public_share": share},
                    "n_competitors": opponents.shape[1], "calibration": board.diagnostics,
                    "transfer_vs_anchor": {run: probability(ours[:, j] > 0, "p_beats_anchor")
                                           for j, run in enumerate(a.runs)},
                    **summarize(ranks, a.runs, corr, scenario.transfer_sd),
                })
    if a.out:
        p = paths.ROOT / a.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    print_report(report)


if __name__ == "__main__":
    main()
