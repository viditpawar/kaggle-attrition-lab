import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from attrition import lbsim
from attrition.lbsim_competitors import (
    PublicModel,
    calibrate,
    private_competitors,
    private_trials,
    score_ticks,
)


def test_fast_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    s = rng.normal(size=5000) + y
    assert abs(lbsim.fast_auc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_paired_draws_identical_candidates(monkeypatch):
    monkeypatch.setattr(lbsim, "N_TEST", 2000)
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 5000)
    p = rng.random(5000) + 0.3 * y
    pub, prv = lbsim.paired_draws(y, np.c_[p, p], 5, 0.2)
    assert np.allclose(pub[:, 0], pub[:, 1]) and np.allclose(prv[:, 0], prv[:, 1])
    assert prv[:, 0].std() > 0  # different rows per draw


def test_max_of_trials_inflates_public_vs_private():
    rng = np.random.default_rng(40)
    tuned = PublicModel(sigma_pub=0.0002, loading=0.3, trial_corr=0.5,
                        tuned_fraction=1.0, trials=10, trial_sd=0.0)
    untuned = PublicModel(sigma_pub=0.0002, loading=0.3, trial_corr=0.5,
                          tuned_fraction=0.0, trials=10, trial_sd=0.0)
    # Sample displayed gaps and conditional trial maxima from the same model used by the simulator.
    likelihood = tuned.likelihood()
    offsets = np.arange(-likelihood.radius, likelihood.radius + 1)
    observed = rng.choice(offsets, 20_000, p=likelihood.mass / likelihood.mass.sum())
    selected, counts = likelihood.selected_trials(observed, rng)
    final = private_trials(selected, counts, tuned, 0.5, "public", 1, rng)
    untuned_likelihood = untuned.likelihood()
    untuned_ticks = np.arange(-untuned_likelihood.radius, untuned_likelihood.radius + 1)
    untuned_mean = untuned_ticks @ untuned_likelihood.mass * 1e-5
    assert set(counts) == {5, 10}
    assert abs(untuned_mean) < 1e-8
    assert observed.mean() * 1e-5 - final.mean() > 0.00015
    assert abs(final.mean()) < 2e-6


def test_calibration_recovers_prior_from_rounded_synthetic_board():
    rng = np.random.default_rng(41)
    model = PublicModel(sigma_pub=0.00018, loading=0.45, trial_corr=0.55,
                        tuned_fraction=0.65, trials=8, trial_sd=0.00007)
    mean, sd = -0.0008, 0.00035
    truth = rng.normal(mean, sd, 60_000)
    team = rng.normal(0, model.team_sd, len(truth))
    trials = rng.normal(0, model.public_trial_sd, (len(truth), model.trials))
    tuned = rng.random(len(truth)) < model.tuned_fraction
    counts = np.where(tuned, rng.choice([4, 8], len(truth)), 1)
    scores = score_ticks(truth + team + np.where(np.arange(8) < counts[:, None], trials, -np.inf).max(axis=1))
    fit = calibrate(scores, -220, model, focus_cutoff=-75)
    recovered = (fit.first_strength + np.arange(len(fit.prior))) * 1e-5
    recovered_mean = recovered @ fit.prior
    recovered_sd = np.sqrt((recovered - recovered_mean)**2 @ fit.prior)
    assert recovered_mean == pytest.approx(mean, abs=1.5e-5)
    assert recovered_sd == pytest.approx(sd, abs=1.5e-5)
    assert fit.diagnostics["max_cdf_error"] < 0.01
    assert fit.diagnostics["focus_max_cdf_error"] < 0.02

    censored = calibrate(scores, -120, model)
    assert censored.diagnostics["n_below_window"] > 0
    assert censored.diagnostics["max_cdf_error"] < 0.01
    assert np.allclose(censored.diagnostics["observed_gap_quantiles"],
                       censored.diagnostics["fitted_gap_quantiles"], atol=2e-5)


def test_joint_relative_errors_use_both_anchor_draws():
    model = PublicModel(sigma_pub=0.00016, loading=0.84, trial_corr=0.65,
                        tuned_fraction=0.5, trials=8, trial_sd=0.00005)
    gaps = np.arange(-30, 10)
    board = calibrate(gaps, -30, model)
    zeros = np.zeros(20)
    settings = dict(scale=0.5, split_corr=0.6, final_pick="cv", picks=2, late_count=0, late_cutoff=-35, seed=9)
    base = private_competitors(board, model, gaps, zeros, zeros, **settings)
    delta = np.linspace(-1, 1, len(zeros))
    changed = private_competitors(board, model, gaps, delta, -delta, **settings)
    shared_change = (1 + settings["scale"]) * model.sigma_pub * model.loading * delta / np.sqrt(2)
    assert np.allclose(changed - base, shared_change[:, None])


def test_final_picks_and_late_entrants_reuse_incumbent_trials():
    model = PublicModel(0.00016, 0.45, 0.65, 0.8, 8, 0.00005)
    gaps = np.arange(-30, 10)
    board = calibrate(gaps, -30, model)
    zeros = np.zeros(40)
    settings = dict(scale=0.5, split_corr=0.0, final_pick="cv", late_cutoff=-20, seed=9)
    one = private_competitors(board, model, gaps, zeros, zeros, **settings, picks=1, late_count=0)
    two = private_competitors(board, model, gaps, zeros, zeros, **settings, picks=2, late_count=0)
    late = private_competitors(board, model, gaps, zeros, zeros, **settings, picks=2, late_count=3)
    assert np.all(two >= one)
    assert np.any(two > one)
    assert late.shape == (len(zeros), len(gaps) + 3)
    np.testing.assert_array_equal(late[:, :len(gaps)], two)


def test_cv_best_and_public_best_select_different_trials():
    model = PublicModel(0.00016, 0.45, 0.65, 1.0, 8, 0.00005)
    public = np.full(200, 0.00016)
    counts = np.full(len(public), model.trials)
    cv = private_trials(public, counts, model, 0, "cv", 1, np.random.default_rng(10))
    lb = private_trials(public, counts, model, 0, "public", 1, np.random.default_rng(10))
    assert np.all(cv >= lb)
    assert np.any(cv > lb)

    one_file = PublicModel(0.00016, 0.45, 0.65, 0.0, 1, 0.00005)
    counts[:] = 1
    cv = private_trials(public, counts, one_file, 0.5, "cv", 2, np.random.default_rng(10))
    lb = private_trials(public, counts, one_file, 0.5, "public", 1, np.random.default_rng(10))
    np.testing.assert_array_equal(cv, lb)


def test_modal_bank_copies_share_one_draw_and_count_as_separate_teams():
    scores = np.array([-1, 0, 4, 0, -5, 0])
    keep, index = lbsim.collapse_mode(scores, 0)
    assert scores[keep][index].tolist() == scores.tolist()
    assert index.tolist() == [0, 1, 2, 1, 3, 1]
    model = PublicModel(0.0001, 0.45, 0.65, 0.5, 8, 0.00005)
    fit = calibrate(scores[keep], -4, model, scores[~keep])
    assert fit.diagnostics["n_copies"] == 2
    assert fit.diagnostics["n_in_window"] == 5
    draws = np.array([[-0.0001, 0.0001, -0.0004, -0.0005]])[:, index]
    assert lbsim.private_ranks(np.array([[0.0]]), draws).item() == 4


def test_ranks_and_best_of_two():
    ours = np.array([[0.84, 0.83], [0.83, 0.84]])
    opponents = np.broadcast_to([0.835, 0.836, 0.841], (2, 3))
    r = lbsim.private_ranks(ours, opponents)
    assert r.tolist() == [[2, 4], [4, 2]]
    out = lbsim.summarize(r, ["a", "b"])
    assert out["pairs"]["a+b"]["p_top3"] == 1
    assert out["single"]["a"]["p_top3"] == 0.5
    assert out["pairs"]["a+b"]["uplift_se"] == pytest.approx(0.5)


def test_equal_private_scores_rank_earlier_submission_first():
    ours = np.array([[0.84, 0.83]])
    opponents = np.array([[0.84, 0.84, 0.840000001, 0.839999999]])
    assert lbsim.private_ranks(ours, opponents).tolist() == [[4, 5]]
    assert lbsim.private_ranks(ours, opponents, ours_earlier=True).tolist() == [[2, 5]]


def test_zero_hits_bound_and_pair_tie():
    ranks = np.full((1000, 3), 12)
    out = lbsim.summarize(ranks, ["a", "b", "c"], np.ones((3, 3)))
    assert out["probability_scope"] == "scenario-conditional"
    assert out["pair_decision"] == "tie"
    assert out["gap_se"] == 0
    for entry in [*out["single"].values(), *out["pairs"].values()]:
        for label in ("p_top3", "p_top10"):
            assert entry[label] == 0
            assert entry[f"{label}_hits"] == 0
            assert entry[f"{label}_upper_95"] == 3 / 1000
    assert out["pairs"]["a+b"]["test_rank_corr"] == 1
    assert lbsim.probability(np.array([False]), "p")["p_upper_95"] == 1


def test_transfer_uses_test_rank_correlations():
    corr = lbsim.rank_correlation(np.array([[1, 1, 2], [2, 4, 2], [3, 9, 2]]))
    assert corr[0, 1] == pytest.approx(1)
    assert np.isnan(corr[0, 2])
    draws = lbsim.transfer_draws(corr, 10_000, seed=17)
    assert np.allclose(draws[:, 0], draws[:, 1], atol=1e-7)
    assert abs(np.corrcoef(draws.T)[0, 2]) < 0.03


def test_fast_auc_ties_midrank():
    y, s = np.array([0, 1]), np.array([0.5, 0.5])
    assert lbsim.fast_auc(y, s) == 0.5 and lbsim.fast_auc(y[::-1], s) == 0.5
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 3000)
    s = np.round(rng.normal(size=3000) + y, 1)  # heavy ties
    assert abs(lbsim.fast_auc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_iid_sampling_wider_than_finite(monkeypatch):
    monkeypatch.setattr(lbsim, "N_TEST", 4000)
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 5000)
    p = rng.random(5000) + 0.3 * y
    _, f = lbsim.paired_draws(y, p[:, None], 200, 0.2, sampling="finite")
    _, i = lbsim.paired_draws(y, p[:, None], 200, 0.2, sampling="iid")
    assert i[:, 0].std() > f[:, 0].std()


def test_competitors_exact_own_row(tmp_path):
    f = tmp_path / "lb.csv"
    f.write_text("Score,TeamId\n0.8390,1\n0.83889,2\n0.83888,3\n0.83888,4\n0.83887,5\n")
    assert lbsim.read_board(str(f), 0.83888).tolist() == [12, 1, 0, -1]
    assert lbsim.read_board(str(f), 0.83888, our_team_id="4").tolist() == [12, 1, 0, -1]
    assert len(lbsim.read_board(str(f), 0.83888, on_lb=False)) == 5
    with pytest.raises(ValueError):
        lbsim.read_board(str(f), 0.83886)
    with pytest.raises(ValueError):
        lbsim.read_board(str(f), 0.83888, our_team_id="2")


def test_cli_old_options_cache_draws_across_scenarios(monkeypatch, tmp_path, capsys):
    rng = np.random.default_rng(25)
    y = np.tile([0, 1], 100)
    a = rng.random(len(y)) + 0.3 * y
    b = a + rng.normal(0, 0.02, len(a))
    oof = pd.DataFrame({"id": np.arange(len(y)), "attrition": y, "a": a, "b": b})
    test = oof.iloc[:100].drop(columns="attrition")
    monkeypatch.setattr(lbsim, "N_TEST", len(test))
    monkeypatch.setattr(lbsim.ensemble, "load", lambda runs: (oof, test))
    shares = []
    paired_draws = lbsim.paired_draws

    def count_draws(y, p, draws, share, **kwargs):
        shares.append(share)
        return paired_draws(y, p, draws, share, **kwargs)

    monkeypatch.setattr(lbsim, "paired_draws", count_draws)
    lb = tmp_path / "board.csv"
    lb.write_text("Score\n0.84009\n0.84009\n0.84\n0.83950\n0.83910\n0.8388\n0.836\n")
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["lbsim", "--runs", "a", "b", "--anchor", "a", "--anchor-public", "0.84",
                                      "--lb", str(lb), "--cluster-score", "0.84009", "--out", str(out), "--draws", "12"])
    lbsim.main()
    assert sorted(shares) == [0.2, 0.25, 0.3]
    assert "Scenario-conditional probabilities" in capsys.readouterr().out
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["sampling"] == "iid"
    for share in shares:
        assert "reversal_shift" in report[f"share{share}"]["paired"]["b"]
    for entry in report["scenarios"]:
        assert entry["calibration"]["n_in_window"] > entry["n_competitors"] or entry["scenario"]["late_count"]
        assert entry["pairs"]["a+b"]["test_rank_corr"] == report["test_rank_corr"]["a+b"]
