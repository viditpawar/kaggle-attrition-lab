import numpy as np
from sklearn.metrics import roc_auc_score

from attrition import lbsim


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


def test_eb_shrinks_towards_mean():
    d = np.array([-2e-4, 0.0, 1e-4, 3e-4])
    m, s = lbsim.eb_posterior(d, sigma=1e-3)  # noise >> spread -> near-total shrinkage
    assert np.all(np.abs(m - d.mean()) < np.abs(d - d.mean()) + 1e-12)
    assert np.allclose(m, d.mean(), atol=2e-5) and np.all(s > 0)


def test_ranks_and_best_of_two():
    prv = np.full((50, 2), 0.84)
    prv[:, 1] = 0.83  # candidate 1 is much worse
    gaps = np.array([-0.005, -0.004, 0.0])  # two weak competitors, one equal to the anchor
    sc = lbsim.Scenario(sigma_pub=1e-5, rho=0.0, lb_bias=0.0, opt_per_weight=0.0)
    r = lbsim.simulate(prv, 0, np.zeros(2), gaps, np.zeros(3), sc)
    assert set(np.unique(r[:, 1])) == {4}  # beaten by everyone
    assert r[:, 0].max() <= 2
    out = lbsim.summarize(r, ["a", "b"])
    assert out["pairs"]["a+b"]["p_top3"] == out["single"]["a"]["p_top3"]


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
    f.write_text("Score\n0.8390\n0.83889\n0.83888\n0.83888\n0.83887\n")
    gaps, cluster, mode = lbsim.competitors(str(f), 0.83888)
    assert len(gaps) == 4 and np.isclose(sorted(gaps)[0], -1e-5)  # only ONE 0.83888 row dropped, neighbours kept
    import pytest
    with pytest.raises(ValueError):
        lbsim.competitors(str(f), 0.83886)
