import numpy as np
import pytest

from attrition import TARGET, data, train


def _config(kind):
    params = {"n_epochs": 3, "batch_size": 128, "lr": 0.003, "n_threads": 1}
    if kind == "realmlp":
        params["hidden_sizes"] = [32, 32]
    else:
        params.update(tabm_k=4, d_block=32, n_blocks=2)
    return {"id": f"test_{kind}", "model": {"kind": kind, "device": "cpu", "params": params}}


@pytest.fixture(scope="module", autouse=True)
def require_pytabkit():
    pytest.importorskip("pytabkit")


@pytest.mark.parametrize("kind", ["realmlp", "tabm"])
def test_neural_model_learns_signal(sandbox, kind):
    result = train.run(_config(kind), record=False)
    assert result["cv_auc"] > 0.6


def test_realmlp_shuffled_target_gives_chance_auc(sandbox, monkeypatch):
    original_load = data.load

    def shuffled(*args, **kwargs):
        dataset = original_load(*args, **kwargs)
        dataset.train[TARGET] = np.random.default_rng(7).permutation(dataset.train[TARGET].to_numpy())
        return dataset

    monkeypatch.setattr(data, "load", shuffled)
    result = train.run(_config("realmlp"), record=False)
    assert result["cv_auc"] == pytest.approx(0.5, abs=0.06)
