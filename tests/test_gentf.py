import numpy as np
import pandas as pd
import pytest

from attrition import TARGET, data, train


@pytest.fixture(scope="module", autouse=True)
def single_thread_torch():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("shuffled", [False, True])
def test_gentf_cv(sandbox, monkeypatch, shuffled):
    if shuffled:
        original_load = data.load

        def load_shuffled(*args, **kwargs):
            dataset = original_load(*args, **kwargs)
            dataset.train[TARGET] = np.random.default_rng(7).permutation(dataset.train[TARGET].to_numpy())
            return dataset

        monkeypatch.setattr(data, "load", load_shuffled)

    config = {
        "id": "test_gentf",
        "model": {
            "kind": "gentf",
            "device": "cpu",
            "params": {
                "d_model": 32, "n_layers": 1, "n_heads": 2, "dropout": 0.0,
                "n_epochs": 6, "n_orders": 2, "batch_size": 96, "lr": 0.005,
            },
        },
    }
    auc = train.run(config, record=False)["cv_auc"]
    if shuffled:
        assert auc == pytest.approx(0.5, abs=0.06)
    else:
        assert auc > 0.6


def test_tokenizer_uses_observed_field_values():
    # Competition data.load shares categorical dtype metadata across train and test.
    from attrition.gentf import _Tokenizer

    categories = pd.CategoricalDtype(["A", "B", "C"])
    tokenizer = _Tokenizer(["department"])
    training = tokenizer.fit_transform(pd.DataFrame({
        "department": pd.Series(["A", "B"], dtype=categories),
        "age": [20, 21],
        "burnout_score": [-0.1, 1.2],
        "monthly_income": [1500, 15000],
    }))
    observed, unknown = tokenizer.transform(pd.DataFrame({
        "department": pd.Series(["A", "C"], dtype=categories),
        "age": [20, 22],
        "burnout_score": [-0.1, 3.2],
        "monthly_income": [15000, 1501],
    })).tolist()
    first, second = training.tolist()
    assert observed == [*first[:4], *second[4:]]
    assert unknown == [0, 0, 0, second[3], first[4], 0]
    assert first[4] == second[4]
    assert first[5] != second[5]
