import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from attrition import ID, TARGET, cv, data, models


@pytest.fixture(scope="module", autouse=True)
def single_thread_torch():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def split(sandbox):
    ds = data.load(with_original=False)
    fold = cv.load_folds("skf_k5_s42", ds.train[ID])
    X = ds.train.drop(columns=[ID, TARGET])
    y = ds.train[TARGET].to_numpy()
    # Use two fixture folds for validation to reduce noise in the shuffled-label AUC.
    va = fold < 2
    return X.loc[~va], y[~va], X.loc[va], y[va], ds.categorical


@pytest.fixture
def params():
    return {
        "d_model": 32, "n_layers": 1, "n_heads": 2, "dropout": 0.1,
        "n_epochs": 8, "n_orders": 4, "batch_size": 64, "lr": 0.005,
    }


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "cls"])
@pytest.mark.parametrize("shuffled", [False, True], ids=["signal", "shuffled"])
def test_fieldtf_auc(split, params, causal, shuffled):
    X_tr, y_tr, X_va, y_va, categorical = split
    if shuffled:
        labels = np.random.default_rng(7).permutation(np.r_[y_tr, y_va])
        y_tr, y_va = np.split(labels, [len(y_tr)])
    model = models.make("fieldtf", {**params, "causal": causal}, categorical, "cpu", 42)
    info = model.fit(X_tr, y_tr, X_va, y_va)
    probs = model.predict(X_va)
    assert probs.shape == (len(X_va),)
    assert np.all((probs >= 0) & (probs <= 1))
    auc = roc_auc_score(y_va, probs)
    assert info["val_auc"] == [auc]
    if shuffled:
        assert auc == pytest.approx(0.5, abs=0.06)
    else:
        assert auc > 0.6


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "cls"])
def test_fieldtf_seed(split, params, causal):
    X_tr, y_tr, X_va, y_va, categorical = split
    params = {**params, "causal": causal, "n_epochs": 2}
    first, second = (models.make("fieldtf", params, categorical, "cpu", 42) for _ in range(2))
    first.fit(X_tr, y_tr, X_va, y_va)
    second.fit(X_tr, y_tr, X_va, y_va)
    np.testing.assert_array_equal(first.predict(X_va), second.predict(X_va))
