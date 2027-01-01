"""T036 pilot. Replace 10% of the parent ensemble's logits with a quantile-matched fixed-order GenTF bag."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

from attrition import evaluate, submission


def read_bank(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file hash: {path}")
    return pd.read_csv(path)


def blend(parent, bank, groups):
    """Map average ranks to parent probabilities within each scoring population."""
    result = np.empty(len(parent))
    for group in np.unique(groups):
        mask = groups == group
        base = parent[mask]
        ranks = rankdata(bank[mask]) - 1
        mapped = np.interp(ranks, np.arange(len(base)), np.sort(base))
        result[mask] = expit(0.9 * logit(base) + 0.1 * logit(mapped))
    return result


def align(base, bank):
    if not base.id.is_unique or not bank.id.is_unique or set(base.id) != set(bank.id):
        raise ValueError("ID mismatch")
    return bank.set_index("id").loc[base.id].reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_repo", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", choices=["B0007", "B0008"], default="B0008")
    args = parser.parse_args()
    root = args.main_repo
    oof = pd.read_parquet(root / f"artifacts/oof/{args.parent}.parquet")
    bank = align(oof, read_bank(args.bank / "base_oof.csv",
        "0416bdaa18f35216e2d2be6c0dc068903d2543cb3f279f35f503dd7379c5765d"))
    if not np.array_equal(oof.fold, bank.fold):
        raise ValueError("Fold mismatch")
    pred = blend(oof.pred.to_numpy(), bank.gentf_fixed_bag4.to_numpy(), oof.fold.to_numpy())
    for run in ("B0007", "B0008"):
        ref = align(oof, pd.read_parquet(root / f"artifacts/oof/{run}.parquet"))
        if not np.array_equal(ref[["fold", "attrition"]], oof[["fold", "attrition"]]):
            raise ValueError("Reference mismatch")
        print(run, evaluate.delong_paired(oof.attrition, pred, ref.pred))
        delta = np.subtract(evaluate.fold_aucs(oof.attrition, pred, oof.fold),
                            evaluate.fold_aucs(oof.attrition, ref.pred, oof.fold))
        print("fold deltas", delta)
    test = pd.read_parquet(root / f"artifacts/test/{args.parent}.parquet")
    external = align(test, read_bank(args.bank / "base_test.csv",
        "9ec0b5f1f2d35ea0bd1653adcd04182fa9a62aa0f5af5d125f98305d7d2eefd2"))
    test["attrition"] = blend(test.pred.to_numpy(), external.gentf_fixed_bag4.to_numpy(), np.zeros(len(test)))
    sub = test[["id", "attrition"]]
    errors = submission.validate(sub, pd.read_csv(root / "data/raw/sample_submission.csv"))
    if errors:
        raise ValueError(errors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.output, index=False)
    print(f"Validated {len(sub)} rows in {args.output}")


if __name__ == "__main__":
    main()

