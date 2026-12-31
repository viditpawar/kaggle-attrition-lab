"""T041: amanatar-free stacks. Adds HALNet (public notebook output) to the Gram, then tests tiers with/without fold-mixed members at several C."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/pilots")
from gramlib import *  # noqa: E402,F403
import gramlib as gl  # noqa: E402

D = Path("data/external/banks/sweep1231/halnet")
o1, o2, tm = pd.read_csv(D / "oof_narwhal.csv"), pd.read_csv(D / "oof_halnet_g_orders.csv"), pd.read_csv(D / "test_members.csv")
for d in (o1, o2, tm):
    print(list(d.columns), len(d), d.iloc[0].to_dict())
assert (np.sort(o1.id) == Y["id"]).all()
o1, tm = o1.set_index("id").loc[Y["id"]], tm.set_index("id").loc[Y["tid"]]
assert (pd.crosstab(o1.fold.astype(int), f) > 0).sum().sum() == 5, "fold mismatch"
Ho = np.column_stack([o1[c] * 1.64 for c in ("halnet", "halnet_g")]).astype(np.float32)
Hn = np.column_stack([tm[c] * 1.64 for c in ("halnet", "halnet_g")]).astype(np.float32)
print("halnet auc", [round(auc(y, Ho[:, j]), 6) for j in range(2)], "mean/sd oof", Ho.mean(0), Ho.std(0), "test", Hn.mean(0), Hn.std(0))
X2, Xt2 = np.hstack([np.asarray(X), Ho - Ho.mean(0)]), np.hstack([np.asarray(Xt), Hn - Ho.mean(0)])
nm = names + ["NEW_halnet", "NEW_halnet_g"]
pub = np.array([publisher(n) for n in nm])
ref = np.load("artifacts/logs/cands1231.npz")["B20-am_C0.003|o"]
q = 1 / (1 + np.exp(-ref))
s = np.maximum(q * (1 - q), 1e-9)
Hs, bs = [], []
for k in range(5):
    A, bb = np.zeros((len(nm) + 1,) * 2), np.zeros(len(nm) + 1)
    for a in np.array_split(rows[k], 4):
        Xa = np.c_[X2[a], np.ones(len(a))].astype(np.float64)
        A += (Xa * s[a, None]).T @ Xa
        bb += Xa.T @ (s[a] * ref[a] + y[a] - q[a])
    Hs.append(A)
    bs.append(bb)
np.savez("artifacts/logs/gram1231c.npz", H=np.array(Hs), b=np.array(bs), Ht=np.zeros(1), names=np.array(nm), w=np.zeros(1))
np.save("artifacts/logs/X1231c.npy", X2)
np.save("artifacts/logs/Xt1231c.npy", Xt2)
print("saved", X2.shape)
