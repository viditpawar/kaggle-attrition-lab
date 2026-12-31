"""T041 control: implied test/OOF gain ratio for stacks built ONLY from our own models (no possible third-party leakage)."""
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, "scripts/pilots")
from attrition import ensemble  # noqa: E402
from attrition.evaluate import auc  # noqa: E402


def eauc(p, s):
    o = np.argsort(s, kind="stable")
    q = p[o]
    neg = np.cumsum(1 - q) - 0.5 * (1 - q)
    return float((q * neg).sum() / (q.sum() * (1 - q).sum()))


R = ["E0014", "E0009", "E0015", "E0008", "E0012", "E0013"]
o, t = ensemble.load(R)
y, f = o["attrition"].to_numpy(), o["fold"].to_numpy()


def stack(rs):
    n, _, a = ensemble._nested_cv(o[rs].to_numpy(), y, f, "logit", 0.01)
    return n, ensemble.Blender("logit", 0.01).fit(o[rs].to_numpy(), y).predict(t[rs].to_numpy()), a


full = stack(R)
print("member aucs", {r: round(auc(y, o[r].to_numpy()), 6) for r in R}, "full", round(full[2], 6))
for k in (1, 2, 3):
    rat = []
    for c in combinations(R, k):
        s = stack(list(c))
        io = eauc(full[0], full[0]) - eauc(full[0], s[0])
        it = eauc(full[1], full[1]) - eauc(full[1], s[1])
        rat.append((full[2] - s[2], io, it, it / io))
    r = np.array(rat)
    print(f"full vs {k}-member own stacks: n={len(r)} mean actual {r[:,0].mean():.2e} implied oof {r[:,1].mean():.2e} "
          f"test {r[:,2].mean():.2e} ratio {r[:,3].mean():.2f} [{r[:,3].min():.2f},{r[:,3].max():.2f}]", flush=True)
