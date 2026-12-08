from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtri
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

CORE = [
    'burnout_score', 'engagement_score', 'work_life_balance_score', 'manager_support_score',
    'overtime_hours_per_week', 'performance_rating', 'salary_hike_pct', 'years_since_promotion',
    'monthly_income', 'years_at_company', 'age', 'commute_minutes',
]
PAIRS = list(combinations(CORE[:5], 2)) + [
    ('engagement_score', 'performance_rating'),
    ('salary_hike_pct', 'years_since_promotion'),
    ('monthly_income', 'years_at_company'),
    ('age', 'years_at_company'),
    ('work_mode', 'overtime_hours_per_week'),
    ('engagement_score', 'manager_support_score'),
]
PAIRS = list(dict.fromkeys(PAIRS))


def copula(X, y, V, _):
    numeric = list(X.select_dtypes(include='number').columns)
    categorical = X.columns.difference(numeric).difference(['department', 'job_role'])
    scores = np.full((2, len(V)), 0.0)
    train_z = [[] for _ in range(2)]
    valid_z = [[] for _ in range(2)]
    fields = [(X[c], V[c], True) for c in numeric]
    fields += [(X[c], V[c], False) for c in categorical]
    fields.append((X.department.astype(str) + '/' + X.job_role.astype(str),
                   V.department.astype(str) + '/' + V.job_role.astype(str), False))
    for tr, va, is_numeric in fields:
        index = pd.Index(tr.unique()).sort_values()
        ti, vi = index.get_indexer(tr), index.get_indexer(va)
        n = np.bincount(ti)
        yes = np.bincount(ti, weights=y, minlength=len(n))
        posterior = (yes + 12 * y.mean()) / (n + 12)
        for cls, (mask, conditional) in enumerate(((y == 0, 1-posterior), (y == 1, posterior))):
            mass = n * conditional
            mass /= mass.sum()
            known = vi != -1
            scores[cls, known] += np.log(mass[vi[known]])
            if is_numeric:
                cdf = mass.cumsum()
                codes = ndtri(np.clip(cdf - 0.5 * mass, 1e-6, 1-1e-6))
                actual = codes[ti[mask]]
                train_z[cls].append(actual)
                interpolation = np.interp(va.to_numpy(), index.to_numpy(), codes)
                valid_z[cls].append(interpolation)
    for cls in range(2):
        tr, va = np.column_stack(train_z[cls]), np.column_stack(valid_z[cls])
        va = (va - tr.mean(axis=0)) / tr.std(axis=0)
        R = 0.985 * np.corrcoef(tr.T) + 0.015 * np.eye(tr.shape[1])
        Q = np.linalg.inv(R) - np.eye(tr.shape[1])
        scores[cls] -= 0.5 * (np.linalg.slogdet(R)[1] + np.sum((va @ Q) * va, axis=1))
    return expit(scores[1] - scores[0] + logit(y.mean()))


def exact_design(X, V, include_phases=False):
    blocks = []
    for name in X:
        tr, va = X[name], V[name]
        index, counts = np.unique(tr, return_counts=True)
        index = pd.Index(index[counts >= 20])
        train_ids = index.get_indexer(tr).astype(np.int32) + 1
        valid_ids = index.get_indexer(va).astype(np.int32) + 1
        is_dense = pd.api.types.is_numeric_dtype(tr) and len(index) >= 30
        blocks.append((train_ids, valid_ids, len(index)+1, index.to_numpy() if is_dense else None))
        if include_phases and is_dense and np.issubdtype(tr.dtype, np.floating):
            phase = [(np.rint(s.to_numpy() * 10).astype(np.int32) % 10) for s in (tr, va)]
            blocks.append((*phase, 10, None))
    return blocks


def categorical_matrix(blocks, validation=False):
    lengths = np.asarray([b[2] for b in blocks], dtype=np.int32)
    offsets = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)[:-1]]
    indexes = np.column_stack([b[validation] + start for b, start in zip(blocks, offsets)])
    n, d = indexes.shape
    return sparse.csr_matrix((np.ones(n*d), indexes.ravel(), np.arange(n+1, dtype=np.int32)*d),
                             shape=(n, int(lengths.sum())))


def grid_penalty(block, y, size=None):
    ti, _, k, values = block
    regularization = sparse.eye(k, format='csr') * 12.0
    if values is None and size is None:
        return regularization
    if values is not None:
        a = np.arange(1, k-1)
        b = a+1
        gaps = np.diff(values)
        gap = np.maximum(gaps / np.median(gaps), 1)
        phase_boundary = np.zeros_like(gap, dtype=float)
        if np.issubdtype(values.dtype, np.floating):
            tenths = np.rint(values * 10).astype(int)
            phase_boundary = ((tenths[:-1] % 10 == 0) | (tenths[1:] % 10 == 0)) * 3.0
        gap = gap * (1 + phase_boundary)
    else:
        shape = size
        cells = np.arange(k).reshape(shape)
        a = np.r_[cells[:-1, :].ravel(), cells[:, :-1].ravel()]
        b = np.r_[cells[1:, :].ravel(), cells[:, 1:].ravel()]
        gap = np.ones(len(a))
        regularization = sparse.eye(k, format='csr') * 40.0
    n = np.bincount(ti, minlength=k)
    p = np.bincount(ti, weights=y, minlength=k)
    p += 20 * y.mean()
    q = n + 20 - p
    observed = (np.log(p[b]/q[b]) - np.log(p[a]/q[a]))**2
    noise = 1/p[b] + 1/p[a] + 1/q[b] + 1/q[a]
    reliability = (np.minimum(n[a], n[b]) / (np.minimum(n[a], n[b]) + 200))**2
    signal = np.average((observed-noise) / gap, weights=reliability + 1e-12)
    precision = 1 / np.clip(signal, 0.0016, 0.25)
    weights = precision / gap
    graph = sparse.coo_matrix((np.r_[weights, weights, -weights, -weights],
                              (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(k,k))
    return regularization + graph.tocsr()


def fit_logistic(S, y, penalty, dense=None, dense_prior=100.0):
    n, d = S.shape
    extra = 0 if dense is None else dense.shape[1]
    counts = np.asarray(S.sum(axis=0)).ravel()
    diagonal = np.r_[0.11*n, 0.11*counts + penalty.diagonal(),
                     [] if dense is None else 0.11*np.einsum('ij,ij->j', dense, dense) + dense_prior]
    scale = 1 / np.sqrt(diagonal)
    initial = np.zeros(d+1+extra)
    initial[0] = logit(y.mean()) / scale[0]
    transpose = S.T

    def objective(parameters):
        coef = parameters * scale
        w, v = coef[1:d+1], coef[d+1:]
        m = coef[0] + S @ w
        if dense is not None:
            m += dense @ v
        Pw = penalty @ w
        residual = expit(m) - y
        loss = np.sum(np.logaddexp(0, m) - y*m) + 0.5 * (w @ Pw + dense_prior * (v @ v))
        gradient = np.r_[residual.sum(), transpose @ residual + Pw,
                         [] if dense is None else dense.T @ residual + dense_prior*v]
        return loss, gradient * scale

    result = minimize(objective, initial, jac=True, method='L-BFGS-B',
                      options={'gtol': 2e-4, 'ftol': 1e-11, 'maxiter': 190, 'maxcor': 16})
    print(f'  logistic: iterations={result.nit}, loss={result.fun:.7f}, {result.message}', flush=True)
    return result.x * scale


def empirical_grid(X, y, V, _):
    blocks = exact_design(X, V, include_phases=True)
    penalties = [grid_penalty(b, y) for b in blocks]
    splits = {}
    for name in set(sum((list(pair) for pair in PAIRS), [])):
        if pd.api.types.is_numeric_dtype(X[name]):
            cuts = np.unique(np.quantile(X[name], np.arange(1, 12)/12))
            tr, va = [np.searchsorted(cuts, s, 'left').astype(np.int32) for s in (X[name], V[name])]
            splits[name] = (tr, va, len(cuts)+1)
        else:
            index = pd.Index(X[name].unique()).sort_values()
            splits[name] = (index.get_indexer(X[name]).astype(np.int32)+1,
                            index.get_indexer(V[name]).astype(np.int32)+1, len(index)+1)
    for a,b in PAIRS:
        ta, va, ka = splits[a]
        tb, vb, kb = splits[b]
        block = (ta*kb+tb, va*kb+vb, ka*kb, None)
        blocks.append(block)
        penalties.append(grid_penalty(block, y, size=(ka,kb)))
    train = categorical_matrix(blocks)
    coef = fit_logistic(train, y, sparse.block_diag(penalties, format='csr'))
    del train
    return expit(coef[0] + categorical_matrix(blocks, True) @ coef[1:])


def percentile(X, V, columns):
    pairs = []
    for name in columns:
        sorted_values = np.sort(X[name].to_numpy())
        def rank(s):
            left = np.searchsorted(sorted_values, s, side='left')
            right = np.searchsorted(sorted_values, s, side='right')
            return (left+right) / (2*len(sorted_values))
        pairs.append((rank(X[name]), rank(V[name])))
    return tuple(np.column_stack(v) for v in zip(*pairs))


def kernel(X, y, V, _):
    tr, va = percentile(X, V, CORE)
    anchors = tr[np.random.default_rng(42).choice(len(tr), 128, replace=False)]

    def anova(values):
        shape = (len(values), len(anchors))
        degree1 = np.zeros(shape)
        degree2 = np.zeros(shape)
        degree3 = np.zeros(shape)
        for a,b in zip(values.T, anchors.T):
            similarity = np.exp(-0.5*((a[:,None] - b[None,:])/0.18)**2) - 0.40
            degree3 += similarity * degree2
            degree2 += similarity * degree1
            degree1 += similarity
        return degree2 / 66 + 0.5 * degree3 / 220

    eigen, axes = eigh(anova(anchors))
    mapping = axes / np.sqrt(np.maximum(eigen, 1e-6))

    def embed(t):
        out = np.empty((len(t), len(anchors)))
        for i in range(0, len(t), 8192):
            out[i:i+8192] = anova(t[i:i+8192]) @ mapping
        return out

    blocks = exact_design(X, V)
    train = categorical_matrix(blocks)
    d = train.shape[1]
    D = embed(tr)
    coef = fit_logistic(train, y, 14*sparse.eye(d, format='csr'), D, dense_prior=6)
    del D, train
    return expit(coef[0] + categorical_matrix(blocks, True) @ coef[1:d+1] + embed(va) @ coef[d+1:])


def mixture(X, y, V, _):
    blocks = exact_design(X, V)
    train = categorical_matrix(blocks)
    coef = fit_logistic(train, y, 14*sparse.eye(train.shape[1], format='csr'))
    base = coef[0] + train @ coef[1:]
    del train
    base_valid = coef[0] + categorical_matrix(blocks, True) @ coef[1:]
    G, Gv = percentile(X, V, [
        'job_level', 'years_at_company', 'monthly_income', 'age', 'num_prior_companies',
        'training_hours', 'business_travel_days_per_year',
    ])
    onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    T = onehot.fit_transform(X[['department', 'work_mode']])
    Tv = onehot.transform(V[['department', 'work_mode']])
    G = np.column_stack([np.ones(len(G)), (G-0.5)*3.5, T])
    Gv = np.column_stack([np.ones(len(Gv)), (Gv-0.5)*3.5, Tv])
    H, Hv = percentile(X, V, CORE[:10])
    H, Hv = [np.column_stack([np.ones(len(h)), (h-0.5)*3.5]) for h in (H, Hv)]
    ng, nh = G.shape[1], H.shape[1]
    L2 = np.r_[np.full(ng, 30), np.full(nh, 60), np.full(nh, 60)]
    init = np.zeros(ng + 2*nh)
    init[1], init[ng], init[ng+nh] = 1.5, 0.25, -0.25
    init[ng+1], init[ng+nh+1] = 0.15, -0.15

    def parts(theta, gates, experts, prior):
        gt = expit(gates @ theta[:ng])
        pa = expit(prior + experts @ theta[ng:ng+nh])
        pb = expit(prior + experts @ theta[ng+nh:])
        return gt, pa, pb

    def objective(theta):
        gt, pa, pb = parts(theta, G, H, base)
        p = np.clip(gt*pa + (1-gt)*pb, 1e-12, 1-1e-12)
        d = (p-y)/(p*(1-p))
        grad_gate = G.T @ (d*gt*(1-gt)*(pa-pb))
        grad_a = H.T @ (d*gt*pa*(1-pa))
        grad_b = H.T @ (d*(1-gt)*pb*(1-pb))
        loss = -np.sum(y*np.log(p) + (1-y)*np.log1p(-p)) + 0.5 * ((L2*theta) @ theta)
        return loss, np.r_[grad_gate, grad_a, grad_b] + L2*theta

    result = minimize(objective, init, jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-11, 'gtol': 1e-3, 'maxiter': 150})
    print(f'  mixture: iterations={result.nit}, loss={result.fun:.7f}, {result.message}', flush=True)
    gt, pa, pb = parts(result.x, Gv, Hv, base_valid)
    return gt*pa + (1-gt)*pb


def spectral(X, y, V, test):
    import lightgbm as lgb

    unsupervised = pd.concat([X, test], ignore_index=True)
    blocks = []
    for name in X:
        s = unsupervised[name]
        if pd.api.types.is_numeric_dtype(s):
            cuts = np.unique(np.quantile(s, np.arange(1, 17)/17))
            def ids(values):
                return np.searchsorted(cuts, values, side='left').astype(np.int32)
            blocks.append((ids(s), ids(V[name]), len(cuts)+1, None))
        else:
            index = pd.Index(s.unique()).sort_values()
            blocks.append((index.get_indexer(s).astype(np.int32)+1,
                           index.get_indexer(V[name]).astype(np.int32)+1, len(index)+1, None))
    del unsupervised
    M = categorical_matrix(blocks)
    M.data = M.data.astype(np.float32)
    freq = np.asarray(M.sum(axis=0)).ravel().astype(np.float64) / M.shape[0]
    scale = 1/np.sqrt(np.maximum(freq, 0.002))
    cross = (M.T @ M).toarray().astype(np.float64) / M.shape[0] - np.outer(freq, freq)
    cross *= np.outer(scale, scale)
    start = 0
    for _, _, size, _ in blocks:
        cross[start:start+size, start:start+size] = 0
        start += size
    axes = eigh(cross, subset_by_index=(len(freq)-24, len(freq)-1))[1]
    directions = (scale[:,None] * axes).astype(np.float32)
    tr = M[:len(X)] @ directions
    del M, blocks
    va_blocks = []
    for name in X:
        s = pd.concat([X[name], test[name]], ignore_index=True)
        if pd.api.types.is_numeric_dtype(s):
            cuts = np.unique(np.quantile(s, np.arange(1, 17)/17))
            vi = np.searchsorted(cuts, V[name], side='left').astype(np.int32)
            va_blocks.append((None, vi, len(cuts)+1, None))
        else:
            index = pd.Index(s.unique()).sort_values()
            va_blocks.append((None, index.get_indexer(V[name]).astype(np.int32)+1, len(index)+1, None))
    va = categorical_matrix(va_blocks, True) @ directions
    exact = exact_design(X, V)
    train = categorical_matrix(exact)
    coef = fit_logistic(train, y, 14*sparse.eye(train.shape[1], format='csr'))
    base = coef[0] + train @ coef[1:]
    del train
    base_valid = coef[0] + categorical_matrix(exact, True) @ coef[1:]
    num = list(X.select_dtypes(include='number').columns)
    lgb_train = np.column_stack((X[num].to_numpy(dtype=np.float32), tr))
    lgb_valid = np.column_stack((V[num].to_numpy(dtype=np.float32), va))
    model = lgb.train(
        {'objective': 'binary', 'num_threads': 4, 'verbosity': -1,
         'learning_rate': 0.04, 'max_depth': 3, 'num_leaves': 8,
         'max_bin': 127, 'lambda_l2': 10, 'min_data_in_leaf': 250, 'seed': 42},
        lgb.Dataset(lgb_train, label=y, init_score=base, free_raw_data=True),
        num_boost_round=450,
    )
    with threadpool_limits(limits=4):
        return expit(base_valid + model.predict(lgb_valid, raw_score=True, num_threads=4))


PROBES = {
    'empirical_grid': empirical_grid,
    'copula': copula,
    'kernel': kernel,
    'mixture': mixture,
    'spectral': spectral,
}

