"""Controlled synthetic designs and the small public sklearn diagnostic benchmark."""
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


def synthetic(n, p, kappa, seed, mode='between'):
    """Population covariance has prescribed condition number, not necessarily empirical Hessian.

    between: different block scales, mild within-block spectrum (identity here).
    within: identical block scales with ill-conditioned rotated covariance inside blocks.
    Both use six nonoverlapping feature groups, a sparse logistic ground truth,
    and class labels sampled from the logistic model.
    """
    rng = np.random.default_rng(seed)
    if p < 6 or kappa < 1: raise ValueError('p>=6 and kappa>=1 required')
    sizes = [len(a) for a in np.array_split(np.arange(p), 6)]
    X = np.empty((n, p)); beta = np.zeros(p); start = 0
    scales = np.geomspace(1., 1./kappa, len(sizes))
    for j, size in enumerate(sizes):
        sl = slice(start, start+size); Z = rng.normal(size=(n, size))
        if mode == 'between':
            X[:, sl] = Z * np.sqrt(scales[j])
        elif mode == 'within':
            Q, _ = np.linalg.qr(rng.normal(size=(size, size)))
            X[:, sl] = (Z * np.sqrt(np.geomspace(1., 1./kappa, size))) @ Q.T
        else: raise ValueError(mode)
        # Three active blocks, several active coefficients in each.
        if j in (0, 2, 4):
            active = rng.choice(size, size=max(1, size//3), replace=False)
            beta[start+active] = rng.choice([-1.,1.], len(active)) / np.sqrt(scales[j] if mode=='between' else 1.)
        start += size
    logits = X@beta
    logits = 2.*logits / max(np.std(logits), 1e-12) - 0.4
    y = rng.binomial(1, expit(logits))
    return X, y, sizes


def real_diagnostic(seed=123):
    """Real, non-wearable benchmark. Malignant is the positive class."""
    data = load_breast_cancer()
    X, y = data.data, 1-data.target
    for fold, (dev, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X,y), 1):
        train, val = train_test_split(dev, test_size=.2, random_state=seed+fold, stratify=y[dev])
        scaler = StandardScaler().fit(X[train])
        yield fold, scaler.transform(X[train]), y[train], scaler.transform(X[val]), y[val], scaler.transform(X[test]), y[test], [10,10,10]
