"""Convex sparse-group logistic objective, proximal map and dual certificate."""
import numpy as np
from scipy.special import expit, xlogy
from scipy.optimize import brentq


def balanced_weights(y):
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=2)
    if len(counts) != 2 or np.any(counts == 0):
        raise ValueError('Both binary classes are required.')
    return len(y) / (2.0 * counts[y])


def groups_from_sizes(sizes):
    ends = np.cumsum([0, *map(int, sizes)])
    if np.any(np.diff(ends) <= 0):
        raise ValueError('Group sizes must be positive.')
    return [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]


def soft(v, threshold):
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)


class SparseGroupLogistic:
    """f(theta)+g(w), theta=(w,b), disjoint exhaustive contiguous groups.

    f = sum_i c_i [log(1+exp(A_i theta))-y_i A_i theta], c_i=a_i/n.
    g = lambda1*||w||_1 + lambda2*sum_g sqrt(size_g)*||w_g||_2.
    The intercept is neither penalized nor included in a group.
    """
    def __init__(self, X, y, sizes, lam1, lam2, weights=None):
        X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or len(X) != len(self.y) or not np.isfinite(X).all():
            raise ValueError('Expected finite two-dimensional features and aligned labels.')
        if not np.array_equal(np.unique(self.y), [0., 1.]):
            raise ValueError('Expected both binary classes.')
        self.n, self.p = X.shape
        self.sizes = tuple(map(int, sizes))
        if sum(self.sizes) != self.p:
            raise ValueError('Group sizes must sum to feature dimension.')
        self.groups = groups_from_sizes(self.sizes)
        self.group_weights = np.sqrt(self.sizes)
        self.A = np.ascontiguousarray(np.column_stack((X, np.ones(self.n))))
        a = balanced_weights(self.y) if weights is None else np.asarray(weights, dtype=float)
        if a.shape != self.y.shape or not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError('Weights must be positive and aligned.')
        self.c = a / self.n
        self.set_regularization(lam1, lam2)
        # Global Hessian upper bound including the intercept (sigmoid curvature <= 1/4).
        self.H = (self.A.T @ (self.c[:, None] * self.A)) * 0.25
        self.L = max(float(np.linalg.eigvalsh(self.H)[-1]), 1e-12) * (1.0 + 1e-12)

    def set_regularization(self, lam1, lam2):
        if lam1 < 0 or lam2 < 0 or lam1 + lam2 <= 0:
            raise ValueError('Need nonnegative penalties and at least one positive penalty.')
        self.lam1, self.lam2 = float(lam1), float(lam2)

    def smooth(self, theta, gradient=False):
        z = self.A @ theta
        value = float(self.c @ (np.logaddexp(0., z) - self.y * z))
        if gradient:
            return value, self.A.T @ (self.c * (expit(z) - self.y))
        return value

    def penalty(self, theta):
        w = theta[:self.p]
        return float(self.lam1 * np.abs(w).sum() + self.lam2 * sum(
            a * np.linalg.norm(w[s]) for s, a in zip(self.groups, self.group_weights)))

    def value(self, theta):
        return self.smooth(theta) + self.penalty(theta)

    def value_grad(self, theta):
        f, grad = self.smooth(theta, gradient=True)
        return f + self.penalty(theta), grad

    def prox(self, v, metric):
        """Metric prox for positive block-scalar diagonal D; minimizes g+||u-v||_D^2/2."""
        v = np.asarray(v, dtype=float)
        d = np.broadcast_to(np.asarray(metric, dtype=float), v.shape)
        out = v.copy()
        for s, a in zip(self.groups, self.group_weights):
            # Solvers pass one scalar per group; arbitrary diagonal metrics are invalid.
            h = float(d[s.start])
            u = soft(v[s], self.lam1 / h)
            norm = np.linalg.norm(u)
            out[s] = max(0., 1. - self.lam2 * a / (h * norm)) * u if norm > 0 else 0.
        return out

    def residual(self, theta, grad=None):
        """Common Euclidean proximal-gradient mapping norm, zero iff KKT holds."""
        if grad is None:
            _, grad = self.smooth(theta, gradient=True)
        return float(self.L * np.linalg.norm(theta - self.prox(theta - grad / self.L, self.L)))

    def preconditioner(self):
        """Fixed block scalar metric with certified majorization H <= diag(D)."""
        d = np.empty(self.p + 1)
        floor = max(self.L * 1e-12, 1e-12)
        for s in self.groups:
            d[s] = max(float(np.linalg.eigvalsh(self.H[s, s])[-1]), floor)
        d[-1] = max(float(self.H[-1, -1]), floor)
        inv = 1. / np.sqrt(d)
        rho = max(1., float(np.linalg.eigvalsh(self.H * inv[:, None] * inv[None, :])[-1]))
        return d * rho * (1. + 1e-10)

    def lambda_max(self, alpha):
        """Smallest lambda for w=0, with lambda1=alpha*lambda, lambda2=(1-alpha)*lambda."""
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must lie in [0,1].')
        b = np.log((self.c @ self.y) / (self.c @ (1. - self.y)))
        zero = np.zeros(self.p + 1); zero[-1] = b
        _, grad = self.smooth(zero, gradient=True)
        return self._scale_bound(-grad[:-1], alpha)

    def _scale_bound(self, u, alpha):
        # Find lambda for ||soft(u_g,alpha*lambda)|| <= (1-alpha)*lambda*sqrt(dg).
        def feasible(lam):
            return all(np.linalg.norm(soft(u[s], alpha * lam)) <= (1-alpha)*lam*a
                       for s, a in zip(self.groups, self.group_weights))
        lo, hi = 0., max(np.linalg.norm(u), 1e-12)
        while not feasible(hi): hi *= 2.
        for _ in range(60):
            mid = (lo + hi) / 2.
            if feasible(mid): hi = mid
            else: lo = mid
        return hi

    def dual_certificate(self, theta):
        """Feasible Fenchel dual bound; balance intercept then scale dual variables.

        For q=c*(sigmoid(A theta)-y), sum(q)=0 after solving the intercept.
        Feasibility is ||soft(-X.T q,lambda1)||_2 <= lambda2*sqrt(dg) per group.
        Scaling q toward zero preserves its logistic domain and balance.
        """
        linear = self.A[:, :-1] @ theta[:-1]
        bound = float(np.max(np.abs(linear)) + 60.)
        b = brentq(lambda t: float(self.c @ (expit(linear + t) - self.y)), -bound, bound,
                   xtol=1e-13)
        q = self.c * (expit(linear + b) - self.y)
        u = -(self.A[:, :-1].T @ q)
        total = self.lam1 + self.lam2
        alpha = self.lam1 / total
        needed = self._scale_bound(u, alpha)
        gamma = min(1., total / max(needed, 1e-300)) * (1. - 1e-12)
        q *= gamma
        r = np.clip(self.y + q / self.c, 0., 1.)
        lower = -float(self.c @ (xlogy(r, r) + xlogy(1.-r, 1.-r)))
        violation = max(float(np.linalg.norm(soft((-self.A[:, :-1].T @ q)[s], self.lam1)) - self.lam2*a)
                        for s, a in zip(self.groups, self.group_weights))
        if abs(q.sum()) > 1e-10 or violation > 1e-10:
            raise RuntimeError('Dual feasibility check failed.')
        return {'dual_lower': lower, 'primal_dual_gap': self.value(theta)-lower,
                'dual_balance_error': abs(float(q.sum())), 'dual_group_violation': max(0., violation)}
