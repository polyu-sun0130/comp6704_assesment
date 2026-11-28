"""Deterministic full-batch solvers. Every solver optimizes the same objective."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.optimize import minimize

METHODS = ('PGM', 'FISTA', 'Restart-FISTA', 'BP-FISTA-no-restart', 'BP-FISTA', 'ADMM')

@dataclass
class Solution:
    method: str
    theta: np.ndarray
    history: list
    converged: bool
    restarts: int = 0
    inner_iterations: int = 0
    setup_seconds: float = 0.


def solve(problem, method, tol=1e-6, max_iter=1500):
    if method not in METHODS: raise ValueError(method)
    if tol <= 0 or max_iter < 1: raise ValueError('Invalid stopping settings')
    started = perf_counter()
    x = np.zeros(problem.p + 1)
    obj, grad = problem.value_grad(x)
    r0 = max(problem.residual(x, grad), 1e-15)
    history = []
    def log(k, val, g, candidate, **extra):
        r = problem.residual(candidate, g) / r0
        history.append(dict(iteration=k, seconds=perf_counter()-started, objective=float(val),
                            relative_kkt=float(r), **extra))
        if not np.isfinite(val) or not np.isfinite(r): raise FloatingPointError(method)
        return r <= tol
    log(0, obj, grad, x)
    if history[-1]['relative_kkt'] <= tol:
        return Solution(method, x, history, True)
    if method == 'ADMM':
        # x=(w,b), z=w copy. Smooth x subproblem via warm-started L-BFGS.
        z = x[:-1].copy(); u = z.copy()
        rho = max(float(np.median(np.diag(problem.H)[:-1])), 1e-5)
        rho_min, rho_max = rho * 1e-5, rho * 1e5
        setup = perf_counter()-started
        inner = 0
        converged = False
        for k in range(1, max_iter+1):
            def fun(q):
                val, g = problem.smooth(q, gradient=True)
                e = q[:-1]-z+u
                g[:-1] += rho*e
                return val+0.5*rho*(e@e), g
            fit = minimize(fun, x, jac=True, method='L-BFGS-B',
                           options={'maxiter':100, 'ftol':1e-14, 'gtol':1e-10, 'maxls':35})
            if not np.isfinite(fit.x).all(): raise FloatingPointError('ADMM subproblem')
            x = fit.x; inner += int(fit.nit)
            oldz = z.copy()
            z = problem.prox(np.r_[x[:-1]+u, x[-1]], rho)[:-1]
            u += x[:-1]-z
            primal = float(np.linalg.norm(x[:-1]-z)); dual = float(rho*np.linalg.norm(z-oldz))
            candidate = np.r_[z, x[-1]]  # feasible original-model candidate
            val, g = problem.value_grad(candidate)
            converged = log(k, val, g, candidate, primal_residual=primal, dual_residual=dual,
                            rho=float(rho), inner_iterations=int(fit.nit), inner_success=bool(fit.success))
            if converged: break
            if k % 10 == 0:  # residual balancing, rescale scaled dual
                newrho = rho
                if primal > 10.*dual: newrho = min(2.*rho, rho_max)
                elif dual > 10.*primal: newrho = max(rho/2., rho_min)
                if newrho != rho:
                    u *= rho/newrho; rho = newrho
        return Solution(method, candidate, history, converged, inner_iterations=inner, setup_seconds=setup)

    D = problem.preconditioner() if method.startswith('BP-') else problem.L
    momentum = method != 'PGM'
    restart = method in ('Restart-FISTA', 'BP-FISTA')
    v = x.copy(); t = 1.; restarts = 0
    setup = perf_counter()-started
    converged = False
    for k in range(1, max_iter+1):
        # PGM / FISTA in transformed coordinates D^(1/2) theta.
        _, gv = problem.smooth(v, gradient=True)
        new = problem.prox(v-gv/D, D)
        value, gnew = problem.value_grad(new)
        if restart and value > obj + 1e-13 * max(1., abs(obj)):
            # Function restart with recomputation, not simply discarding momentum next step.
            t = 1.; restarts += 1
            new = problem.prox(x-grad/D, D)
            value, gnew = problem.value_grad(new)
        converged = log(k, value, gnew, new, restarts=restarts)
        if momentum:
            tn = (1.+np.sqrt(1.+4.*t*t))/2.
            v = new+(t-1.)/tn*(new-x); t = tn
        else:
            v = new
        x, obj, grad = new, value, gnew
        if converged: break
    return Solution(method, x, history, converged, restarts=restarts, setup_seconds=setup)
