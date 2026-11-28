# -*- coding: utf-8 -*-

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def _direct_solve(A_ff, rhs):
    return splu(A_ff.tocsc()).solve(np.asarray(rhs, dtype=np.float64))


def kkt_report(A, b, x, lower, upper=1.0, tol=1e-8):
    x = np.asarray(x, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.full_like(lower, float(upper)) if np.isscalar(upper) else np.asarray(upper, dtype=np.float64)
    g = A @ x - b
    eps = 1e-12
    fixed = lower >= upper - eps
    free = (x > lower + eps) & (x < upper - eps)
    at_lo = (x <= lower + eps) & ~fixed
    at_hi = (x >= upper - eps) & ~fixed
    stationarity = float(np.max(np.abs(g[free]), initial=0.0))
    viol_lo = float(np.max(np.maximum(-g[at_lo], 0.0), initial=0.0))
    viol_hi = float(np.max(np.maximum(g[at_hi], 0.0), initial=0.0))
    feas = float(max(np.max(lower - x, initial=0.0), np.max(x - upper, initial=0.0)))
    passed = bool(stationarity <= tol and viol_lo <= tol and viol_hi <= tol and feas <= tol)
    return {"passed": passed, "stationarity_inf": stationarity, "lower_violation": viol_lo,
            "upper_violation": viol_hi, "feasibility_violation": feas,
            "free": int(free.sum()), "at_lower": int(at_lo.sum()), "at_upper": int(at_hi.sum()),
            "fixed_interval": int(fixed.sum())}


def solve_box(A, b, lower, upper=1.0, tol=1e-8, max_rounds=300, eps=1e-13):
    A = A.tocsr() if sp.issparse(A) else sp.csr_matrix(A)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    lo = np.clip(np.asarray(lower, dtype=np.float64).reshape(-1), 0.0, float(upper))
    hi = np.full_like(lo, float(upper))
    fixed_iv = lo >= hi - eps

    try:
        x = np.clip(_direct_solve(A, b), lo, hi)
    except Exception:
        x = lo.copy()
    active_lo = (x <= lo + eps) & ~fixed_iv
    active_hi = (x >= hi - eps) & ~fixed_iv
    x[active_lo] = lo[active_lo]
    x[active_hi] = hi[active_hi]

    for _ in range(max_rounds):
        free = ~(active_lo | active_hi | fixed_iv)
        if free.any():
            idx = np.flatnonzero(free)
            fixed_idx = np.flatnonzero(active_lo | active_hi | fixed_iv)
            rhs = b[idx] - (A[idx][:, fixed_idx] @ x[fixed_idx] if fixed_idx.size else 0.0)
            xf = _direct_solve(A[idx][:, idx], rhs)
            new_lo = xf <= lo[idx]
            new_hi = xf >= hi[idx]
            xf = np.clip(xf, lo[idx], hi[idx])
            x[idx] = xf
            active_lo[idx[new_lo]] = True
            active_hi[idx[new_hi]] = True

        g = A @ x - b
        rel_lo = active_lo & (g < -tol)
        rel_hi = active_hi & (g > tol)
        changed = bool(rel_lo.any() or rel_hi.any())
        active_lo &= ~rel_lo
        active_hi &= ~rel_hi
        if not changed:
            break

    rep = kkt_report(A, b, x, lo, hi, tol=tol)
    return x, rep


def solve_box_strict(A, b, lower, upper=1.0, tol=1e-8, max_rounds=300):
    x, rep = solve_box(A, b, lower, upper, tol=tol, max_rounds=max_rounds)
    if not rep["passed"]:
        raise AssertionError("PHASE_KKT_FAILED:" + str(rep))
    return x, rep
