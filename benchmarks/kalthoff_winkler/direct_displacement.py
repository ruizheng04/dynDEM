"""Sparse finite-element displacement solve with homogeneous lifting."""
import numpy as np
from scipy.sparse.linalg import spsolve

def direct_solve(A, rhs, fixed):
    result = np.zeros_like(rhs)
    free = np.setdiff1d(np.arange(len(rhs)), fixed)
    result[free] = spsolve(A[free][:, free], rhs[free])
    return result

