import numpy as np
from scipy.sparse import csr_matrix


def vector(value, size, name):
    out = np.asarray(value, dtype=np.float64)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(name + ' must be a finite vector')
    return out


def indices(value, size):
    raw = np.asarray(value)
    if raw.size == 0:
        return np.empty(0, dtype=np.int64)
    if raw.ndim != 1 or raw.dtype.kind not in 'iu' or np.any(raw < 0) or np.any(raw >= size):
        raise ValueError('invalid indices')
    if np.unique(raw).size != raw.size:
        raise ValueError('duplicate indices')
    return raw.astype(np.int64)


def physical_system(matrix, rhs):
    A = csr_matrix(matrix, dtype=np.float64, copy=True)
    A.sum_duplicates(); A.eliminate_zeros()
    if A.shape[0] != A.shape[1] or not np.isfinite(A.data).all():
        raise ValueError('invalid physical matrix')
    return A, vector(rhs, A.shape[0], 'rhs')


def residual_metrics(matrix, rhs, field, *, u_char, tau, fixed=()):
    if tau is None or not np.isfinite(tau) or tau < 0:
        raise ValueError('tau must be calibrated and finite')
    if not np.isfinite(u_char) or u_char <= 0:
        raise ValueError('physical length must be positive')
    A, b = physical_system(matrix, rhs)
    u = vector(field, len(b), 'field')
    free = np.ones(len(b), dtype=bool); free[indices(fixed, len(b))] = False
    Af = A[free][:,free]; r = (A @ u-b)[free]; bf=b[free]
    if Af.nnz == 0 and np.all(r == 0) and np.all(bf == 0):
        return dict(R=0., F=0., R_char=0., scale=0., res_rel=0., passed=True, status='ZERO_EQUILIBRIUM')
    diag = Af.diagonal()
    if np.any(diag <= 0):
        raise ValueError('nonpositive physical diagonal')
    w = 1/np.sqrt(diag)
    R=float(np.linalg.norm(w*r)); F=float(np.linalg.norm(w*bf))
    Rchar=float(np.linalg.norm(Af.multiply(w[:,None]).data)*u_char)
    scale=max(F,1e-14*Rchar); limit=1e-12*Rchar+tau*scale
    if not np.isfinite([R,F,Rchar,scale,limit]).all():
        raise ValueError('nonfinite residual scale')
    valid = scale > 0 or R == 0
    return dict(R=R,F=F,R_char=Rchar,scale=scale,res_rel=R/scale if scale else 0.,
                limit=limit,passed=bool(valid and R<=limit),status='FINITE' if valid else 'SCALE_INVALID_FAIL')
