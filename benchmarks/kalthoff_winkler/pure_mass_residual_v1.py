"""V19.3 section 4.2: physical residual weighted by consistent mass diagonal."""
import numpy as np
from pure_pinn_common_v1 import physical_system,vector,indices

def residual_metrics(matrix, rhs, field, *, mass_diagonal, u_char, tau, fixed=()):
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
    diag=vector(mass_diagonal,len(b),'mass diagonal')[free]
    if np.any(diag <= 0):
        raise ValueError('nonpositive mass diagonal')
    w = 1/np.sqrt(diag)
    R=float(np.linalg.norm(w*r)); F=float(np.linalg.norm(w*bf))
    Rchar=float(np.linalg.norm(Af.multiply(w[:,None]).data)*u_char)
    scale=max(F,1e-14*Rchar); limit=1e-12*Rchar+tau*scale
    if not np.isfinite([R,F,Rchar,scale,limit]).all():
        raise ValueError('nonfinite residual scale')
    valid = scale > 0 or R == 0
    return dict(R=R,F=F,R_char=Rchar,scale=scale,res_rel=R/scale if scale else 0.,
                limit=limit,passed=bool(valid and R<=limit),status='FINITE' if valid else 'SCALE_INVALID_FAIL')
