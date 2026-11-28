import numpy as np
if __package__:
    from .pure_pinn_common_v1 import physical_system, vector, indices
else:
    from pure_pinn_common_v1 import physical_system, vector, indices


def assess_phase(matrix, rhs, damage, lower, *, history=None, previous_history=None,
                 fixed=(), fixed_values=()):
    A,b = physical_system(matrix,rhs); n=len(b)
    lo=vector(lower,n,'lower'); d=np.asarray(damage,dtype=np.float64)
    if np.any(lo<0) or np.any(lo>1):
        raise ValueError('invalid parent damage')
    if d.shape!=(n,):
        raise ValueError('invalid damage shape')
    if not np.isfinite(d).all():
        return dict(passed=False, reason='NONFINITE_CANDIDATE')
    if np.any(d<lo) or np.any(d>1):
        return dict(passed=False, reason='BOUNDS_OR_IRREVERSIBILITY')
    ids=indices(fixed,n); values=vector(fixed_values,len(ids),'boundary values')
    if np.any(d[ids]!=values):
        return dict(passed=False,reason='HARD_BOUNDARY')
    if (history is None)!=(previous_history is None):
        raise ValueError('both history fields required together')
    if history is not None:
        old=np.asarray(previous_history,dtype=float); h=np.asarray(history,dtype=float)
        if old.shape!=h.shape or not np.isfinite(old).all() or not np.isfinite(h).all() or np.any(old<0) or np.any(h<old):
            return dict(passed=False,reason='HISTORY_MONOTONICITY')
    Ad=A@d; gradient=Ad-b; projected=gradient.copy()


    active=((d==lo)&(gradient>=0))|((d==1)&(gradient<=0))|(lo==1)
    projected[active]=0.; projected[ids]=0.
    norm=lambda x:float(np.max(np.abs(x),initial=0.))
    Sd=float(np.max(np.asarray(abs(A).sum(axis=1)),initial=0.))+norm(b)
    limit=1e-12*Sd+1e-3*max(norm(Ad),norm(b)); residual=norm(projected)
    finite=bool(np.isfinite([Sd,limit,residual]).all())
    return dict(passed=bool(finite and residual<=limit),reason='CANDIDATE_PHYSICAL_RESIDUAL',
                projected_residual_inf=residual,limit=limit,absolute_scale=Sd,
                active_count=int(active.sum()),finite=finite)
