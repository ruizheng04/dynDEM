"""V19.3 Ritz / tip-residual coefficient solves in a reduced trial space.

This is a numerical kernel, not a qualified neural runtime. Its caller must
audit basis provenance and enforce coupled acceptance and calibrated gates.
"""
import numpy as np
from commit_allocation_guard import require_commit
if __package__:
    from .pure_pinn_common_v1 import physical_system, vector, indices
    from .pure_runtime_guards_v1 import registered_solve
else:
    from pure_pinn_common_v1 import physical_system, vector, indices
    from pure_runtime_guards_v1 import registered_solve


class ReducedSystemError(ValueError):
    pass


def _factor(G):
    scale=float(np.linalg.norm(G))
    if np.linalg.norm(G-G.T)>1e-12*scale:
        raise ReducedSystemError('ASYMMETRIC_REDUCED_OPERATOR')
    G=.5*(G+G.T)
    eig=np.linalg.eigvalsh(G); maximum=float(np.max(np.abs(eig),initial=0.))
    if np.min(eig)<-1e-12*maximum:
        raise ReducedSystemError('INDEFINITE_REDUCED_OPERATOR')
    if maximum==0 or np.min(eig)<=1e-12*maximum:
        # Refuse rather than silently discard columns. Caller must prove
        # redundancy independently before registering any rank reduction.
        raise ReducedSystemError('REDUNDANT_OR_ILL_CONDITIONED_REDUCED_OPERATOR')
    try:
        return G,np.linalg.cholesky(G)
    except np.linalg.LinAlgError as exc:
        raise ReducedSystemError('CHOLESKY_FAILED') from exc


def _solve(L,rhs):
    return registered_solve(L.T,registered_solve(L,rhs))


def solve_subspace(matrix,rhs,anchor,basis,*,fixed=(),tip=(),mu=0.,u_char=.0025,mass_diagonal=None):
    A,b=physical_system(matrix,rhs); n=len(b)
    a=vector(anchor,n,'anchor'); B=np.asarray(basis,dtype=np.float64)
    ids=indices(fixed,n); tip_ids=indices(tip,n)
    if B.ndim!=2 or B.shape[0]!=n or not 0<B.shape[1]<n-len(ids) or not np.isfinite(B).all():
        raise ValueError('finite strictly reduced basis required')
    if np.any(B[ids]!=0) or np.any(a[ids]!=0):
        raise ValueError('hard boundary violated (homogeneous lifting required)')
    if not np.isfinite(mu) or mu<0 or not np.isfinite(u_char) or u_char<=0:
        raise ValueError('invalid physical scale or mu')
    free=np.ones(n,dtype=bool); free[ids]=False
    Af=A[free][:,free]
    if mu==0.:
        from pure_rank_v1 import bounded_gram
        AB=None;G,L=_factor(bounded_gram(A,B,32))
    else:
        require_commit('solve_subspace_new_full_AB',8*B.size,dict(new_full_AB=8*B.size,input_B_Q_already_committed=True))
        AB=A@B;G,L=_factor(B.T@AB)
    g=B.T@(b-A@a)
    c0=_solve(L,g); c=c0.copy(); Es=float(.5*g@c0)
    energy_a=float(.5*a@(A@a)-b@a)
    Echar=max(abs(energy_a),abs(.5*a@(A@a)),abs(b@a),.5*np.linalg.norm(Af.data)*u_char*u_char)
    reason='ROUTE0'; Qs=None; fallback=False
    if mu>0:
        if not len(tip_ids) or np.intersect1d(tip_ids,ids).size:
            raise ValueError('nonempty free tip region required')
        free=np.ones(n,dtype=bool); free[ids]=False
        if mass_diagonal is None: raise ValueError('explicit consistent mass diagonal required for R')
        diag=vector(mass_diagonal,n,'mass diagonal')
        if np.any(diag[free]<=0):
            raise ValueError('nonpositive mass diagonal')
        r=b-A@a; global_scale=float(np.linalg.norm(r[free]/np.sqrt(diag[free])))
        q=r[tip_ids]/np.sqrt(diag[tip_ids]); C=AB[tip_ids]/np.sqrt(diag[tip_ids,None])
        local_scale=float(np.linalg.norm(q)); fallback=local_scale<1e-14*global_scale
        Qs=global_scale if fallback else local_scale
        if not np.isfinite([global_scale,Qs,Es,Echar]).all():
            raise ValueError('nonfinite R scale')
        if global_scale==0:
            reason='ROUTE0_BALANCED'
        elif Es<=1e-12*Echar:
            reason='ROUTE0_UNRESOLVABLE_GAIN'
        elif Qs<=0:
            raise ValueError('invalid R scale')
        else:
            _,LR=_factor(G/Es+mu*(C/Qs).T@(C/Qs))
            c=_solve(LR,g/Es+mu*(C/Qs).T@(q/Qs)); reason='ROUTE_R'
            if float(.5*c@G@c-g@c)>1e-12*Echar:
                c=c0.copy(); reason='ROUTE0_ENERGY_FALLBACK'
    field=a+B@c; drop=float(g@c-.5*c@G@c)
    if not np.isfinite(field).all() or not np.isfinite(drop):
        raise ValueError('nonfinite candidate')
    if drop < -1e-12*Echar:
        raise ReducedSystemError('ENERGY_INCREASE')
    return dict(field=field,coefficients=c,G=G,g=g,E_s=Es,Q_s=Qs,E_char=Echar,
                energy_drop=drop,reason=reason,tip_scale_used_global=fallback,
                coupled_acceptance_evaluated=False)
