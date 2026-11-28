"""Registered numerical A-rank reduction for an independently SPD physical operator."""
import numpy as np
from commit_allocation_guard import require_commit


def fail(reason, *args, **kwargs):
    raise ValueError(reason)
from pure_runtime_guards_v1 import registered_solve


def bounded_gram(matrix,basis,block_columns=32):
    """Same sparse operator and column dot products, bounded temporary A@B."""
    require_commit('gram_new_G_and_AB_column_block',8*(basis.shape[1]**2+basis.shape[0]*min(block_columns,basis.shape[1])),dict(new_reduced_G=8*basis.shape[1]**2,new_AB_block=8*basis.shape[0]*min(block_columns,basis.shape[1])))
    G=np.empty((basis.shape[1],basis.shape[1]),dtype=np.float64)
    for j in range(0,basis.shape[1],block_columns):
        G[:,j:j+block_columns]=basis.T@(matrix@basis[:,j:j+block_columns])
    return G


def reduce_physical_basis(matrix,basis,*,physical_spd_verified=False,cutoff=1e-12):
    if not physical_spd_verified or cutoff!=1e-12:
        raise ValueError('SPD construction proof and registered cutoff required')
    B=np.asarray(basis,dtype=np.float64)
    if B.ndim==2:require_commit('rank_validation_boolean',B.size,dict(new_isfinite_boolean=B.size))
    if B.ndim!=2 or not 0<B.shape[1]<B.shape[0] or not np.isfinite(B).all():
        fail('INVALID_OR_NONFINITE_BASIS',matrix,B)
    AB=None; G=bounded_gram(matrix,B); scale=float(np.linalg.norm(G))
    defect=float(np.linalg.norm(G-G.T))
    if not np.isfinite(G).all():fail('NONFINITE_GRAM',matrix,B,AB,G)
    if defect>1e-12*scale:fail('ASYMMETRIC_GRAM',matrix,B,AB,G)
    values,vectors=np.linalg.eigh(.5*(G+G.T)); peak=float(np.max(values,initial=0.))
    if values[0]<-1e-12*max(peak,0.): raise ValueError('INDEFINITE_NOT_REDUNDANCY')
    if peak<=0: raise ValueError('ZERO_BASIS_ENERGY')
    keep=values>cutoff*peak
    if not np.any(keep): raise ValueError('ZERO_RETAINED_RANK')
    # Reapply the physical operator to discarded combinations, independently
    # of the Gram eigenvalues, to confirm numerical energy redundancy.
    discarded_max=0.
    for start in range(0,int((~keep).sum()),32):
        V=vectors[:,~keep][:,start:start+32]; D=B@V
        measured=np.sum(D*(matrix@D),axis=0)
        discarded_max=max(discarded_max,float(np.max(measured,initial=0.)))
    if discarded_max>cutoff*peak*(1+1e-3)+32*np.finfo(float).eps*scale:
        raise ValueError('DISCARDED_DIRECTIONS_NOT_NUMERICALLY_REDUNDANT')
    require_commit('new_retained_Q',8*B.shape[0]*int(keep.sum()),dict(new_Q=8*B.shape[0]*int(keep.sum())))
    Q=B@(vectors[:,keep]/np.sqrt(values[keep])[None,:])
    raw=bounded_gram(matrix,Q)
    if np.linalg.norm(raw-raw.T)>1e-12*np.linalg.norm(raw):fail('ASYMMETRIC_RETAINED_GRAM',matrix,B,AB,G,retained_gram=raw)
    L=np.linalg.cholesky(.5*(raw+raw.T))
    transform=registered_solve(L.T,np.eye(L.shape[0]))
    # Rows are independent: avoid simultaneously owning two full-size Q arrays.
    require_commit('Q_right_multiply_row_block',8*min(4096,Q.shape[0])*Q.shape[1],dict(new_Q_row_block=8*min(4096,Q.shape[0])*Q.shape[1]))
    for row_start in range(0,Q.shape[0],4096):
        Q[row_start:row_start+4096]=Q[row_start:row_start+4096]@transform
    defect_after=float(np.linalg.norm(bounded_gram(matrix,Q)-np.eye(Q.shape[1])))
    if defect_after>1e-9*max(1,np.sqrt(Q.shape[1])): raise ValueError('ILL_CONDITIONED_RETAINED_SPACE')
    return Q,dict(raw_columns=B.shape[1],retained=Q.shape[1],discarded=int((~keep).sum()),
                  classification='NUMERICAL_A_REDUNDANCY' if np.any(~keep) else 'FULL_RANK',
                  pre_symmetry_defect=defect/scale,relative_cutoff=cutoff,
                  maximum_discarded_energy=discarded_max,peak_gram_eigenvalue=peak,
                  orthogonality_defect=defect_after)
