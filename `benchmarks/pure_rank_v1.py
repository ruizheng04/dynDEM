import numpy as np
from pure_runtime_guards_v1 import registered_solve


def reduce_physical_basis(matrix,basis,*,physical_spd_verified=False,cutoff=1e-12):
    if not physical_spd_verified or cutoff!=1e-12:
        raise ValueError('SPD construction proof and registered cutoff required')
    B=np.asarray(basis,dtype=np.float64)
    if B.ndim!=2 or not 0<B.shape[1]<B.shape[0] or not np.isfinite(B).all():
        raise ValueError('invalid reduced basis')
    AB=matrix@B; G=B.T@AB; scale=float(np.linalg.norm(G))
    defect=float(np.linalg.norm(G-G.T))
    if not np.isfinite(G).all() or defect>1e-12*scale: raise ValueError('ASYMMETRIC_OR_NONFINITE_GRAM')
    values,vectors=np.linalg.eigh(.5*(G+G.T)); peak=float(np.max(values,initial=0.))
    if values[0]<-1e-12*max(peak,0.): raise ValueError('INDEFINITE_NOT_REDUNDANCY')
    if peak<=0: raise ValueError('ZERO_BASIS_ENERGY')
    keep=values>cutoff*peak
    if not np.any(keep): raise ValueError('ZERO_RETAINED_RANK')


    discarded_max=0.
    for start in range(0,int((~keep).sum()),32):
        V=vectors[:,~keep][:,start:start+32]; D=B@V
        measured=np.sum(D*(matrix@D),axis=0)
        discarded_max=max(discarded_max,float(np.max(measured,initial=0.)))
    if discarded_max>cutoff*peak*(1+1e-3)+32*np.finfo(float).eps*scale:
        raise ValueError('DISCARDED_DIRECTIONS_NOT_NUMERICALLY_REDUNDANT')
    Q=B@(vectors[:,keep]/np.sqrt(values[keep])[None,:])
    raw=Q.T@(matrix@Q)
    if np.linalg.norm(raw-raw.T)>1e-12*np.linalg.norm(raw): raise ValueError('ASYMMETRIC_RETAINED_GRAM')
    L=np.linalg.cholesky(.5*(raw+raw.T))
    Q=Q@registered_solve(L.T,np.eye(L.shape[0]))
    defect_after=float(np.linalg.norm(Q.T@(matrix@Q)-np.eye(Q.shape[1])))
    if defect_after>1e-9*max(1,np.sqrt(Q.shape[1])): raise ValueError('ILL_CONDITIONED_RETAINED_SPACE')
    return Q,dict(raw_columns=B.shape[1],retained=Q.shape[1],discarded=int((~keep).sum()),
                  classification='NUMERICAL_A_REDUNDANCY' if np.any(~keep) else 'FULL_RANK',
                  pre_symmetry_defect=defect/scale,relative_cutoff=cutoff,
                  maximum_discarded_energy=discarded_max,peak_gram_eigenvalue=peak,
                  orthogonality_defect=defect_after)
