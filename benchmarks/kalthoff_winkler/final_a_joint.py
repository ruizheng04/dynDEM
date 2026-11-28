"""Final-operator joint Ritz projection; numerical kernel from the KW source."""
import hashlib
import numpy as np
from pure_rank_v1 import reduce_physical_basis,bounded_gram
from mainline_h_pure_subspace_solver_v2 import _factor,_solve

def digest(a):
 a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());v=memoryview(a).cast('B')
 for j in range(0,len(v),8*1024**2):h.update(v[j:j+8*1024**2])
 return h.hexdigest()


def joint_final_ritz(A,rhs,anchor,B,delta,fixed,*,basis_owner=None):
 if basis_owner is not None:
  if B is not None or len(basis_owner)!=1:raise ValueError("BASIS_OWNERSHIP_CONTRACT")
  B=basis_owner.pop()
 d=np.asarray(delta,dtype=np.float64);a=np.asarray(anchor,dtype=np.float64)
 if d.shape!=a.shape or np.any(d[fixed]!=0) or np.any(B[fixed]!=0) or not np.isfinite(d).all():raise ValueError('ACTUAL_INCREMENT_BOUNDARY_OR_FINITE_FAILURE')
 combined=np.empty((B.shape[0],B.shape[1]+1),dtype=np.float64);combined[:,:-1]=B;combined[:,-1]=d
 del B  # Caller transferred ownership only when next round rebuilds raw features.
 Q,rank=reduce_physical_basis(A,combined,physical_spd_verified=True);del combined
 G,L=_factor(bounded_gram(A,Q,32));c=_solve(L,Q.T@(rhs-A@a));x=a+Q@c;r=A@x-rhs
 norm2=float(d@(A@d));e=d-Q@(Q.T@(A@d));projection=0. if norm2==0 else float(np.sqrt(max(0,e@(A@e))/norm2))
 change=x-a;objective=float((A@a-rhs)@change+.5*change@(A@change))
 if not np.isfinite(x).all() or np.any(x[fixed]!=0):raise ValueError('FINAL_JOINT_FIELD_FAILURE')
 cert=dict(method='FINAL_A_JOINT_B_AND_EXACT_TRAINED_DELTA',rank=rank,delta_nn_sha256=digest(d),delta_nn_A_energy=norm2,delta_nn_projection_A_relative_error=projection,delta_nn_residual_power=float(d@r),retained_residual_norm=float(np.linalg.norm(Q.T@r)),physical_objective_change_from_anchor=objective,direct_used_for_correction=False)
 return x,Q,cert

