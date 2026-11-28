import inspect,tempfile,weakref
from pathlib import Path
import numpy as np
import pure_rank_v1 as oldrank
import mainline_h_pure_subspace_solver_v2 as oldsolve

SCRATCH=Path(__file__).resolve().parents[2]/'outputs/sent_memory_block_v1/SCRATCH'
COLUMN_BLOCK=32
ROW_BLOCK=2048

def _release(mapping,path):
 mapping.close()
 Path(path).unlink(missing_ok=True)

def mapped(shape):
 SCRATCH.mkdir(parents=True,exist_ok=True)
 f=tempfile.NamedTemporaryFile(prefix='owned_basis_',suffix='.bin',dir=SCRATCH,delete=False);path=f.name;f.close()
 q=np.memmap(path,dtype=np.float64,mode='w+',shape=shape,order='C')
 weakref.finalize(q,_release,q._mmap,path)
 return q

def finite_basis(B):
 return all(np.isfinite(B[i:i+ROW_BLOCK]).all() for i in range(0,len(B),ROW_BLOCK))

def gram(A,B):

 G=np.empty((B.shape[1],B.shape[1]),dtype=np.float64)
 for j in range(0,B.shape[1],COLUMN_BLOCK):
  AQ=A@B[:,j:j+COLUMN_BLOCK]
  G[:,j:j+COLUMN_BLOCK]=B.T@AQ
  del AQ
 return G

def right_product(B,T):
 Q=mapped((len(B),T.shape[1]))
 for i in range(0,len(B),ROW_BLOCK):Q[i:i+ROW_BLOCK]=B[i:i+ROW_BLOCK]@T
 return Q

def inplace_right(Q,T):
 for i in range(0,len(Q),ROW_BLOCK):
  block=Q[i:i+ROW_BLOCK]@T
  Q[i:i+ROW_BLOCK]=block
 return Q

rank_src=inspect.getsource(oldrank.reduce_physical_basis)
rank_src=rank_src.replace('not np.isfinite(B).all()','not finite_basis(B)')
rank_src=rank_src.replace('AB=matrix@B; G=B.T@AB;','G=gram(matrix,B);')
rank_src=rank_src.replace('Q=B@(vectors[:,keep]/np.sqrt(values[keep])[None,:])','Q=right_product(B,vectors[:,keep]/np.sqrt(values[keep])[None,:])')
rank_src=rank_src.replace('raw=Q.T@(matrix@Q)','raw=gram(matrix,Q)')
rank_src=rank_src.replace('Q=Q@registered_solve(L.T,np.eye(L.shape[0]))','Q=inplace_right(Q,registered_solve(L.T,np.eye(L.shape[0])))')
rank_src=rank_src.replace('Q.T@(matrix@Q)-np.eye(Q.shape[1])','gram(matrix,Q)-np.eye(Q.shape[1])')
assert 'matrix@Q' not in rank_src and 'AB=matrix@B' not in rank_src
rn=dict(oldrank.__dict__,gram=gram,right_product=right_product,inplace_right=inplace_right,finite_basis=finite_basis)
exec(compile(rank_src,__file__+'::same_rank_bounded_products','exec'),rn)
reduce_physical_basis=rn['reduce_physical_basis']

solve_src=inspect.getsource(oldsolve.solve_subspace)
solve_src=solve_src.replace('not np.isfinite(B).all()','not finite_basis(B)')
solve_src=solve_src.replace('AB=A@B; G,L=_factor(B.T@AB);','AB=None; G,L=_factor(gram(A,B));')
solve_src=solve_src.replace('A,b=physical_system(matrix,rhs); n=len(b)',"if mu!=0.:raise ValueError('BOUNDED_MEMORY_ADAPTER_ONLY_REGISTERED_MU_ZERO')\n    A,b=physical_system(matrix,rhs); n=len(b)")
assert 'AB=A@B' not in solve_src
sn=dict(oldsolve.__dict__,gram=gram,finite_basis=finite_basis)
exec(compile(solve_src,__file__+'::same_mu_zero_ritz_bounded_products','exec'),sn)
solve_subspace=sn['solve_subspace']

def features(model,points,fixed):
 import torch
 B=None
 with torch.no_grad():
  for i in range(0,len(points),1024):
   xy=torch.as_tensor(points[i:i+1024],dtype=torch.float64,device=next(model.parameters()).device)
   block=model.features(xy).cpu().numpy()
   if B is None:B=mapped((2*len(points),block.shape[1]))
   assert block.shape[0]==2*len(xy)
   B[2*i:2*(i+len(xy))]=block
   del block,xy
 B[fixed]=0.
 return B
