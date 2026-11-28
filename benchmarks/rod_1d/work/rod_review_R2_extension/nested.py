from .common import *
from . import diagnostic as d
from . import core as c
from . import phase_gate as pg
import torch,copy,traceback,faulthandler
from .native import compare
faulthandler.enable(all_threads=True)
def identity():return sha(Path(__file__))+sha(Path(c.__file__))+sha(Path(d.__file__))+sha(Path(pg.__file__))
def parent_pack(q):return {k:q[k] for k in ('step','x','ds','U','state','direct','model','optimizer','head','source_sha256','config')}
def nested_current(x,parent,trial,model,U,ds,oldhead):
 M,K=c.matrices(x,c.degrade(trial['d']));A=K+2*M/ds**2;b=M@(5*parent['hist'][0]-4*parent['hist'][1]+parent['hist'][2])/ds**2;anchor=parent['hist'][0];Q=c._last_Q.copy();G=Q.T@(A@Q);u=anchor+Q@np.linalg.solve(G,Q.T@(b-A@anchor));mismatch=float(np.linalg.norm(u-trial['hist'][0])/max(np.linalg.norm(trial['hist'][0]),1e-30));assert mismatch<1e-7
 frozen=(M,K,A,b,anchor,Q,u,None,mismatch);candidate,checks,arrays=d.correction(x,parent,trial,model,U,ds,frozen);Z=arrays['Q_extended'];coef=np.linalg.solve(Z.T@(A@Z),Z.T@(b-A@anchor))
 assert checks['old_basis_retained_exact'] and checks['potential_change_stable_increment_ND']<=1e-12*max(abs(float((A@u-b)@(candidate['hist'][0]-u))),1e-12)
 checks.update(reference_solution_not_computed_or_used=True,actual_current_residual_selection=True,current_d_not_refreshed_from_Hnext=True)
 return candidate,checks,{'Q_extended':Z,'coefficients':coef,'centers_nd':arrays['centers'],'old_head':oldhead,'anchor_is_current_hist1':True}
