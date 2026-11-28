from .common import *
from . import core as c
import torch
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
save=atomic_torch
extensions=[];context={}
def phase(x,H,lower):
 h=np.diff(x);ell=c.ELL/c.L;coeff=c.GC/ell+2*H*c.L
 dg=np.zeros(len(x));of=coeff*h/6-c.GC*ell/h;dg[:-1]+=coeff*h/3+c.GC*ell/h;dg[1:]+=coeff*h/3+c.GC*ell/h
 rhs=np.zeros(len(x));rhs[:-1]+=H*c.L*h;rhs[1:]+=H*c.L*h;A=diags([of,dg,of],[-1,0,1],format='csc')
 d=np.maximum(lower,np.minimum(1,spsolve(A,rhs)));trace=[];limit=200;start=time.time();gates=[]
 for iteration in range(2000):
  r=A@d-rhs;y=d-r/dg;lo=y<=lower;hi=y>=1;free=~(lo|hi);z=d.copy();z[lo]=lower[lo];z[hi]=1
  if free.any():z[free]=spsolve(A[free][:,free],(rhs-A@np.where(free,0,z))[free])
  projected=float(np.max(abs(z-np.clip(z-(A@z-rhs)/dg,lower,1))));trace.append(projected)
  if projected<1e-10 and np.min(z-lower)>-1e-10 and z.max()<1+1e-10:
   if iteration>=200:extensions.append({'step':context.get('step'),'iterations':iteration+1,'projected':projected,'gates':gates,'tail':trace[-40:],'wall_s':time.time()-start})
   return np.maximum(lower,np.minimum(1,z)),projected,iteration+1
  d=z
  if iteration+1==limit:
   tail=np.array(trace[-32:]);ratios=tail[1:]/tail[:-1];rho=float(np.exp(np.mean(np.log(ratios))))
   predicted=int(np.ceil(np.log(1e-10/projected)/np.log(rho))) if 0<rho<1 else 2001
   qualified=bool(np.all(np.diff(tail)<0) and rho<.999 and projected<1e-7 and predicted<=500 and np.min(z-lower)>-1e-10 and z.max()<1+1e-10)
   gates.append({'at':limit,'rho_geometric_31':rho,'predicted_extra':predicted,'qualified':qualified})
   if not qualified:break
   limit=min(2000,limit+max(32,2*predicted))
   if limit<=iteration+1 or time.time()-start>5:break

 save(OUT/'REPAIR_FAILURE.pt',{'x':x,'H':H,'lower':lower,'diag':dg,'off':of,'rhs':rhs,'iterate':z,'trace':trace,'gates':gates,'context':context})
 raise RuntimeError('CONVERGENCE_GATE_OR_FINITE_CAP_FAILURE')
