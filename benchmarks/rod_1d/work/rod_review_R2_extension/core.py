import os,hashlib
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, torch
from torch import nn
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
L=.005;E=275e9;RHO=2750.;C=10000.;T=L/C;ELL=20e-6;GC=200.;KAPPA=1e-7
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float64)
class ChebyLayer(nn.Module):
    def __init__(self,n,m,K):
        super().__init__();self.K=K;self.coefficients=nn.Parameter(torch.empty(n,m,K));self.bias=nn.Parameter(torch.zeros(m))
        nn.init.normal_(self.coefficients,std=(n*K)**-.5)
    def forward(self,x):
        z=torch.tanh(x);previous=torch.ones_like(z);current=z;terms=[current]
        for k in range(2,self.K+1):
            previous,current=current,2*z*current-previous;terms.append(current)
        return torch.einsum('nik,imk->nm',torch.stack(terms,dim=-1),self.coefficients)+self.bias
def matrices(x,g=None):
 h=np.diff(x);g=np.ones(len(h)) if g is None else g
 m=np.zeros(len(x));k=np.zeros(len(x));m[:-1]+=h/3;m[1:]+=h/3;k[:-1]+=g/h;k[1:]+=g/h
 return diags([h/6,m,h/6],[-1,0,1],format='csc'),diags([-g/h,k,-g/h],[-1,0,1],format='csc')
def degrade(d):
 a=1-d[:-1];b=1-d[1:];return (a*a+a*b+b*b)/3+KAPPA
def phase(x,H,lower):
 h=np.diff(x);ell=ELL/L;coeff=GC/ell+2*H*L
 dg=np.zeros(len(x));of=coeff*h/6-GC*ell/h;dg[:-1]+=coeff*h/3+GC*ell/h;dg[1:]+=coeff*h/3+GC*ell/h
 rhs=np.zeros(len(x));rhs[:-1]+=H*L*h;rhs[1:]+=H*L*h;A=diags([of,dg,of],[-1,0,1],format='csc')
 d=np.maximum(lower,np.minimum(1,spsolve(A,rhs)))
 for iteration in range(200):
  r=A@d-rhs;y=d-r/dg;lo=y<=lower;hi=y>=1;free=~(lo|hi);z=d.copy();z[lo]=lower[lo];z[hi]=1
  if free.any():z[free]=spsolve(A[free][:,free],(rhs-A@np.where(free,0,z))[free])
  projected=np.max(abs(z-np.clip(z-(A@z-rhs)/dg,lower,1)))
  if projected<1e-10 and np.min(z-lower)>-1e-10 and z.max()<1+1e-10:return np.maximum(lower,np.minimum(1,z)),projected,iteration+1
  d=z
 raise RuntimeError('AT2 irreversibility active-set failed')
def initial(x,U):
 M,K=matrices(x);u=np.zeros(len(x));u[0]=1;u[-1]=-1;u[1:-1]=spsolve(K[1:-1,1:-1],-(K[1:-1]@u))
 a=spsolve(M,-(K@u));return u,a,M,K
def initialize(x,U,ds):
 u,a,M,K=initial(x,U);return {'hist':[u.copy(),u+.5*ds*ds*a,u+2*ds*ds*a],'d':np.zeros(len(x)),'H':np.zeros(len(x)-1),'v':np.zeros(len(x)),'a':a.copy()}
def apply(diag,off,v):
 z=diag[:,None]*v if v.ndim==2 else diag*v;z=z.clone();z[:-1]+=off[:,None]*v[1:] if v.ndim==2 else off*v[1:];z[1:]+=off[:,None]*v[:-1] if v.ndim==2 else off*v[:-1];return z
class RodK5(nn.Module):
 def __init__(self):
  super().__init__();torch.manual_seed(20261006)
  self.global_k5=nn.Sequential(ChebyLayer(1,12,5),ChebyLayer(12,12,5))
  self.local_k5=nn.Sequential(ChebyLayer(1,8,5),ChebyLayer(8,8,5))
  self.register_buffer('centers',torch.linspace(0,1,20));self.register_buffer('locals',torch.linspace(0,1,41))
 def features(self,x):
  z=(x[:,None]-self.centers)/.07;B=(self.global_k5(z.reshape(-1,1)).reshape(len(x),20,12)*torch.exp(-z*z)[:,:,None]).reshape(len(x),-1)
  z=(x[:,None]-self.locals)/.018;D=(self.local_k5(z.reshape(-1,1)).reshape(len(x),41,8)*torch.exp(-z*z)[:,:,None]).reshape(len(x),-1)
  return torch.cat((torch.ones_like(x)[:,None],B,D),dim=1)
def ritz(B,anchor,b,ad,ao):
 Q,sv,Vh=torch.linalg.svd(B,full_matrices=False);keep=sv>sv[0]*1e-8;Q=Q[:,keep];G=Q.T@apply(ad,ao,Q);v=torch.linalg.solve(G,Q.T@(b-apply(ad,ao,anchor)));head=(Vh[keep].T/sv[keep])@v
 return anchor+Q@v,int(keep.sum()),head
def displacement(model,opt,hist,M,K,ds,x,updates=2):
 md=torch.tensor(M.diagonal());mo=torch.tensor(M.diagonal(1));A=K+2*M/ds**2;ad=torch.tensor(A.diagonal());ao=torch.tensor(A.diagonal(1));anchor=hist[0]
 b=apply(md,mo,(5*hist[0]-4*hist[1]+hist[2])/ds**2)
 for _ in range(updates):
  B=model.features(x)
  with torch.no_grad():_,_,head=ritz(B,anchor,b,ad,ao)
  trial=anchor+B@head.detach();loss=(.5*trial@apply(ad,ao,trial)-trial@b)/(1+abs(float(trial.detach()@b)))
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 with torch.no_grad():
  B=model.features(x);u,rank,head=ritz(B,anchor,b,ad,ao);r=apply(ad,ao,u)-b;res=float(torch.linalg.vector_norm(r)/torch.linalg.vector_norm(b))
 return u,head,rank,res
def energies(x,state,M,K,U):
 scale=E*U*U/L;d=state['d'];h=np.diff(x);gamma=GC/2*float(np.sum(h*(d[:-1]**2+d[:-1]*d[1:]+d[1:]**2)/(3*(ELL/L))+(ELL/L)*np.diff(d)**2/h))
 return {'kinetic':float(.5*state['v']@(M@state['v'])*scale),'elastic':float(.5*state['hist'][0]@(K@state['hist'][0])*scale),'fracture':gamma}
def advance(x,state,U,ds,model=None,opt=None,updates=2,freeze=False):
 d,cert,it=(state['d'].copy(),0.,0) if freeze else phase(x,state['H'],state['d'])
 M,K=matrices(x,degrade(d));history=state['hist']
 if model is None:
  u=spsolve(K+2*M/ds**2,M@(5*history[0]-4*history[1]+history[2])/ds**2);head=None;rank=0;res=0.
 else:
  u,head,rank,res=displacement(model,opt,[torch.tensor(a) for a in history],M,K,ds,torch.tensor(x),updates);u=u.numpy()
 v=(3*u-4*history[0]+history[1])/(2*ds);a=(2*u-5*history[0]+4*history[1]-history[2])/ds**2
 eps=np.diff(u)/np.diff(x)*U/L;H=np.maximum(state['H'],.5*E*np.maximum(eps,0)**2)
 assert np.isfinite(u).all() and np.isfinite(H).all() and np.min(d-state['d'])>=-1e-12 and d.max()<=1
 new={'hist':[u,history[0],history[1]],'d':d,'H':H,'v':v,'a':a};en=energies(x,new,M,K,U)
 return new,{'phase_projected_residual':cert,'phase_iterations':it,'rank':rank,'residual_rel':res,'energy':en,'strain_peak_abs':float(abs(eps).max()),'dmax':float(d.max()),'d_peak_x_m':float(x[np.argmax(d)]*L),'Hlag_sha256':hashlib.sha256(state['H'].tobytes()).hexdigest(),'Hnext_sha256':hashlib.sha256(H.tobytes()).hexdigest(),'mean_displacement_m':float(np.ones(len(x))@(M@u)*U),'momentum':float(np.ones(len(x))@(M@v))},head
