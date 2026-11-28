import time
import numpy as np
import torch
from scipy.ndimage import convolve
from production_v8.n410_cheby.cheby import TrueChebyNet
from residual_operator_trial import own_features as base_features,train_direction as raw_train,objective
RESIDUAL_CHANNELS=(0,1,7,8,9,10)
class ConsistentCheby(TrueChebyNet):
    def forward(self,x):
        zero=x.clone();zero[...,list(RESIDUAL_CHANNELS)]=0.
        return super().forward(x)-super().forward(zero)
class AreaPool:
    def __init__(self,points,triangles,free,ell=2.5e-4):
        t=time.monotonic();self.n=len(points);self.h=ell/2;v=points[triangles];area=.5*np.abs(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]));mass=np.bincount(triangles.reshape(-1),weights=np.repeat(area/3,3),minlength=self.n);q=(points-points.min(axis=0))/self.h;ij=np.floor(q).astype(np.int64);f=q-ij;self.nx=int(ij[:,0].max()+2);self.ny=int(ij[:,1].max()+2);self.shape=(self.ny,self.nx);self.ids=[];self.weights=[]
        for dx,dy,w in ((0,0,(1-f[:,0])*(1-f[:,1])),(1,0,f[:,0]*(1-f[:,1])),(0,1,(1-f[:,0])*f[:,1]),(1,1,f[:,0]*f[:,1])):
            self.ids.append(ij[:,0]+dx+self.nx*(ij[:,1]+dy));self.weights.append(w)
        mask=np.zeros(2*self.n);mask[free]=1.;self.mass=mass[:,None]*mask.reshape(-1,2);self.denoms=[];self.kernels=[]
        for radius in (ell,2*ell):
            R=int(round(radius/self.h));yy,xx=np.mgrid[-R:R+1,-R:R+1];kernel=((xx*self.h)**2+(yy*self.h)**2<=radius**2*(1+1e-14)).astype(float);self.kernels.append(kernel);self.denoms.append([self.sample(convolve(self.deposit(self.mass[:,axis]),kernel,mode='constant',cval=0.)) for axis in range(2)])
        self.report={'grid_spacing_m':self.h,'grid_shape':list(self.shape),'disk_kernel_radii_m':[ell,2*ell],'kernel_support':'grid-node disk, bilinear deposition and sampling expand effective native-node support; not exact native-node disk adjacency','weights':'P1 geometric lumped area/3; uniform density would cancel in quotient; fixed excluded componentwise from numerator AND denominator','residual_quantity':'P1-area mean of dimensionless nodal force r/rmax, not a claimed continuous strong-form residual density','geometry_build_seconds':time.monotonic()-t,'cached_geometry_bytes':int(sum(z.nbytes for z in self.ids+self.weights)+self.mass.nbytes+sum(z.nbytes for ds in self.denoms for z in ds))}
    def deposit(self,x):
        return sum(np.bincount(ids,weights=w*x,minlength=self.nx*self.ny) for ids,w in zip(self.ids,self.weights)).reshape(self.shape)
    def sample(self,g):return sum(w*g.reshape(-1)[ids] for ids,w in zip(self.ids,self.weights))
    def apply(self,values):
        result=[]
        for kernel,den in zip(self.kernels,self.denoms):
            for axis in range(2):
                num=self.sample(convolve(self.deposit(self.mass[:,axis]*values[:,axis]),kernel,mode='constant',cval=0.));result.append(np.divide(num,den[axis],out=np.zeros_like(num),where=den[axis]>0))
        return np.column_stack(result)
_cache={}
def own_features(state,sysb,residual,tip):
    f,s=base_features(state,sysb,residual,tip);key=(id(state['points']),id(state['triangles']),len(sysb['free']));t=time.monotonic()

    if key not in _cache:_cache.clear();_cache[key]=AreaPool(state['points'],state['triangles'],sysb['free'])
    pool=_cache[key];extra=pool.apply(f[:,:2]);s.update(pooling=pool.report,pooling_apply_seconds=time.monotonic()-t,residual_zero_channels=list(RESIDUAL_CHANNELS),feature_order=s['feature_order']+['area_pool_disk_ell_own_rx/rmax','area_pool_disk_ell_own_ry/rmax','area_pool_disk_2ell_own_rx/rmax','area_pool_disk_2ell_own_ry/rmax'],scope='Fixed-mesh nonlocal residual INPUT only; no cross-mesh or efficiency qualification')
    return np.column_stack([f,extra]),s
def train_direction(features,free,A,r,scales,*,proposals=50,lr=.01,width=16,model=None,progress=None):
    if model is None:model=ConsistentCheby(11,2,width,2,5,zero_head=True).double()
    p,model,opt,report=raw_train(features,free,A,r,scales,proposals=proposals,lr=lr,width=width,model=model,progress=progress);report.update(method='B_ZERO_RESPONSE_P1_AREA_POOLED_RESIDUAL_INPUT',zero_response_rule='NN(F_r)-NN(F0), all original2+pooled4 residual channels zeroed together, both branches differentiated',no_classical_output_skip=True,nonlocal_input_only=True,graph_or_cross_mesh_claim=False);return p,model,opt,report
def cheap_checks():
    from scipy.sparse import csr_matrix
    P=np.array([[0.,0.],[2.5e-4,0.],[0.,2.5e-4],[2.5e-4,2.5e-4]]);T=np.array([[0,1,2],[1,3,2]]);pool=AreaPool(P,T,np.array([1,2,3,4,5,6,7]));constant_error=float(np.max(np.abs(pool.apply(np.ones((4,2)))-1.)));assert constant_error<1e-14
    torch.manual_seed(715);m=ConsistentCheby(11,2,3,2,5,zero_head=False).double();x=torch.randn(2,11,dtype=torch.float64);A=csr_matrix(np.diag([2.,3.,4.,5.])+np.ones((4,4))*.1);r=np.array([1.,2.,-.5,.2]);params=list(m.parameters());J=lambda:objective(m(x).reshape(-1),A,r);J().backward();dirs=[torch.randn_like(p) for p in params];an=float(sum((p.grad*d).sum() for p,d in zip(params,dirs)));base=[p.detach().clone() for p in params];h=1e-6
    with torch.no_grad():
        for p,b,d in zip(params,base,dirs):p.copy_(b+h*d)
        fp=float(J())
        for p,b,d in zip(params,base,dirs):p.copy_(b-h*d)
        fm=float(J())
        for p,b in zip(params,base):p.copy_(b)
        zero=x.clone();zero[:,list(RESIDUAL_CHANNELS)]=0.;zero_error=float(m(zero).abs().max())
    fd=(fp-fm)/(2*h);error=abs(an-fd)/max(abs(fd),1e-30);assert error<1e-6 and zero_error==0.
    return {'constant_preservation_max_error':constant_error,'zero_all6_residual_channels_output_max_abs':zero_error,'SPD_FD_relative_error':error,'pass':True,'scope':'three cheap component checks, not native N410 accuracy or formation'}
if __name__=='__main__':
    from pathlib import Path
    import json
    result=cheap_checks();p=Path(__file__).resolve().parent/'runs/N410_V8/S09/POOLED_INPUT_COMPONENT_CHECKS.json';p.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
