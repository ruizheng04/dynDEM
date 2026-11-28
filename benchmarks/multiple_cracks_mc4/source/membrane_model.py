import math
import numpy as np
import torch
from torch import nn
from pure_native_network_v1 import MLP
from work.kw_sent_pinn.network_v2_dynamic import DynamicCaseNetwork
from work.kw_pinn_spectral_v1.network_cheby_root import ChebyLayer
from work.v24.network import patch_inputs
from pure_physics_v1 import displacement_matrices, assemble_at2_phase_hessian
from pure_time_state_v1 import predictor


class ChebyMLP(nn.Module):

    def __init__(self,template):
        super().__init__();linear=[m for m in template.layers if isinstance(m,nn.Linear)]
        self.layers=nn.Sequential(*[ChebyLayer(m.in_features,m.out_features,5) for m in linear[:-1]],nn.Linear(linear[-1].in_features,2))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
    def forward(self,x):return self.layers(x)


class MembraneChebyNetwork(DynamicCaseNetwork):

    def __init__(self, bounds, ell, output_scale, seed=20261003):
        L=bounds[1]-bounds[0]
        patches=[dict(track_id='region_'+str(i),centre=[x*L,y*L],angle=0.,
                      radius=.4*L,mode='cartesian')
                 for i,(x,y) in enumerate(((-.25,-.25),(.25,-.25),(-.25,.25),(.25,.25)))]
        super().__init__(bounds,patches,ell,seed=seed,output_scale=output_scale)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for name in ('bulk','top','bottom','coarse'):
                setattr(self,name,ChebyMLP(getattr(self,name)))
            self.locals=nn.ModuleList(ChebyMLP(m) for m in self.locals)
            self.patches=nn.ModuleDict({k:ChebyMLP(m) for k,m in self.patches.items()})
            self.expansion=ChebyMLP(MLP(5,2,hidden_layers=3,width=48,activation=nn.Tanh))

    def all_branches(self,p):
        values=self.global_branches(p)
        for g in self._geometry:
            x,w=patch_inputs(p,g);values.append((self.patches[g['track_id']],x,w))
        z=self.normalized(p)
        x=torch.stack((z[:,0],z[:,1],z[:,0]**2,z[:,1]**2,z[:,0]*z[:,1]),dim=1)
        values.append((self.expansion,x,torch.ones_like(z[:,0])))
        return values

    def forward(self,p):
        result=p.new_zeros((len(p),2))
        for net,x,w in self.all_branches(p):result+=self.output_scale*w[:,None]*net(x)
        return result

    def features(self,p):
        blocks=[]
        for net,x,w in self.all_branches(p):
            h=net.layers[:-1](x)*self.output_scale*w[:,None];n=h.shape[1]
            B=p.new_zeros((2*len(p),2*n+2));B[0::2,:n]=h;B[1::2,n:2*n]=h
            B[0::2,-2]=self.output_scale*w;B[1::2,-1]=self.output_scale*w;blocks.append(B)
        return torch.cat(blocks,dim=1)


class Increment(nn.Module):
    def __init__(self,model,points):
        super().__init__();self.model=model
        with torch.no_grad():self.register_buffer('origin',model(points).detach().clone())
    def reset_origin(self,points):

        with torch.no_grad():
            self.origin=self.model(points).detach().clone()
    def forward(self,p):return self.model(p)-self.origin


def mesh(n,L):
    if n<3:raise ValueError('mesh intervals must be >=3')
    xy=np.linspace(-L/2,L/2,n+1);x,y=np.meshgrid(xy,xy)
    points=np.column_stack((x.ravel(),y.ravel()));tri=[]
    for j in range(n):
        for i in range(n):
            a=j*(n+1)+i;b=a+1;c=a+n+1;d=c+1

            tri.extend(((a,b,c),(b,d,c)) if (i+j)%2==0 else ((a,b,d),(a,d,c)))
    triangles=np.asarray(tri,dtype=np.int64)
    boundary=np.flatnonzero(np.any(np.isclose(np.abs(points),L/2,rtol=0,atol=L*1e-12),axis=1))
    fixed=np.sort(np.concatenate((2*boundary,2*boundary+1)))
    return points,triangles,fixed


def parameters(cfg):
    m=cfg['material'];E=m['E_Pa'];nu=m['nu']
    return dict(lame_lambda=E*nu/((1+nu)*(1-2*nu)),lame_mu=E/(2*(1+nu)),
                density=m['rho_kg_m3'],dt=cfg['dt_s'],residual_stiffness=m['kappa'],ell=m['ell_m'])


def material_values(points,tri,gc_pixels,L):
    centers=points[tri].mean(axis=1);n=gc_pixels.shape[0]
    ids=np.clip(np.floor((centers/L+.5)*n).astype(int),0,n-1)
    return gc_pixels[ids[:,1],ids[:,0]].copy()


def initial(points,tri,fixed,cfg):
    v=cfg['strain_rate_s_inv']*points;dt=cfg['dt_s']
    return dict(points=points,triangles=tri,fixed=fixed,displacement=np.zeros_like(points),
                velocity=v,acceleration=np.zeros_like(points),damage=np.zeros(len(points)),
                history=np.zeros(len(tri)),previous_displacement_1=-dt*v,
                previous_displacement_2=-2*dt*v,previous_displacement_3=-3*dt*v,
                external_work=np.array(0.),boundary_reaction=np.zeros(2*len(points)))


def operators(parent,p,d):
    K,M,A=displacement_matrices(parent['points'],parent['triangles'],d,
        **{k:p[k] for k in ('lame_lambda','lame_mu','density','dt','residual_stiffness')})
    b=2*p['density']/p['dt']**2*(M@predictor(parent).ravel())
    return K,M,A,b


def energies(state,p,gc):
    K,M,_,_=operators(state,p,state['damage']);u=state['displacement'].ravel();v=state['velocity'].ravel()
    G=assemble_at2_phase_hessian(points=state['points'],triangles=state['triangles'],
          element_history=np.zeros(len(state['triangles'])),gc=gc,length_scale=p['ell'])
    return dict(kinetic=float(.5*p['density']*v@(M@v)),elastic=float(.5*u@(K@u)),
                fracture=float(.5*state['damage']@(G@state['damage'])),work=float(state['external_work']))
