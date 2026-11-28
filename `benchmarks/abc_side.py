import torch
from torch import nn
from pure_native_network_v1 import c1_compact_bump
from work.sent_full_cheby_k5_v1.network import SENTFullCheby
from work.kw_pinn_spectral_v1.network_cheby_root import ChebyLayer
DEGREE=5
WIDTH_SCALE=1.0
class SideSENT(SENTFullCheby):
 def __init__(self,*a,**k):
  seed=k.get('seed',20261003);W=max(2,round(32*WIDTH_SCALE))
  super().__init__(*a,**k)
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(seed+1964)
   self.side=nn.ModuleList([nn.Sequential(ChebyLayer(2,W,DEGREE),ChebyLayer(W,W,DEGREE),ChebyLayer(W,W,DEGREE),nn.Linear(W,2)) for _ in range(2)])
   for net in self.side:nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
 def side_branches(self,p):
  x=p[:,0];dy=p[:,1]-.02;t=((.02-x)/self.ell).clamp(0,1);long=t*t*(3-2*t)
  wake=(x>=0)&(x<.02);support=long*c1_compact_bump(dy.abs()/(2*self.ell))*wake
  inputs=torch.stack((2*x/.02-1,dy.abs()/self.ell),1)
  return [(net,inputs,support*((dy>=0) if i==0 else (dy<0))) for i,net in enumerate(self.side)]
 def global_branches(self,p):
  return super().global_branches(p)+self.side_branches(p)
 def all_branches(self,p):

  values=super().all_branches(p)
  return [(LayerWrap(net) if isinstance(net,nn.Sequential) else net,x,w) for net,x,w in values]
class LayerWrap:
 def __init__(self,layers):self.layers=layers
 def __call__(self,x):return self.layers(x)
def prepare_side(bounds,geometry,ell,*,old_model=None,previous_geometry=None,seed=20261003,output_scale=2e-6,device='cpu'):
 from work.v24.network import freeze_geometry
 frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True)
 model=SideSENT(bounds,frozen,ell,seed=seed,output_scale=output_scale).to(device=device,dtype=torch.float64)
 if old_model is None:return model

 assert set(model.patches)==set(old_model.patches)
 model.load_state_dict(old_model.state_dict());return model
