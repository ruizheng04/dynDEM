import copy
import numpy as np
import torch
from torch import nn
from pure_native_network_v1 import MLP,c1_compact_bump
from work.kw_sent_pinn.network_v2_dynamic import DynamicCaseNetwork,feature_matrix as baseline_features
from work.kw_sent_pinn.cases import physics

METHOD_ID='KW_INPUT_ONLY_IMPACT_NEURAL_V1'
class ImpactCaseNetwork(DynamicCaseNetwork):
    def __init__(self,bounds,geometry,ell,seed=20260928,output_scale=1.0):
        super().__init__(bounds,geometry,ell,seed=seed,output_scale=output_scale)
        p=physics('kw');cl=np.sqrt((p['lame_lambda']+2*p['lame_mu'])/p['density']);dt=5e-8
        self.Lfine=max(ell,cl*dt);self.Lcoarse=max(4*ell,2*cl*dt)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261001);self.impact=MLP(5,2,hidden_layers=3,width=48,activation=nn.Tanh)
        nn.init.zeros_(self.impact.layers[-1].weight);nn.init.zeros_(self.impact.layers[-1].bias)
    def impact_inputs(self,p):
        x=p[:,0]-self.bounds[0];y=p[:,1]-self.bounds[2];height=self.bounds[3]-self.bounds[2];end=.024875-self.bounds[2]
        inputs=torch.stack((x/self.Lfine,x/self.Lcoarse,y/height,(y-end)/self.Lfine,(y-end)/self.Lcoarse),dim=1)
        weight=c1_compact_bump(x.abs()/(4*self.Lcoarse))
        return inputs,weight
    def forward(self,p):
        inputs,weight=self.impact_inputs(p)
        return super().forward(p)+self.output_scale*weight[:,None]*self.impact(inputs)

def feature_matrix(model,points,fixed=()):
    if not torch.is_tensor(points):
        par=next(model.parameters());points=torch.as_tensor(points,dtype=par.dtype,device=par.device)
    B=baseline_features(model,points)
    with torch.no_grad():
        inputs,weight=model.impact_inputs(points);hidden=model.impact.layers[:-1](inputs)*(model.output_scale*weight)[:,None]
        C=points.new_zeros((2*len(points),98));C[0::2,:48]=hidden;C[1::2,48:96]=hidden
        C[0::2,96]=model.output_scale*weight;C[1::2,97]=model.output_scale*weight
        result=torch.cat((B,C),dim=1)
        if len(fixed):result[torch.as_tensor(fixed,dtype=torch.long,device=result.device)]=0
    if result.shape[1]!=1576+64*len(model._geometry):raise ValueError('IMPACT_FEATURE_WIDTH_DRIFT')
    return result

def prepare_dynamic_model(bounds,geometry,ell,*,old_model=None,previous_geometry=None,seed=20260928,output_scale=1.0,device='cpu'):
    from work.v24.network import freeze_geometry
    frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True)
    model=ImpactCaseNetwork(bounds,frozen,ell,seed=seed,output_scale=output_scale).to(device=device,dtype=torch.float64)
    if old_model is None:return model
    for name in ('bulk','top','bottom','coarse','locals'):getattr(model,name).load_state_dict(getattr(old_model,name).state_dict())
    if hasattr(old_model,'impact'):model.impact.load_state_dict(old_model.impact.state_dict())
    old_ids=set(old_model.patches.keys())
    for g in frozen:
        ident=g['track_id'];source=ident if ident in old_ids else g.get('parent_id')
        if source not in old_ids:source=next(iter(old_ids),None)
        if source is not None:model.patches[ident].load_state_dict(old_model.patches[source].state_dict())
        if ident not in old_ids:nn.init.zeros_(model.patches[ident].layers[-1].weight);nn.init.zeros_(model.patches[ident].layers[-1].bias)
    return model
