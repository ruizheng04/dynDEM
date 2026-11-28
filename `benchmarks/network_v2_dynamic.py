from __future__ import annotations
import copy,math
import numpy as np
import torch
from torch import nn

from work.kw_sent_pinn.network import CaseNetwork
from work.v24.network import freeze_geometry,patch_inputs


class DynamicCaseNetwork(nn.Module):
    def __init__(self,bounds,geometry,ell,seed=20260928,output_scale=1.0):
        super().__init__();template=CaseNetwork(bounds,(0.,0.),ell,seed=seed,output_scale=output_scale)
        self.bounds=template.bounds;self.output_scale=template.output_scale;self.ell=float(ell)
        self.bulk=template.bulk;self.top=template.top;self.bottom=template.bottom;self.coarse=template.coarse;self.locals=template.locals
        frozen=freeze_geometry(geometry,ell=self.ell,cartesian_qualified=True)
        self._geometry=copy.deepcopy(tuple(frozen))
        self.patches=nn.ModuleDict({g['track_id']:copy.deepcopy(template.tip_net) for g in frozen})

    def geometry_payload(self):return copy.deepcopy(list(self._geometry))

    def normalized(self,p):
        xmin,xmax,ymin,ymax=self.bounds
        return torch.stack((2*(p[:,0]-xmin)/(xmax-xmin)-1,2*(p[:,1]-ymin)/(ymax-ymin)-1),dim=1)

    def global_branches(self,p):
        z=self.normalized(p);y=z[:,1];wt=torch.exp(-(1-y).clamp_min(0)/.35);wb=torch.exp(-(y+1).clamp_min(0)/.35)
        wk=(1-wt)*(1-wb);den=(wk+wt+wb).clamp_min(1e-12)
        top_in=torch.stack((z[:,0],1-y,z[:,0]**2,torch.exp(-(1-y).clamp_min(0)),z[:,0]*(1-y)),dim=1)
        bot_in=torch.stack((z[:,0],y+1,z[:,0]**2,torch.exp(-(y+1).clamp_min(0)),z[:,0]*(y+1)),dim=1)
        values=[(self.bulk,z,wk/den),(self.top,top_in,wt/den),(self.bottom,bot_in,wb/den),(self.coarse,z,torch.ones_like(y))]
        index=0
        from pure_native_network_v1 import c1_compact_bump
        for ix in range(5):
            for iy in range(3):
                cx,cy=-.8+.4*ix,-2/3+(2/3)*iy;xi,eta=(z[:,0]-cx)/.3,(z[:,1]-cy)/.5
                values.append((self.locals[index],torch.stack((xi,eta),dim=1),c1_compact_bump(xi.abs())*c1_compact_bump(eta.abs())));index+=1
        return values

    def forward(self,p):
        result=p.new_zeros((len(p),2))
        for network,inputs,weight in self.global_branches(p):result+=self.output_scale*weight[:,None]*network(inputs)
        for g in self._geometry:
            inputs,bump=patch_inputs(p,g);result+=self.output_scale*bump[:,None]*self.patches[g['track_id']](inputs)
        return result


def prepare_dynamic_model(bounds,geometry,ell,*,old_model=None,previous_geometry=None,seed=20260928,output_scale=1.0,device='cpu'):
    frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True)
    model=DynamicCaseNetwork(bounds,frozen,ell,seed=seed,output_scale=output_scale).to(device=device,dtype=torch.float64)
    if old_model is None:return model


    for name in ('bulk','top','bottom','coarse','locals'):getattr(model,name).load_state_dict(getattr(old_model,name).state_dict())
    old_ids=set(old_model.patches.keys())
    for g in frozen:
        ident=g['track_id'];source=ident if ident in old_ids else g.get('parent_id')
        if source not in old_ids:source=next(iter(old_ids),None)
        if source is not None:model.patches[ident].load_state_dict(old_model.patches[source].state_dict())
        if ident not in old_ids:
            nn.init.zeros_(model.patches[ident].layers[-1].weight);nn.init.zeros_(model.patches[ident].layers[-1].bias)
    return model


def feature_matrix(model,points,fixed=()):
    if not torch.is_tensor(points):
        par=next(model.parameters());points=torch.as_tensor(points,dtype=par.dtype,device=par.device)
    columns=[]
    with torch.no_grad():
        for network,inputs,weight in model.global_branches(points):
            hidden=network.layers[:-1](inputs)*(model.output_scale*weight)[:,None]
            block=points.new_zeros((2*len(points),2*hidden.shape[1]+2));block[0::2,:hidden.shape[1]]=hidden;block[1::2,hidden.shape[1]:2*hidden.shape[1]]=hidden
            block[0::2,-2]=model.output_scale*weight;block[1::2,-1]=model.output_scale*weight;columns.append(block)
        for g in model._geometry:
            inputs,bump=patch_inputs(points,g);hidden=model.patches[g['track_id']].layers[:-1](inputs)*(model.output_scale*bump)[:,None]
            block=points.new_zeros((2*len(points),2*hidden.shape[1]));block[0::2,:hidden.shape[1]]=hidden;block[1::2,hidden.shape[1]:]=hidden;columns.append(block)
        result=torch.cat(columns,dim=1)
        if len(fixed):result[torch.as_tensor(fixed,dtype=torch.long,device=result.device)]=0
    expected=1478+64*len(model._geometry)
    if result.shape[1]!=expected:raise ValueError(f'DYNAMIC_REPRESENTATION_WIDTH_DRIFT:{result.shape[1]}!={expected}')
    return result
