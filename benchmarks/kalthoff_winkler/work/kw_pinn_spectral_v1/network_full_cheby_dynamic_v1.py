import torch
from torch import nn
from work.kw_pinn_spectral_v1.network_full_cheby_v1 import FullChebyNetwork
from work.v24.network import freeze_geometry

def prepare(bounds,geometry,ell,*,old_model,previous_geometry,seed,output_scale,device):
    frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True)
    model=FullChebyNetwork(bounds,frozen,ell,seed=seed,output_scale=output_scale).to(device=device,dtype=torch.float64)
    for name in ('bulk','top','bottom','coarse','locals','impact'):getattr(model,name).load_state_dict(getattr(old_model,name).state_dict())
    ids=set(old_model.patches.keys())
    for g in frozen:
        ident=g['track_id'];source=ident if ident in ids else g.get('parent_id')
        if source not in ids:source=next(iter(ids),None)
        if source is not None:model.patches[ident].load_state_dict(old_model.patches[source].state_dict())
        if ident not in ids:nn.init.zeros_(model.patches[ident].layers[-1].weight);nn.init.zeros_(model.patches[ident].layers[-1].bias)
    return model

class FullIncrement(nn.Module):
    def __init__(self,model,points):
        super().__init__();self.model=model
        with torch.no_grad():self.register_buffer('start_output',model(points).detach().clone())
    def forward(self,points):return self.model(points)-self.start_output
