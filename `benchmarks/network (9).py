import torch
from torch import nn
from work.kw_sent_pinn.network_v2_dynamic import DynamicCaseNetwork
from work.kw_pinn_spectral_v1.network_full_cheby_v1 import ChebyMLP
from work.v24.network import freeze_geometry,patch_inputs

SEED=20261003
class SENTFullCheby(DynamicCaseNetwork):
    def __init__(self,*args,**kwargs):
        seed=kwargs.get('seed',SEED)
        super().__init__(*args,**kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for name in ('bulk','top','bottom','coarse'):setattr(self,name,ChebyMLP(getattr(self,name)))
            self.locals=nn.ModuleList(ChebyMLP(m) for m in self.locals)
            self.patches=nn.ModuleDict({k:ChebyMLP(m) for k,m in self.patches.items()})
    def all_branches(self,p):
        values=self.global_branches(p)
        for g in self._geometry:
            x,w=patch_inputs(p,g);values.append((self.patches[g['track_id']],x,w))
        return values
    def features(self,p,fixed=()):
        blocks=[]
        for network,x,w in self.all_branches(p):
            h=network.layers[:-1](x)*self.output_scale*w[:,None];n=h.shape[1]
            C=p.new_zeros((2*len(p),2*n+2));C[0::2,:n]=h;C[1::2,n:2*n]=h
            C[0::2,-2]=self.output_scale*w;C[1::2,-1]=self.output_scale*w;blocks.append(C)
        B=torch.cat(blocks,dim=1)
        if len(fixed):B[torch.as_tensor(fixed,dtype=torch.long,device=B.device)]=0
        return B
    def head_vector(self):
        values=[]
        for network,_,_ in self.all_branches(next(self.parameters()).new_zeros((1,2))):
            head=network.layers[-1];values.extend((head.weight[0],head.weight[1],head.bias))
        return torch.cat(values)

def prepare(bounds,geometry,ell,*,old_model=None,previous_geometry=None,seed=SEED,output_scale=2e-6,device='cpu'):
    frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True)
    model=SENTFullCheby(bounds,frozen,ell,seed=seed,output_scale=output_scale).to(device=device,dtype=torch.float64)
    if old_model is None:return model
    for name in ('bulk','top','bottom','coarse','locals'):getattr(model,name).load_state_dict(getattr(old_model,name).state_dict())
    ids=set(old_model.patches.keys())
    for g in frozen:
        ident=g['track_id'];source=ident if ident in ids else g.get('parent_id')
        if source not in ids:source=next(iter(ids),None)
        if source is not None:model.patches[ident].load_state_dict(old_model.patches[source].state_dict())
        if ident not in ids:nn.init.zeros_(model.patches[ident].layers[-1].weight);nn.init.zeros_(model.patches[ident].layers[-1].bias)
    return model

class Increment(nn.Module):
    def __init__(self,model,points):
        super().__init__();self.model=model
        with torch.no_grad():self.register_buffer('start_output',model(points).detach().clone())
    def forward(self,points):return self.model(points)-self.start_output
