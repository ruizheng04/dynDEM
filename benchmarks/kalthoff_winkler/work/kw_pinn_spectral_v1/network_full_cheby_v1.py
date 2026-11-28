import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from work.kw_pinn_spectral_v1.network_impact_v1 import ImpactCaseNetwork
from work.kw_pinn_spectral_v1.network_cheby_root import ChebyLayer
from work.v24.network import patch_inputs

class ChebyMLP(nn.Module):
    def __init__(self, template):
        super().__init__()
        linear=[m for m in template.layers if isinstance(m,nn.Linear)]
        self.layers=nn.Sequential(*[ChebyLayer(m.in_features,m.out_features,5) for m in linear[:-1]],nn.Linear(linear[-1].in_features,2))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
    def forward(self,x):
        if torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters()):
            return checkpoint(self.layers,x,use_reentrant=False)
        return self.layers(x)

class FullChebyNetwork(ImpactCaseNetwork):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261003)
            for name in ('bulk','top','bottom','coarse','impact'):setattr(self,name,ChebyMLP(getattr(self,name)))
            self.locals=nn.ModuleList(ChebyMLP(m) for m in self.locals)
            self.patches=nn.ModuleDict({k:ChebyMLP(m) for k,m in self.patches.items()})
    def all_branches(self,p):
        values=self.global_branches(p)
        for g in self._geometry:
            x,w=patch_inputs(p,g);values.append((self.patches[g['track_id']],x,w))
        x,w=self.impact_inputs(p);values.append((self.impact,x,w))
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
