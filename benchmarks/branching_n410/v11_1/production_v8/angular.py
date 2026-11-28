import types
import torch
from .n410_cheby.cheby import ChebyLayer
from .n410_cheby.module_registry import N410Modules
def angular_weight(self,name,P):
    x,w=N410Modules._weight(self,name,P)
    if name=='global':return x,w
    rad=torch.sqrt((x*x).sum(dim=1)+.01**2);c=x[:,0]/rad;s=x[:,1]/rad
    return torch.cat([x,torch.stack([c,s,c*c-s*s,2*c*s],dim=1)],dim=1),w
def enable(model):
    if getattr(model,'angular_enabled',False):return False
    for name,net in model.mods.items():
        if name=='global':continue
        old=net.hidden[0];new=ChebyLayer(6,old.out_dim,old.degree).double()
        with torch.no_grad():new.coefficients.zero_();new.coefficients[:,:2].copy_(old.coefficients);new.bias.copy_(old.bias)
        net.hidden[0]=new;net.in_dim=6
    model._weight=types.MethodType(angular_weight,model);model.angular_enabled=True
    return True
