import copy,torch
from torch import nn
from work.kw_sent_pinn import network as template
from work.kw_pinn_spectral_v1 import network_full_cheby_v1 as cheby
from work.sent_full_cheby_review import abc_side as side
from work.sent_full_cheby_k5_v1.network import SENTFullCheby,Increment
from work.sent_side_reporting.root_retained_v1 import RootRetainedSENT
from work.v24.network import freeze_geometry
def prepare(c,bounds,geometry,ell,*,old=None,previous_geometry=None,device='cpu'):
    cfg=c['network'];template.WIDTH_SCALE=cfg['width_scale'];cheby.DEGREE=cfg['degree']
    side.DEGREE=cfg['degree'];side.WIDTH_SCALE=cfg['width_scale']
    frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True)
    cls=RootRetainedSENT if cfg['fixed_root'] else side.SideSENT
    model=cls(bounds,frozen,ell,seed=c['seed'],output_scale=c['amplitude_um']*1e-6).to(device=device,dtype=torch.float64)
    if not cfg['side']:model.side=nn.ModuleList([])
    if old is not None:
        for name in ('bulk','top','bottom','coarse','locals','side'):
            getattr(model,name).load_state_dict(getattr(old,name).state_dict(),strict=True)
        if cfg['fixed_root']:model.root_retained.load_state_dict(old.root_retained.state_dict(),strict=True)
        ids=set(old.patches)
        for g in frozen:
            ident=g['track_id'];source=ident if ident in ids else g.get('parent_id')
            if source not in ids:source=next(iter(ids),None)
            if source is not None:model.patches[ident].load_state_dict(old.patches[source].state_dict(),strict=True)
            if ident not in ids:
                nn.init.zeros_(model.patches[ident].layers[-1].weight);nn.init.zeros_(model.patches[ident].layers[-1].bias)
    if not cfg['moving_tip']:model._geometry=[]
    return model
def train_increment(model,points,A,rhs,base,c,deadline):
    from pure_native_training_v23_1 import train_physical_increment,build_training_operator
    xy=torch.as_tensor(points,dtype=torch.float64,device=next(model.parameters()).device)
    inc=Increment(model,xy)
    def finite(g):
        if not torch.isfinite(g).all():raise ValueError('NONFINITE_NEURAL_GRADIENT')
        return g
    hooks=[p.register_hook(finite) for p in model.parameters() if p.requires_grad]
    try:
        return train_physical_increment(inc,points,A,rhs,base,updates=c['training']['updates'],fixed=c['_fixed'],
            learning_rate=c['training']['learning_rate'],objective_scale=c['training']['objective_scale'],
            deadline=deadline,train_dtype=torch.float64,reuse_op=build_training_operator(A,next(model.parameters()).device,torch.float64),keep_best='param_clone')
    finally:
        for h in hooks:h.remove()
