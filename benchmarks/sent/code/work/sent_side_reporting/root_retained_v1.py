import copy,torch
from work.sent_full_cheby_review.abc_side import SideSENT
from sent_runtime.model_transfer import prepare_side
from work.v24.network import patch_inputs,freeze_geometry
class RootRetainedSENT(SideSENT):
 def __init__(self,*a,**k):
  super().__init__(*a,**k)
  self.root_retained=copy.deepcopy(next(iter(self.patches.values())))
  torch.nn.init.zeros_(self.root_retained.layers[-1].weight);torch.nn.init.zeros_(self.root_retained.layers[-1].bias)
  self.root_geometry=dict(track_id='static_original_root',parent_id=None,centre=[.02,.02],raw_position=[.02,.02],angle=0.,angle_rad=0.,raw_angle=0.,radius=4*self.ell,mode='polar',ambiguous=False,cut_safe=True,capped=False,cut_void_fraction=1.,cut_min_damage_inside=None)
 def global_branches(self,p):
  x,w=patch_inputs(p,self.root_geometry);return super().global_branches(p)+[(self.root_retained,x,w)]
def prepare(bounds,geometry,ell,*,old_model=None,previous_geometry=None,seed=20261003,output_scale=2e-6,device='cpu'):
 frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True);model=RootRetainedSENT(bounds,frozen,ell,seed=seed,output_scale=output_scale).to(device=device,dtype=torch.float64)
 if old_model is None:return model
 base=prepare_side(bounds,geometry,ell,old_model=old_model,previous_geometry=previous_geometry,seed=seed,output_scale=output_scale,device=device)
 result=model.load_state_dict(base.state_dict(),strict=False);assert not result.unexpected_keys and all(k.startswith('root_retained.') for k in result.missing_keys)
 model.root_retained.load_state_dict(old_model.root_retained.state_dict());return model
