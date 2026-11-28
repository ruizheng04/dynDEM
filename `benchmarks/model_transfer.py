import copy,torch
from work.v24.network import freeze_geometry
from work.sent_full_cheby_review.abc_side import SideSENT
from work.sent_full_cheby_k5_v1.network import prepare as prepare_original
def prepare_side(bounds,geometry,ell,*,old_model=None,previous_geometry=None,seed=20261003,output_scale=2e-6,device='cpu'):
    frozen=freeze_geometry(geometry,previous_geometry,ell=ell,cartesian_qualified=True)
    model=SideSENT(bounds,frozen,ell,seed=seed,output_scale=output_scale).to(device=device,dtype=torch.float64)
    if old_model is None:return model
    original=prepare_original(bounds,geometry,ell,old_model=old_model,previous_geometry=previous_geometry,seed=seed,output_scale=output_scale,device=device)
    result=model.load_state_dict(original.state_dict(),strict=False)
    assert all(k.startswith('side.') for k in result.missing_keys) and not result.unexpected_keys
    model.side.load_state_dict(old_model.side.state_dict());return model
