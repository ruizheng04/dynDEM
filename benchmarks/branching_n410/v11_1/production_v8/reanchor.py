import numpy as np
import torch
from .n410_cheby import units
def move_to_own_front(model,state,front,*,chunk_nodes=2048,threshold_ell=.25):
    centre=np.asarray(front['tip']);old=model.centre.detach().numpy().copy()
    delta=float(np.linalg.norm(centre-old));move=delta>=threshold_ell*units.ELL_SI


    model.set_head_vector(np.zeros(model.head_columns))
    if move:
        with torch.no_grad():model.centre.copy_(torch.as_tensor(centre,dtype=torch.float64))
    err=0.
    P=torch.as_tensor(state['points'],dtype=torch.float64)
    with torch.no_grad():
        for first in range(0,len(P),chunk_nodes):
            end=min(first+chunk_nodes,len(P));u0=state['displacement'][first:end]
            after=u0+model.correction(P[first:end]).numpy()
            err=max(err,float(np.max(np.abs(after-u0),initial=0)))
    if err>1e-12:raise ValueError('MOVING_SUPPORT_REANCHOR_JUMP')
    return {'old_centre_m':old.tolist(),'new_centre_m':model.centre.tolist(),'own_front_m':centre.tolist(),'moved':move,'distance_m':delta,'reanchor_max_abs_jump_m':err,'rule':'new increment anchor=own physical u; zero all heads, keep trained hidden, move local support; immutable parent model preserved'}
