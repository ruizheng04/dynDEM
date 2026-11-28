import copy,hashlib
import numpy as np
from .common import PACKAGE,weights
from sent_runtime.model import prepare as core_prepare
from pure_physics_v1 import displacement_matrices

def timeline(c):
    base=c['dt_us'];t=0.;out=[0.]
    while t<60.-1e-9:
        dt=base if t<27.-1e-9 else 2*base
        nxt=min(t+dt,next(x for x in (5.,19.3,20.,27.,30.,32.4,36.4,36.6,40.,60.) if x>t+1e-9))
        t=round(nxt,10);out.append(t*1e-6)
    return np.asarray(out)
def sources():
    files=list((PACKAGE/'code').rglob('*.py'))+list((PACKAGE/'assets').glob('*.npz'))+list((PACKAGE/'extensions/v9').rglob('*.py'))
    files.append(PACKAGE/'run.py')
    return {str(p.relative_to(PACKAGE)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
def prepare(c,bounds,geometry,ell,*,time_s=0.,old=None,previous_geometry=None,device='cpu'):
    cfg=copy.deepcopy(c);cfg['network']['side']=time_s>=5e-6-1e-14;cfg['network']['fixed_root']=time_s>=19.3e-6-1e-14
    if old is not None and bool(len(old.side))==cfg['network']['side'] and hasattr(old,'root_retained')==cfg['network']['fixed_root']:
        return core_prepare(cfg,bounds,geometry,ell,old=old,previous_geometry=previous_geometry,device=device)
    model=core_prepare(cfg,bounds,geometry,ell,previous_geometry=previous_geometry,device=device)
    if old is None:return model
    state=model.state_dict();prior=old.state_dict()


    for k,v in prior.items():
        if k in state:
            if state[k].shape!=v.shape:raise ValueError('STAGE_PARAMETER_SHAPE_DRIFT:'+k)
            state[k]=v
    model.load_state_dict(state,strict=True)
    return model
def start(core,*args,**kwargs):
    f,acc=core(*args,**kwargs);dt=args[-1]['dt'];f['time_history_s']=np.array([-2*dt,-dt,0.]);return f,acc
def displacement_system(f,p,d):
    ht=f['time_history_s'];t=ht[-1]+p['dt'];a=weights(np.r_[t,ht[::-1][:3]],2)
    K,M,_=displacement_matrices(f['points'],f['triangles'],d,**{k:p[k] for k in ('lame_lambda','lame_mu','density','dt','residual_stiffness')})
    A=K+p['density']*a[0]*M
    h=sum(z*f[k].ravel() for z,k in zip(a[1:],('displacement','previous_displacement_1','previous_displacement_2')))
    return A,-p['density']*(M@h)+f['force'],M.diagonal()
def advance_history(f,u,d,H,drive,dt):
    ht=f['time_history_s'];t=ht[-1]+dt;nodes=np.r_[t,ht[::-1][:3]];a=weights(nodes,2);v=weights(nodes[:3],1);vals=[u,f['displacement'],f['previous_displacement_1'],f['previous_displacement_2']]
    return dict(displacement=u,damage=d,history=H,current_driving=drive,predictor=-sum(z*x for z,x in zip(a[1:],vals[1:]))/a[0],velocity=sum(z*x for z,x in zip(v,vals[:3])),acceleration=sum(z*x for z,x in zip(a,vals)),previous_displacement_1=f['displacement'].copy(),previous_displacement_2=f['previous_displacement_1'].copy(),previous_displacement_3=f['previous_displacement_2'].copy(),time_history_s=np.r_[ht[-3:],t],operator_time_nodes_s=nodes,acceleration_weights_s2=a,velocity_weights_s1=v)
