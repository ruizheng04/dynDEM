import types
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from production_v8.angular import angular_weight
from production_v8.n410_cheby.cheby import TrueChebyNet

NAMES=('own_lower','own_upper')

def own_evidence(state,sensor):
    P=state['points'];d=state['damage'];ell=sensor.ell
    ids=np.flatnonzero(d>=.5);_,lab=connected_components(sensor.G[ids][:,ids],directed=False);seed=np.lexsort((P[ids,1],P[ids,0]))[0];root=ids[lab==lab[seed]];xmax=float(P[root,0].max())
    stem=root[(P[root,0]>=xmax-12*ell)&(P[root,0]<=xmax-8*ell)];mid=float(P[stem,1].mean()) if len(stem) else float(np.median(P[root,1]));near=root[P[root,0]>=xmax-8*ell]
    db=d[sensor.T].mean(axis=1);centres=sensor.centres;rows=[]
    for side,sign in zip(NAMES,(-1,1)):
        cand=near[(d[near]>=.8)&(sign*(P[near,1]-mid)>.25*ell)]
        if not len(cand):raise ValueError('NO_OWN_SIDE_DAMAGE_COVERAGE:'+side)
        idx=int(cand[np.argmax(P[cand,0])]);centre=P[idx].copy();region=(np.linalg.norm(centres-centre,axis=1)<=2*ell)&(sign*(centres[:,1]-mid)>.25*ell)&(db<.95)
        rows.append({'side':side,'node':idx,'centre_m':centre.tolist(),'damage':float(d[idx]),'process_area_m2':float(sensor.area[region].sum()),'psi_integral_J_per_m':float(sensor.area[region]@state['current_driving'][region]),'H_integral_J_per_m':float(sensor.area[region]@state['history'][region])})
    return {'step':state['step'],'own_stem_midline_y_m':mid,'sides':rows,'scope':'own root-connected d>=.8 lateral endpoint plus own unsaturated process psi/H; coverage evidence, not fork qualification or prescribed Y'}

def weight(model,name,P):
    if name not in NAMES:return angular_weight(model,name,P)
    centre=model.side_centres[NAMES.index(name)];radius=model.specs[name]['radius'];x=(P-centre)/radius;w=(1-(x*x).sum(dim=1)).clamp(min=0).square()[:,None]
    rad=torch.sqrt((x*x).sum(dim=1)+.01**2);c=x[:,0]/rad;s=x[:,1]/rad
    return torch.cat([x,torch.stack([c,s,c*c-s*s,2*c*s],dim=1)],dim=1),w

def add(model,centres):
    if hasattr(model,'side_centres'):raise ValueError('SIDE_MODULES_ALREADY_BORN')
    old_columns=model.head_columns
    model.register_buffer('side_centres',torch.as_tensor(centres,dtype=torch.float64).clone())
    model.register_buffer('side_target_history',torch.as_tensor(np.repeat(np.asarray(centres)[None,:,:],3,axis=0),dtype=torch.float64))
    for name in NAMES:model._add(name,TrueChebyNet(6,2,16,3,5,zero_head=True),model.specs['local4']['scale'],4*model.ell,None)
    model._rebuild_slices();model._weight=types.MethodType(weight,model)
    if model.head_columns-old_columns!=68 or model.head_columns+5>=768:raise ValueError('SIDE_COLUMN_BUDGET')
    return {'old_neural_columns':old_columns,'new_neural_columns':model.head_columns,'added_columns':68,'total_with_history3_NR2':model.head_columns+5,'centres_m':np.asarray(centres).tolist(),'width_each':16,'hidden_layers':3,'K':5,'radius_each_m':4*model.ell,'born_head_norms':{name:float(torch.linalg.vector_norm(model.mods[name].head.weight)) for name in NAMES}}

def track(model,state,sensor):
    if torch.count_nonzero(model.head_vector()):raise ValueError('SIDE_MOVE_REQUIRES_REANCHORED_ZERO_HEADS')
    evidence=own_evidence(state,sensor);raw=np.asarray([v['centre_m'] for v in evidence['sides']]);old=model.side_centres.detach().numpy().copy()
    history=np.concatenate([model.side_target_history.detach().numpy()[1:],raw[None]],axis=0);target=np.median(history,axis=0);new=old.copy()
    for i in range(2):
        delta=target[i]-old[i];norm=np.linalg.norm(delta)
        if norm>=.25*sensor.ell:new[i]+=delta*min(1.,.5*sensor.ell/norm)
    with torch.no_grad():model.side_centres.copy_(torch.as_tensor(new));model.side_target_history.copy_(torch.as_tensor(history))
    return {'old_centres_m':old.tolist(),'raw_own_targets_m':raw.tolist(),'persistent_median3_targets_m':target.tolist(),'new_centres_m':new.tolist(),'max_move_each_step_m':.5*sensor.ell,'evidence':evidence,'rule':'fixed lower/upper identities from own stem; median3 own targets; no Direct input; zero-head reanchor before movement'}
