from __future__ import annotations
import copy,math
import numpy as np
from work.v24.fronts import _interpolator,update_tracks
from work.v24.network import freeze_geometry


def initial_patch(case_contract):
    tip=case_contract['tip_m'];ell=float(case_contract['ell_m'])
    return [dict(track_id='track_notch',parent_id=None,centre=list(tip),raw_position=list(tip),
                 angle=0.,angle_rad=0.,raw_angle=0.,radius=4*ell,mode='polar',ambiguous=False,
                 cut_safe=True,role='geometric_notch_anchor')]


def validate_case_patch_cuts(points,tri,damage,geometry,*,threshold=.5):

    interp=_interpolator(points,tri,damage);result=copy.deepcopy(list(geometry))
    for patch in result:
        angle=float(patch.get('angle_rad',patch.get('angle',0.)));axis=np.array([math.cos(angle),math.sin(angle)])
        ray=np.asarray(patch['centre'])-np.linspace(.1,.95,18)[:,None]*float(patch['radius'])*axis
        raw=interp(ray[:,0],ray[:,1]);mask=np.ma.getmaskarray(raw);value=np.ma.filled(raw,np.nan).astype(float)
        inside=value[~mask];safe=bool(np.all(inside>=threshold)) if len(inside) else True
        patch['cut_min_damage_inside']=None if not len(inside) else float(inside.min())
        patch['cut_void_fraction']=float(mask.mean());patch['cut_safe']=safe
        patch['mode']='polar' if safe and not patch.get('ambiguous') else 'cartesian'
    return result


def update_case_geometry(points,tri,damage,case_contract,*,step,previous_observer=None,previous_geometry=None):

    ell=float(case_contract['ell_m']);tip=case_contract['tip_m']
    observed=update_tracks(points,tri,damage,previous=previous_observer,ell=ell,step=step,seed=tip,spacing=ell/4)
    candidates=observed.get('patches') or initial_patch(case_contract)


    if observed.get('patches') and not (previous_observer or {}).get('tracks') and previous_geometry and len(observed['patches'])==1:
        old_id=observed['patches'][0]['track_id'];new_id=previous_geometry[0]['track_id']
        def replace(value):
            if isinstance(value,dict):return {k:replace(v) for k,v in value.items()}
            if isinstance(value,list):return [replace(v) for v in value]
            return new_id if value==old_id else value
        observed=replace(observed);candidates=observed['patches']
    if observed.get('uncovered_tracks'):raise ValueError('COVERAGE_RESOURCE_LIMIT')
    checked=validate_case_patch_cuts(points,tri,damage,candidates)
    frozen=freeze_geometry(checked,previous_geometry,ell=ell,cartesian_qualified=True)
    frozen=validate_case_patch_cuts(points,tri,damage,frozen)
    if any(p['mode']=='cartesian' for p in frozen):


        mode='CARTESIAN_FALLBACK_REQUIRED'
    else:mode='POLAR_READY'
    return frozen,observed,{'status':mode,'patch_count':len(frozen),'root_seed_m':list(tip),
                            'source':'committed method damage only; no reference field/event'}
