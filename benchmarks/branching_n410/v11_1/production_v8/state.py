import copy
import numpy as np
from .n410_cheby import units


def acceleration(u,parent,dt):return (2*u-5*parent['displacement']+4*parent['previous_displacement_1']-parent['previous_displacement_2'])/(dt*dt)
def predictor(parent):return (5*parent['displacement']-4*parent['previous_displacement_1']+parent['previous_displacement_2'])/2
def advance(parent,u,d,psi,dt):
    if not np.isclose(dt,units.DT_SI,rtol=1e-14,atol=0):raise ValueError('DT_STARTUP_MISMATCH')
    s={k:(v.copy() if isinstance(v,np.ndarray) else copy.deepcopy(v)) for k,v in parent.items()}
    s.update(step=parent['step']+1,time_s=(parent['step']+1)*dt,status='ADVANCED',units='SI',phase='POST_DISPLACEMENT_H_COMMIT')
    s['previous_displacement_3']=parent['previous_displacement_2'].copy();s['previous_displacement_2']=parent['previous_displacement_1'].copy();s['previous_displacement_1']=parent['displacement'].copy()
    s['displacement']=np.asarray(u).reshape(-1,2).copy();s['damage']=d.copy();s['history']=np.maximum(parent['history'],psi);s['current_driving']=psi.copy()
    s['predictor']=predictor(parent);s['velocity']=(3*s['displacement']-4*parent['displacement']+parent['previous_displacement_1'])/(2*dt)
    s['acceleration']=acceleration(s['displacement'],parent,dt)
    return s

def verify_commit(parent,state,psi,*,reconstruction_error,model_finite=True,phase_kkt=True):
    fixed=np.asarray(parent['fixed']);u=state['displacement'].reshape(-1);old=parent['displacement'].reshape(-1)
    if not all(np.isfinite(x).all() for x in state.values() if isinstance(x,np.ndarray)):raise ValueError('NONFINITE_STATE')
    if not model_finite:raise ValueError('NONFINITE_MODEL')
    if not phase_kkt:raise ValueError('PHASE_KKT_FAILED')
    if np.max(np.abs(u[fixed]-old[fixed]),initial=0)>1e-12:raise ValueError('DIRICHLET_LEAK')
    if np.any(state['damage']<parent['damage']) or np.any(state['damage']>1) or np.any(state['damage']<0):raise ValueError('DAMAGE_IRREVERSIBILITY')
    if not np.array_equal(state['history'],np.maximum(parent['history'],psi)):raise ValueError('H_FINAL_PSI_MISMATCH')
    if reconstruction_error>1e-11:raise ValueError('REPRESENTATION_MISMATCH')
    if state['step']!=parent['step']+1 or not np.isclose(state['time_s'],state['step']*units.DT_SI,rtol=1e-14,atol=0):raise ValueError('TIME_LAYER_MISMATCH')
    for current,previous in (('previous_displacement_1','displacement'),('previous_displacement_2','previous_displacement_1'),('previous_displacement_3','previous_displacement_2')):
        if not np.array_equal(state[current],parent[previous]):raise ValueError('HISTORY_SHIFT_MISMATCH')
    return {'finite':True,'boundary':True,'irreversible':True,'H_final_psi':True,'history_shift':True,'reconstruction_error':float(reconstruction_error),'phase_kkt':True,'classical_displacement_writeback':False}
