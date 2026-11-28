"""Normalized real-time Houbolt; copied formula provenance, independent KW closure."""
import math
import numpy as np
CURRENT=None
def derivative_weights(times,order):
 times=np.asarray(times,dtype=np.float64)
 if times.ndim!=1 or len(times)<=order or not np.isfinite(times).all() or not np.all(np.diff(times)<0):raise ValueError('INVALID_REAL_TIME_NODES')
 scale=times[0]-times[1];nodes=(times-times[0])/scale
 V=np.array([nodes**k for k in range(len(times))]);rhs=np.zeros(len(times));rhs[order]=math.factorial(order)
 weights=np.linalg.solve(V,rhs)/scale**order
 if not np.isfinite(weights).all():raise ValueError('NONFINITE_TIME_COEFFICIENTS')
 return weights
def coefficients(new_time,parent_times):
 old=np.asarray(parent_times,dtype=np.float64)
 if old.shape!=(3,):raise ValueError('THREE_REAL_PRECEDING_TIMES_REQUIRED')
 times=np.r_[float(new_time),old];a=derivative_weights(times,2);v=derivative_weights(times[:3],1)
 if not a[0]>0:raise ValueError('NONPOSITIVE_INERTIA_COEFFICIENT')
 return {'method':'KW_NORMALIZED_REAL_TIME_HOUBOLT_V1','time_nodes_s':times.tolist(),'acceleration':a.tolist(),'velocity':v.tolist(),'inertial_coefficient':float(a[0]),'actual_dt_s':float(times[0]-times[1])}
def set_current(co):
 global CURRENT
 CURRENT=co
def predictor(state,co=None):
 co=co or CURRENT
 if co is None:raise ValueError('TIME_CONTRACT_NOT_INITIALIZED')
 old=[state['displacement'],state['previous_displacement_1'],state['previous_displacement_2']]
 return -sum(w*u for w,u in zip(co['acceleration'][1:],old))/co['acceleration'][0]
def advance_history(old,u,d,H,driving,dt):
 co=CURRENT
 if co is None or abs(co['actual_dt_s']-dt)>1e-15:raise ValueError('TIME_CONTRACT_DT_MISMATCH')
 values=[u,old['displacement'],old['previous_displacement_1'],old['previous_displacement_2']]
 return dict(displacement=np.array(u,copy=True),damage=np.array(d,copy=True),history=np.array(H,copy=True),current_driving=np.array(driving,copy=True),predictor=predictor(old,co),velocity=sum(w*v for w,v in zip(co['velocity'],values[:3])),acceleration=sum(w*v for w,v in zip(co['acceleration'],values)),previous_displacement_1=values[1].copy(),previous_displacement_2=values[2].copy(),previous_displacement_3=values[3].copy())
def displacement_system(data,p,damage):
 from pure_physics_v1 import displacement_matrices
 co=p.get('time_coefficients')
 if co is None:raise ValueError('OPERATOR_REQUIRES_REAL_TIME_CONTRACT')
 a0=co['acceleration'][0]
 # The assembler returns K/M/A with geometric M (density is multiplied once).
 # Effective assembly h gives exactly this positive a0; metadata dt is real h.
 pp={k:p[k] for k in ('lame_lambda','lame_mu','density','residual_stiffness')};pp['dt']=np.sqrt(2/a0)
 K,M,A=displacement_matrices(data['points'],data['triangles'],damage,**pp)
 A=K+p['density']*a0*M
 b=p['density']*a0*(M@predictor(data,co).reshape(-1))+data['force']
 return A,b,M.diagonal()
def parent_coefficients(history_times):
 t=list(history_times)
 return coefficients(t[-1],t[-2::-1][:3])
def fixed_coefficients(dt,history_times):
 return {'method':'INHERITED_EXACT_FIXED_HOUBOLT','time_nodes_s':list(reversed(history_times)),'acceleration':(np.array([2.,-5.,4.,-1.])/dt**2).tolist(),'velocity':(np.array([3.,-4.,1.])/(2*dt)).tolist(),'inertial_coefficient':2/dt**2,'actual_dt_s':dt}
def check_committed_derivatives(fields,history_times,co=None):
 co=co or parent_coefficients(history_times);names=['displacement','previous_displacement_1','previous_displacement_2','previous_displacement_3'];checks={}
 for name,weights in [('velocity',co['velocity']),('acceleration',co['acceleration'])]:
  vals=[fields[k] for k in names[:len(weights)]];reconstructed=sum(w*u for w,u in zip(weights,vals));bound=64*np.finfo(float).eps*sum(abs(w)*abs(u) for w,u in zip(weights,vals))+np.finfo(float).tiny
  error=abs(reconstructed-fields[name]);passed=bool(np.all(error<=bound))
  checks[name]={'passed':passed,'max_absolute_error':float(error.max()),'max_forward_bound':float(bound.max())}
  if not passed:raise ValueError('COMMITTED_HISTORY_DERIVATIVE_CONTRACT:'+name)
 return checks
