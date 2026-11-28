import numpy as np

def validate_calibration(calibration):
    count=calibration.get('committed_count',0);samples=calibration.get('energy_first5',[]);first=calibration.get('first_res_rel')
    if type(count) is not int or count<0 or len(samples)!=min(count,5):raise ValueError('invalid calibration state')
    if not np.isfinite(samples).all() or any(x<0 for x in samples):raise ValueError('invalid calibration samples')
    if count and (first is None or not np.isfinite(first) or first<0):raise ValueError('invalid first residual')
    if not count and first is not None:raise ValueError('uncommitted first residual')
    recent=calibration.get('energy_recent10',[])
    if len(recent)>min(count,10) or (count and 'energy_recent10' in calibration and len(recent)!=min(count,10)):raise ValueError('invalid rolling energy history')
    if not np.isfinite(recent).all() or any(x<0 for x in recent):raise ValueError('invalid rolling energy samples')
    recent_r=calibration.get('res_rel_recent10',[])
    if len(recent_r)>min(count,10) or (count and 'res_rel_recent10' in calibration and len(recent_r)!=min(count,10)):raise ValueError('invalid rolling residual history')
    if not np.isfinite(recent_r).all() or any(x<0 for x in recent_r):raise ValueError('invalid rolling residual samples')

def energy_balance(current,parent,delta_work):
    total=sum(current[k] for k in ('K','Psi','Gamma'))
    prior=sum(parent[k] for k in ('K','Psi','Gamma'))
    residual=total-prior-delta_work;den=max(total,abs(current['W']))
    normalized=abs(residual)/den if den>0 else (0. if residual==0 else float('inf'))
    return dict(residual=float(residual),denominator=float(den),normalized=float(normalized))

def cum_bal_from_components(components):

    W=float(components['W'])
    if not np.isfinite(W) or W<=0:
        return None
    val=(W-float(components['K'])-float(components['Psi'])-float(components['Gamma']))/W
    return float(val)

def assess_candidate(u,d,H,*,parent_d,parent_H,fixed,res_rel,balance,calibration,elapsed,energies,phase_converged=True,coupled=False):
    u=np.asarray(u).ravel();d=np.asarray(d);H=np.asarray(H)
    values=np.asarray(list(energies.values())+[res_rel,balance['normalized']],dtype=float)
    checks=dict(finite=bool(all(np.isfinite(x).all() for x in (u,d,H,values))),
        hard_boundary=bool(np.all(u[np.asarray(fixed,dtype=int)]==0)),
        irreversible=bool(np.all(d-np.asarray(parent_d)>=-1e-12) and np.all(H-np.asarray(parent_H)>=-1e-12*float(np.max(parent_H,initial=0)))),
        phase_converged=bool(phase_converged),step_time=bool(elapsed<=21600))
    recent=calibration.get('energy_recent10',[])
    recent_r=list(calibration.get('res_rel_recent10',[]))
    validate_calibration(calibration)
    n_r=len(recent_r)
    residual_limit=None if n_r<3 else float(5*np.median(recent_r))

    checks['residual_growth']=bool(n_r<3 or res_rel<=residual_limit)

    energy_limit=max(5*float(np.median(recent)),1e-3) if len(recent)>=3 else None
    checks['energy_balance']=bool(not coupled or energy_limit is None or balance['normalized']<=energy_limit)
    cum_bal=cum_bal_from_components(energies)
    energy_cumulative_warn=bool(cum_bal is not None and abs(cum_bal)>0.03)
    checks['energy_cumulative']=bool(cum_bal is None or abs(cum_bal)<=0.05)
    reasons={'finite':'NONFINITE','hard_boundary':'HARD_BOUNDARY','irreversible':'IRREVERSIBILITY','phase_converged':'PHASE_ACTIVE_SET_ERROR',
             'step_time':'STEP_RESOURCE_CAP','residual_growth':'RESIDUAL_SPIKE_5X','energy_balance':'ENERGY_SPIKE_5X',
             'energy_cumulative':'ENERGY_CUMULATIVE_5PCT'}
    bad=next((reasons[k] for k,v in checks.items() if not v),None)
    return dict(passed=bad is None,reason=bad or 'V22_2_PHYSICAL_PASS',checks=checks,energy_limit=energy_limit,
                residual_limit=residual_limit,residual_n=n_r,residual_median=None if n_r<3 else float(np.median(recent_r)),
                cum_bal=cum_bal,energy_cumulative_warn=energy_cumulative_warn,
                old_tau_gate_role='RECORD_ONLY',training_converged='A0_REGISTERED_400_UPDATES_NOT_A_CONVERGENCE_CLAIM')

def committed_calibration(calibration,res_rel,balance):
    validate_calibration(calibration)
    if not np.isfinite([res_rel,balance['normalized']]).all():raise ValueError('nonfinite calibration')
    count=calibration.get('committed_count',0)
    samples=list(calibration.get('energy_first5',[]));recent=list(calibration.get('energy_recent10',[]))
    recent_r=list(calibration.get('res_rel_recent10',[]))
    if count<5:samples.append(float(balance['normalized']))
    recent=(recent+[float(balance['normalized'])])[-10:]
    recent_r=(recent_r+[float(res_rel)])[-10:]
    return dict(committed_count=count+1,first_res_rel=float(res_rel) if count==0 else calibration['first_res_rel'],
                energy_first5=samples,energy_recent10=recent,res_rel_recent10=recent_r)

def budget_allows(remaining,recent_costs):
    if remaining<0 or not recent_costs or not np.isfinite(recent_costs).all() or min(recent_costs)<0:raise ValueError('invalid resource ledger')
    need=float(np.percentile(recent_costs[-6:],75)*1.25+1800)
    return dict(allowed=remaining>=need,required_seconds=need,remaining_seconds=remaining)
