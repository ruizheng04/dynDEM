import copy,json,hashlib
DEFAULT={
 'seed':20261003,'dt_us':.1,'ramp_us':20.,'amplitude_um':2.,'ell_mm':.5,
 'material':{'E_pa':32e9,'nu':.2,'density_kg_m3':2450.,'gc_n_m':3.,'residual_stiffness':1e-7},
 'network':{'degree':5,'width_scale':1.,'fixed_root':True,'moving_tip':True,'side':True},
 'training':{'updates':400,'trained_rounds':3,'learning_rate':1e-5,'objective_scale':1e6},
 'mesh':{'scale':1.,'initial_refinement':'tip','adaptive':True,'node_cap':180000,'max_passes':6},
 'solver':{'route':'ritz_trained_increment','round_cap':20,'coupling_limit':1e-4,'rank_cutoff':1e-12,
           'phase_max_iter':600,'phase_multiplier_rtol':1e-14,'energy_policy':'record'},
 'resources':{'threads':2,'wall_hours':.25,'stop_at_completion':False,'maximum_until_us':60.}}
def merge(a,b):
    out=copy.deepcopy(a)
    for k,v in b.items():out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else copy.deepcopy(v)
    return out
def validate(c):
    for k in ('dt_us','ramp_us','amplitude_um','ell_mm'):
        if not isinstance(c[k],(int,float)) or c[k]<=0:raise ValueError('positive '+k+' required')
    n=c['network'];t=c['training'];s=c['solver'];m=c['mesh']
    if type(c['seed']) is not int or type(n['degree']) is not int or not 1<=n['degree']<=12:raise ValueError('seed/degree')
    if not .03125<=n['width_scale']<=2:raise ValueError('width_scale range')
    if s['route'] not in ('ritz_trained_increment','direct'):raise ValueError('solver route')
    if s['energy_policy'] not in ('strict','record'):raise ValueError('energy_policy')
    if m['initial_refinement'] not in ('tip','global','none') or m['scale']<=0:raise ValueError('mesh policy')
    if type(t['updates']) is not int or t['updates']<0 or not 1<=t['trained_rounds']<=s['round_cap']<=20:raise ValueError('training budget')
    if s['rank_cutoff']!=1e-12:raise ValueError('unregistered rank cutoff')
    if not 200<=s['phase_max_iter']<=1000 or s['phase_multiplier_rtol'] not in (1e-14,1e-12,1e-10):raise ValueError('phase numerical budget')
    if s['coupling_limit']!=1e-4:raise ValueError('coupling acceptance must remain registered')
    return c
def load(path):return validate(merge(DEFAULT,json.loads(open(path,encoding='utf-8-sig').read())))
def digest(c):return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()
