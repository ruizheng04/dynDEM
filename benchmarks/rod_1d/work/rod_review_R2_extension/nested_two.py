from .common import *
from . import diagnostic as d
from . import core as c
from . import phase_gate as pg
import torch,copy,traceback,faulthandler
from .native import compare
faulthandler.enable(all_threads=True)
def identity():return sha(Path(__file__))+sha(Path(c.__file__))+sha(Path(d.__file__))+sha(Path(pg.__file__))
def parent_pack(q):return {k:q[k] for k in ('step','x','ds','U','state','direct','model','optimizer','head','source_sha256','config')}
from .nested import nested_current as first_current
def nested_current(x,parent,trial,model,U,ds,oldhead):
 first,checks,head=first_current(x,parent,trial,model,U,ds,oldhead)
 M,K=c.matrices(x,c.degrade(first['d']));A=K+2*M/ds**2;b=M@(5*parent['hist'][0]-4*parent['hist'][1]+parent['hist'][2])/ds**2;anchor=parent['hist'][0];Z=head['Q_extended']
 second,extra,arrays=d.correction(x,parent,first,model,U,ds,(M,K,A,b,anchor,Z,first['hist'][0],None,0))
 assert extra['old_basis_retained_exact'] and np.array_equal(arrays['Q_extended'][:,:Z.shape[1]],Z)
 checks['first_pass_checks']=dict(checks);checks['second_pass_checks']=extra;checks['correction_passes']=2;checks['new_rank']=extra['new_rank'];checks['potential_change_stable_increment_ND']+=extra['potential_change_stable_increment_ND'];checks['Galerkin_relative']=extra['Galerkin_relative']

 checks['second_pass_checks']['constant_mode_projection_relative_is_valid']=False
 Z=arrays['Q_extended'];coef=np.linalg.solve(Z.T@(A@Z),Z.T@(b-A@anchor))
 return second,checks,{'Q_extended':Z,'coefficients':coef,'centers_nd':arrays['centers'],'first_pass_head':head,'anchor_is_current_hist1':True}
def run_nested2(name,dt_ns,target_ns,deadline,updates=2,*,explicit_stop=False):
 setup();folder=OUT/name;folder.mkdir(exist_ok=True);cp=folder/'checkpoint.pt';source=identity();x=np.linspace(0,1,2001);U=15e-6;ds=dt_ns*1e-9/c.T;target=round(target_ns/dt_ns);started=time.time();q=None
 if cp.exists():
  q=torch.load(cp,weights_only=False);assert q['source_sha256']==source and q['ds']==ds and q['config']['updates']==updates
 else:
  model=d.ResidualK5();opt=torch.optim.Adam(model.parameters(),lr=2e-4);q={'step':0,'x':x,'U':U,'ds':ds,'state':c.initialize(x,U,ds),'direct':c.initialize(x,U,ds),'model':model.state_dict(),'optimizer':opt.state_dict(),'head':None,'source_sha256':source,'rows':[],'fields':[],'residual_vectors':[],'config':{'name':name,'h_um':2.5,'dt_ns':dt_ns,'updates':updates,'seed':20261006,'phase':'Primal-dual active set','t0':'weak free release Taylor negative histories; H=d=v=0','physical_changes':False,'ritz_correction':'two fixed same-current-step own-residual frozen-Q nested passes; Adam unchanged','reference_in_training':False},'started_epoch':started}
 model,opt=d.model_from(q);c.phase=pg.phase;pg.context.clear();pg.context.update(arm=name)
 status={'status':'RUNNING','pid':os.getpid(),'create_epoch':psutil.Process().create_time(),'arm':name,'target_step':target,'deadline_epoch':deadline,'threads':torch.get_num_threads(),'priority':'BELOW_NORMAL','cuda_initialized':torch.cuda.is_initialized(),'device':str(next(model.parameters()).device),'source_sha256':source,'resume_command':'python release_bar.py --target-ns <target> --wall-seconds <limit>'}
 snapshots={round(t/dt_ns) for t in range(200,351,10)}
 def commit(reason):
  q.update(model=model.state_dict(),optimizer=opt.state_dict());atomic_torch(cp,q);status.update(status=reason,last_committed=q['step'],time_s=q['step']*ds*c.T,updated_epoch=time.time(),checkpoint_sha256=sha(cp),resources=resource());atomic(folder/'STATUS.json',status)
 commit('RUNNING');saved=time.time();reason='TARGET_REACHED'
 try:
  while q['step']<target:
   stop_epoch=deadline if explicit_stop else min(deadline,stop())
   if time.time()>=stop_epoch-120:reason='STAGE_OR_TOTAL_BUDGET_BOUNDARY';break
   if psutil.virtual_memory().available<4*2**30:reason='RESOURCE_BELOW_4GIB';break
   parent=q['state'];tic=time.perf_counter();model.discover(x,parent);trial,nr,oldhead=c.advance(x,parent,U,ds,model,opt,updates=updates)
   base_wall=time.perf_counter()-tic;new,checks,head=nested_current(x,parent,trial,model,U,ds,oldhead);neural_wall=time.perf_counter()-tic
   Mown,Kown=c.matrices(x,c.degrade(new['d']));bown=Mown@(5*parent['hist'][0]-4*parent['hist'][1]+parent['hist'][2])/ds**2;rnew=Kown@new['hist'][0]+Mown@new['a']
   nr.update(energy=c.energies(x,new,Mown,Kown,U),residual_rel=float(np.linalg.norm(rnew)/max(np.linalg.norm(bown),1e-30)),Hnext_sha256=hashlib.sha256(new['H'].tobytes()).hexdigest(),strain_peak_abs=float(abs(np.diff(new['hist'][0])/np.diff(x)*U/c.L).max()),mean_displacement_m=float(np.ones(len(x))@(Mown@new['hist'][0])*U),momentum=float(np.ones(len(x))@(Mown@new['v'])),nested=checks,baseline_core_wall_s=base_wall)

   direct,dr,_=c.advance(x,q['direct'],U,ds);metric,r=d.metrics(x,parent,new,direct,U,ds);step=q['step']+1
   q.update(step=step,state=new,direct=direct,head=head);q['rows'].append({'step':step,'time_s':step*ds*c.T,'neural':nr,'diagnostics':metric,'direct':dr,'neural_wall_s':neural_wall});q['residual_vectors'].append(r.copy()*c.E*U/c.L)
   if step%round(2/dt_ns)==0:q['fields'].append({'time_s':step*ds*c.T,'u':new['hist'][0].copy()*U,'d':new['d'].copy(),'direct_u':direct['hist'][0].copy()*U,'direct_d':direct['d'].copy(),'v_m_per_s':new['v'].copy()*U/c.T,'H_Pa':new['H'].copy()})
   if step in snapshots:
    q.update(model=model.state_dict(),optimizer=opt.state_dict());p=folder/'parents'/f'step_{step:06d}.pt';p.parent.mkdir(exist_ok=True);atomic_torch(p,parent_pack(q));atomic(folder/'PARENTS_INDEX.json',{'planned_steps':sorted(snapshots),'available':[str(z) for z in sorted(p.parent.glob('*.pt'))]})
   if sum(nr['energy'].values())/24750>1.15 or sum(nr['energy'].values())/24750<.85:reason='ENERGY_DEFECT_EXCEEDS_15_PERCENT';break
   if step%100==0 or time.time()-saved>=600:commit('RUNNING');saved=time.time()
  commit('COMPLETED' if reason=='TARGET_REACHED' else 'STOPPED')
 except Exception as exc:
  reason=str(exc);atomic_torch(folder/'LAST_LEGAL_PARENT.pt',parent_pack(q));status['traceback']=traceback.format_exc();commit('FAILED')
 finally:
  status.update(exit_reason=reason,exit_epoch=time.time());atomic(folder/'STATUS.json',status)
  atomic(folder/'SCALARS.json',{'rows':q['rows'],'config':q['config'],'time_s':q['step']*ds*c.T,'step':q['step'],'source_sha256':source,'wall_since_this_call_s':time.time()-started,'phase_extensions':pg.extensions})
  np.savez_compressed(folder/'RESIDUAL_VECTORS.npz',time_s=np.array([z['time_s'] for z in q['rows']]),x_m=x*c.L,weak_force_Pa=np.array(q['residual_vectors']))
 return status
