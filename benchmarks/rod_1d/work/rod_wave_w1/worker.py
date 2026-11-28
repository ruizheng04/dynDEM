"""W1 fixed AT2 pre-damage, constant mass; independent learned K5/Ritz/Houbolt.
Nondimensional x/L, t/(L/c), u/U0. Dynamic references never enter neural_step.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
THREADS=int(os.environ.get('ROD_W1_THREADS','2'))
os.environ['OMP_NUM_THREADS']=str(THREADS);os.environ['MKL_NUM_THREADS']=str(THREADS)
import sys,time,json,hashlib,argparse,traceback,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import psutil
proc=psutil.Process()
if os.name == 'nt': proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import numpy as np
import torch
from torch import nn
from scipy.sparse import diags
from scipy.sparse.linalg import factorized
from cheby_layer import ChebyLayer
torch.set_num_threads(THREADS);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float64)
OUT=ROOT/'outputs/rod_wave_w1';OUT.mkdir(parents=True,exist_ok=True)
L=.005;E=275e9;RHO=2750.;C=(E/RHO)**.5;T=L/C;U=5e-9;TP=.1;ELL=.0002;GC=200.;KAPPA=1e-7
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,obj):
 temp=Path(str(path)+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');os.replace(temp,path)
def budget():
 p=OUT/'BUDGET.json'
 if not p.exists():
  now=time.time();atomic_json(p,{'first_numerical_start_epoch':now,'compute_stop_epoch':now+6600,'hard_stop_epoch':now+7200,'total_wall_cap_s':7200,'save_reserve_s':600,'automatic_extension':False})
 return json.loads(p.read_text())
def load(s):
 q=np.clip(s/TP,0,1);return q**3*(10+q*(-15+6*q))
def mesh(base_h_um=2.5,ratio=1.03):
 # Static damage physics determines mesh: resolve ell*sqrt(kappa), not a dynamic answer.
 a=ELL*np.sqrt(KAPPA)/10/L;join=ELL/L
 distances=[a]
 while distances[-1]*ratio<join:distances.append(distances[-1]*ratio)
 base=np.linspace(0,1-join,round((L-ELL)/(base_h_um*1e-6))+1)
 return np.r_[base,1-np.array(distances[::-1]),1.]
def mass_stiffness(x,element_g=None):
 h=np.diff(x);g=np.ones(len(h)) if element_g is None else element_g
 md=np.zeros(len(x));kd=np.zeros(len(x));md[:-1]+=h/3;md[1:]+=h/3;kd[:-1]+=g/h;kd[1:]+=g/h
 return diags([h/6,md,h/6],[-1,0,1],format='csc'),diags([-g/h,kd,-g/h],[-1,0,1],format='csc')
def static_damage(x):
 M,K=mass_stiffness(x);ell=ELL/L;D=M/ell+ell*K
 d=np.empty(len(x));d[-1]=1;d[:-1]=factorized(D[:-1,:-1])(-D[:-1,-1].toarray().ravel())
 analytic=np.exp(-(1-x)/ell)*(1+np.exp(-2*x/ell))/(1+np.exp(-2/ell))
 a=1-d[:-1];b=1-d[1:];g=(a*a+a*b+b*b)/3+KAPPA
 assert np.min(d)>=0 and np.max(d)<=1
 return d,g,analytic,D
def apply(diag,off,v):
 result=diag[:,None]*v if v.ndim==2 else diag*v;result=result.clone()
 result[:-1]+=off[:,None]*v[1:] if v.ndim==2 else off*v[1:];result[1:]+=off[:,None]*v[:-1] if v.ndim==2 else off*v[:-1]
 return result
class RodK5(nn.Module):
 def __init__(self):
  super().__init__();torch.manual_seed(20261006)
  self.hidden=nn.Sequential(ChebyLayer(1,12,5),ChebyLayer(12,12,5))
  self.local=nn.Sequential(ChebyLayer(1,8,5),ChebyLayer(8,8,5))
  self.register_buffer('centers',torch.linspace(0,1,20))
  self.register_buffer('scales',torch.logspace(np.log10(ELL*np.sqrt(KAPPA)/L),np.log10(4*ELL/L),10))
 def features(self,x):
  z=(x[:,None]-self.centers)/.07;global_B=(self.hidden(z.reshape(-1,1)).reshape(len(x),20,12)*torch.exp(-z*z)[:,:,None]).reshape(len(x),-1)
  z=(x[:,None]-1)/self.scales;local_B=(self.local(z.reshape(-1,1)).reshape(len(x),10,8)*torch.exp(-z*z)[:,:,None]).reshape(len(x),-1)
  return torch.cat((global_B,local_B),dim=1)*(x/(x+.02))[:,None]
def ritz(B,anchor,b,ad,ao):
 Q,sv,Vh=torch.linalg.svd(B[1:],full_matrices=False);keep=sv>sv[0]*1e-8
 Q=torch.cat((torch.zeros((1,int(keep.sum()))),Q[:,keep]),dim=0);G=Q.T@apply(ad,ao,Q)
 q=torch.linalg.solve(G,Q.T@(b-apply(ad,ao,anchor)));head=(Vh[keep].T/sv[keep])@q
 return anchor+Q@q,int(keep.sum()),head
def neural_step(model,opt,hist,g,ds,md,mo,ad,ao,x,fullad,fullao):
 lift=torch.full_like(x,g);anchor=hist[0]-hist[0][0];b=apply(md,mo,(5*hist[0]-4*hist[1]+hist[2])/ds**2)-apply(fullad,fullao,lift);b=b.clone();b[0]=0
 for _ in range(2):
  B=model.features(x)
  with torch.no_grad():_,rank,head=ritz(B,anchor,b,ad,ao)
  trial=anchor+B@head.detach();loss=(.5*trial@apply(ad,ao,trial)-trial@b)/(1+abs(float(trial.detach()@b)))
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 with torch.no_grad():
  B=model.features(x);z,rank,head=ritz(B,anchor,b,ad,ao);r=apply(ad,ao,z)-b;r[0]=0
  res=float(torch.linalg.vector_norm(r)/max(float(torch.linalg.vector_norm(b)),1e-15))
 return z+lift,rank,res,head
def setup(h,ratio,dt):
 xn=mesh(h,ratio);d,g,da,D=static_damage(xn);M,K=mass_stiffness(xn,g);ds=dt*1e-9/T;A=K+2*M/ds**2
 return xn,d,g,da,D,M,K,ds,A
def verify():
 budget();x,d,g,da,D,M,K,ds,A=setup(2.5,1.03,.078125)
 assert abs(M.sum()-1)<1e-14 and np.max(abs(K@np.ones(len(x))))<1e-7
 backward=np.linalg.norm((D@d)[:-1])/np.linalg.norm((abs(D)@abs(d))[:-1]);assert backward<1e-12 and d[-1]==1
 assert np.max(abs(d-da))<1e-4
 h=np.diff(x);energy=GC/2*float(d@(D@d));assert abs(energy-GC/2*np.tanh(L/ELL))<.05
 assert abs(x@(K@x)-np.sum(g*h))<1e-8
 M0,K0=mass_stiffness(x);assert np.array_equal(M.data,M0.data)
 q=np.array([-1/np.sqrt(3),1/np.sqrt(3)]);dg=(1-q[:,None])/2*d[:-1]+(1+q[:,None])/2*d[1:];exact=np.mean((1-dg)**2+KAPPA,axis=0)
 assert np.max(abs(exact-g))<5e-16
 dt=.01;t=.3;v=[(t-j*dt)**2 for j in range(4)];assert abs((2*v[0]-5*v[1]+4*v[2]-v[3])/dt**2-2)<1e-11
 atomic_json(OUT/'VERIFICATION.json',{'status':'PASS','nodes':len(x),'static_damage_max_error':float(np.max(abs(d-da))),'static_weak_backward_error':float(backward),'static_weak_absolute_residual':float(np.max(abs((D@d)[:-1]))),'static_AT2_fracture_energy_J_per_m2':energy,'expected_energy':GC/2*np.tanh(L/ELL),'damage_right':float(d[-1]),'left_natural_weak_residual':float((D@d)[0]),'kappa':KAPPA,'mass_degradation':False,'stiffness_quadrature':'exact integral of squared P1 damage (2 Gauss equivalent)','min_element_um':float(np.min(h)*L*1e6),'checks':['AT2 stationary weak equation','cosh analytical profile','right damage 1 left natural','constant consistent mass','exact stiffness integration','rigid displacement','linear displacement energy','consistent zero Houbolt startup']})
 np.savez(OUT/'STATIC_PROFILE.npz',x_m=x*L,damage=d,analytic_damage=da,g_element=g)
 print('W1 static damage / assembly / Houbolt verification PASS',flush=True)
def run(args):
 bgt=budget();deadline=bgt['compute_stop_epoch'];started=time.time()
 xn,d,g,da,D,M,K,ds,A=setup(args.base_h_um,args.mesh_ratio,args.dt_ns);n=len(xn)-1;x=torch.tensor(xn)
 ad=torch.tensor(A.diagonal());ao=torch.tensor(A.diagonal(1));fd=ad.clone();fo=ao.clone();ad[0]=1;ao[0]=0;md=torch.tensor(M.diagonal());mo=torch.tensor(M.diagonal(1))
 direct=factorized(A[1:,1:]);Ac=A[1:,0].toarray().ravel();model=RodK5();opt=torch.optim.Adam(model.parameters(),lr=2e-4)
 hist=[torch.zeros(n+1) for _ in range(3)];dh=[np.zeros(n+1) for _ in range(3)];rows=[];us=[];dus=[];ss=[];work=dw=reaction=dr=0.;head=torch.zeros(320);v=a=np.zeros(n+1);first=1
 cp=OUT/'checkpoint.pt';source=sha(Path(__file__));damage_hash=hashlib.sha256(d.tobytes()).hexdigest()
 if cp.exists():
  q=torch.load(cp,weights_only=False);assert np.array_equal(q['x'],xn) and q['ds']==ds and q['damage_hash']==damage_hash and q['source_sha256']==source
  model.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);hist=q['hist'];dh=q['dh'];rows=q['rows'];us=q['us'];dus=q['dus'];ss=q['ss'];work=q['work'];dw=q['dw'];reaction=q['reaction'];dr=q['dr'];head=q['head'];v=q['v'];a=q['a'];first=q['step']+1
 status={'status':'RUNNING','pid':os.getpid(),'process_create_epoch':proc.create_time(),'threads':THREADS,'priority':'BELOW_NORMAL','device':'cpu','cuda_initialized':torch.cuda.is_initialized(),'target_step':args.target,'dt_ns':args.dt_ns,'nodes':n+1,'last_committed':first-1,'compute_stop_epoch':deadline,'hard_stop_epoch':bgt['hard_stop_epoch'],'reference_in_training':False,'resume_command':f"$env:ROD_W1_THREADS='{THREADS}'; python work/rod_wave_w1/worker.py --target {args.target} --dt-ns {args.dt_ns} --base-h-um {args.base_h_um} --mesh-ratio {args.mesh_ratio}"}
 atomic_json(OUT/'STATUS.json',status)
 config={'L_m':L,'E_Pa':E,'rho_kg_m3':RHO,'ell_m':ELL,'Gc_J_m2':GC,'kappa':KAPPA,'mass_degradation':False,'fixed_damage':True,'damage_BC':{'right':1,'left':'natural'},'load':{'U0_m':U,'Tp_s':TP*T},'dt_s':ds*T,'base_h_um':args.base_h_um,'mesh_ratio':args.mesh_ratio,'mesh_min_um':float(np.min(np.diff(xn))*L*1e6),'damage_hash':damage_hash,'stiffness_integral':'exact P1 squared degradation average + kappa','phase_energy':'Gc/2*(d^2/ell+ell*d_x^2)','source_sha256':source,'network':'K5 1-12-12 global uniform20 supports + 1-8-8 static-damage-length-derived10 scale supports; physical Adam updates2 and SVD Ritz','K5_parameters':sum(p.numel() for p in model.parameters()),'Ritz_dimension':320,'references_in_training':False,'startup':'zero u/v/a Taylor histories; quintic ramp has zero initial first/second derivatives','W0_reference_read_only':str(ROOT/'outputs/rod_wave_w0/trajectory.npz')}
 atomic_json(OUT/'MANIFEST.json',config)
 resource={'epoch':time.time(),'pid':proc.pid,'priority':proc.nice(),'threads_cap':THREADS,'available_GB':psutil.virtual_memory().available/1e9,'overall_cpu_percent':psutil.cpu_percent(interval=.2),'cuda_initialized':torch.cuda.is_initialized(),'other_workers_modified':False};atomic_json(OUT/'RESOURCE_EVIDENCE.json',resource)
 def commit(step):
  q={'step':step,'x':xn,'d':d,'g':g,'ds':ds,'source_sha256':source,'damage_hash':damage_hash,'model':model.state_dict(),'optimizer':opt.state_dict(),'head':head,'hist':hist,'dh':dh,'v':v,'a':a,'rows':rows,'us':us,'dus':dus,'ss':ss,'work':work,'dw':dw,'reaction':reaction,'dr':dr}
  torch.save(q,OUT/'checkpoint.pt.tmp');os.replace(OUT/'checkpoint.pt.tmp',cp)
  status.update(last_committed=step,time_s=step*ds*T,last_atomic_checkpoint=str(cp),last_checkpoint_sha256=sha(cp),updated_epoch=time.time());atomic_json(OUT/'STATUS.json',status);atomic_json(OUT/'METRICS.json',rows)
 reason='TARGET_REACHED';last=first-1;last_save=time.time();reference_peak_energy=1e-30
 for step in range(first,args.target+1):
  if time.time()>=deadline:reason='TWO_HOUR_WINDOW_SAVE_RESERVE';break
  if (OUT/'STOP_REQUEST.json').exists():reason='COOPERATIVE_STOP_REQUEST';break
  while psutil.virtual_memory().available<8e9 and time.time()<deadline:
   status.update(status='WAITING_RESOURCE',wait_reason='available memory below8GB');atomic_json(OUT/'STATUS.json',status);time.sleep(30)
  if time.time()>=deadline:reason='RESOURCE_WAIT_REACHED_COMPUTE_STOP';break
  status['status']='RUNNING'
  if step%100==1:
   cpu=psutil.cpu_percent(interval=3)
   if cpu>60:
    status.update(resource_action='high CPU observed; fixed thread pool, cooperative pause30s instead of hot thread reconfiguration')
    atomic_json(OUT/'STATUS.json',status);time.sleep(30)
  tic=time.time();s=step*ds;bc=float(load(s));prev=hist[0];u,rank,res,head=neural_step(model,opt,hist,bc,ds,md,mo,ad,ao,x,fd,fo)
  ua=u.numpy();rhs=M@(5*dh[0]-4*dh[1]+dh[2])/ds**2;du=np.empty(n+1);du[0]=bc;du[1:]=direct(rhs[1:]-Ac*bc)
  a=(2*ua-5*hist[0].numpy()+4*hist[1].numpy()-hist[2].numpy())/ds**2;v=(3*ua-4*hist[0].numpy()+hist[1].numpy())/(2*ds);da=(2*du-5*dh[0]+4*dh[1]-dh[2])/ds**2;dv=(3*du-4*dh[0]+dh[1])/(2*ds)
  r=float((K@ua+M@a)[0]);rr=float((K@du+M@da)[0]);delta=bc-float(prev[0]);work+=.5*(reaction+r)*delta;dw+=.5*(dr+rr)*delta;reaction=r;dr=rr
  kin=.5*v@(M@v);pot=.5*ua@(K@ua);dk=.5*dv@(M@dv);dp=.5*du@(K@du);reference_peak_energy=max(reference_peak_energy,dk+dp,dw)
  h=np.diff(xn);eps=np.diff(ua)/h;de=np.diff(du)/h;region=(xn[:-1]+xn[1:])/2>1-4*ELL/L
  # Fixed physical scales + raw norms. Final RMS reference-peak normalization is offline.
  scale=E*U*U/L;err=ua-du;verr=v-dv
  row={'step':step,'time_s':s*T,'rank':rank,'residual_rel':res,'bc_error_m':abs(ua[0]-bc)*U,'damage_change_max':0.,'u_direct_massnorm':float(np.sqrt(max(err@(M@err),0))),'velocity_direct_massnorm':float(np.sqrt(max(verr@(M@verr),0))),'strain_error_energy_norm':float(np.sqrt(max(err@(K@err),0))),'direct_strain_energy_norm':float(np.sqrt(max(du@(K@du),0))),'strain_error_unweighted_rms':float(np.sqrt(np.sum(h*(eps-de)**2))),'strain_peak_abs':float(np.max(abs(eps))*U/L),'direct_strain_peak_abs':float(np.max(abs(de))*U/L),'kinetic_J_per_m2':kin*scale,'elastic_J_per_m2':pot*scale,'work_J_per_m2':work*scale,'direct_kinetic_J_per_m2':dk*scale,'direct_elastic_J_per_m2':dp*scale,'direct_work_J_per_m2':dw*scale,'energy_error_over_running_reference_peak':float(abs(kin+pot-dk-dp)/reference_peak_energy),'zone_kinetic_J_per_m2':float(np.sum(h[region]*(v[:-1][region]**2+v[:-1][region]*v[1:][region]+v[1:][region]**2))/6*scale),'zone_elastic_J_per_m2':float(.5*np.sum(h[region]*g[region]*eps[region]**2)*scale),'wall_s':time.time()-tic}
  assert np.isfinite(ua).all() and np.isfinite(v).all() and row['bc_error_m']==0
  rows.append(row);hist=[u.detach().clone(),hist[0],hist[1]];dh=[du.copy(),dh[0],dh[1]];last=step
  if step%16==0 or step==args.target:us.append(ua.copy());dus.append(du.copy());ss.append(s)
  if step%100==0 or step==args.target or time.time()-last_save>600:
   commit(step);last_save=time.time();print(json.dumps(row),flush=True)
 if rows and status['last_committed']!=last:commit(last)
 if rows:np.savez_compressed(OUT/'trajectory.npz',x_m=xn*L,damage=d,g_element=g,time_s=np.array(ss)*T,neural_u_m=np.array(us)*U,direct_u_m=np.array(dus)*U)
 status.update(status='COMPLETED' if reason=='TARGET_REACHED' else 'STOPPED',exit_reason=reason,exit_epoch=time.time());atomic_json(OUT/'STATUS.json',status)
 if rows:atomic_json(OUT/'SUMMARY.json',{'status':status['status'],'step':last,'time_s':last*ds*T,'wall_s':time.time()-started,'max_energy_norm_error_fixed_incident_strain_peak':max(r['strain_error_energy_norm'] for r in rows)/18.75,'max_residual_rel':max(r['residual_rel'] for r in rows),'fixed_damage':True})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--target',type=int,default=100);p.add_argument('--base-h-um',type=float,default=2.5);p.add_argument('--mesh-ratio',type=float,default=1.03);p.add_argument('--dt-ns',type=float,default=.078125);args=p.parse_args()
 try:
  if args.verify:verify()
  else:run(args)
 except BaseException as exc:
  status=json.loads((OUT/'STATUS.json').read_text()) if (OUT/'STATUS.json').exists() else {}
  status.update(status='FAILED',pid=os.getpid(),exit_reason=str(exc),traceback=traceback.format_exc(),exit_epoch=time.time());atomic_json(OUT/'STATUS.json',status);raise
