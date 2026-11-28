"""Independent W0: learned K5 displacement / incremental-energy Ritz / Houbolt.
All fields nondimensional x/L, t/(L/c), u/U0; SI output explicitly restored.
References are evaluation-only, never passed to neural_step.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import sys,time,json,hashlib,argparse,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import psutil
proc=psutil.Process()
import numpy as np
import torch
from torch import nn
from scipy.sparse import diags
from scipy.sparse.linalg import factorized
from cheby_layer import ChebyLayer
torch.set_num_threads(2);torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)
OUT=ROOT/'outputs/rod_wave_w0';OUT.mkdir(parents=True,exist_ok=True)
L=.005;E=275e9;RHO=2750.;C=(E/RHO)**.5;T=L/C;U=5e-9;TP=.1
def atomic_json(path,obj):
 p=Path(str(path)+'.tmp');p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');os.replace(p,path)
def load(s):
 s=np.clip(s/TP,0,1);return s**3*(10+s*(-15+6*s))
def slope(s):
 q=np.clip(s/TP,0,1);return np.where((s>0)&(s<TP),30*q*q*(q-1)**2/TP,0.)
def analytic(x,s):
 # F(s)=g(s)-F(s-2), u=F(s-x)+F(s+x-2); free-end strain cancels.
 u=np.zeros_like(x);strain=np.zeros_like(x)
 for j in range(int(max(s,0)/2)+2):
  sign=(-1)**j;a=s-x-2*j;b=s+x-2-2*j
  u+=sign*(load(a)+load(b));strain+=sign*(-slope(a)+slope(b))
 return u,strain
def matrices(n):
 h=1/n;md=np.full(n+1,2*h/3);md[[0,-1]]=h/3;mo=np.full(n,h/6)
 kd=np.full(n+1,2/h);kd[[0,-1]]=1/h;ko=np.full(n,-1/h)
 return diags([mo,md,mo],[-1,0,1],format='csc'),diags([ko,kd,ko],[-1,0,1],format='csc')
def apply(diag,off,v):
 out=diag[:,None]*v if v.ndim==2 else diag*v
 out=out.clone();out[:-1]+=off[:,None]*v[1:] if v.ndim==2 else off*v[1:];out[1:]+=off[:,None]*v[:-1] if v.ndim==2 else off*v[:-1]
 return out
class RodK5(nn.Module):
 def __init__(self,tiles=20,width=12):
  super().__init__();torch.manual_seed(20261003)
  self.hidden=nn.Sequential(ChebyLayer(1,width,5),ChebyLayer(width,width,5))
  self.register_buffer('centers',torch.linspace(0,1,tiles));self.width=width
 def features(self,x):
  z=(x[:,None]-self.centers[None,:])/.07
  f=self.hidden(z.reshape(-1,1)).reshape(len(x),-1,self.width)*torch.exp(-z*z)[:,:,None]
  B=f.reshape(len(x),-1);B=B*(x/(x+.02))[:,None];return B
def ritz(B,anchor,b,ad,ao):
 Q,sv,Vh=torch.linalg.svd(B[1:],full_matrices=False)
 keep=sv>sv[0]*1e-8;Q=Q[:,keep];Q=torch.cat((torch.zeros((1,Q.shape[1])),Q),dim=0)
 G=Q.T@apply(ad,ao,Q);q=torch.linalg.solve(G,Q.T@(b-apply(ad,ao,anchor)))
 head=(Vh[keep].T/sv[keep][None,:])@q
 return anchor+Q@q,int(keep.sum()),head

def neural_step(model,opt,hist,g,ds,M,ad,ao,x,fullad,fullao,updates=2):
 lift=torch.full_like(x,g);anchor=hist[0]-hist[0][0];anchor=anchor.clone();anchor[0]=0
 b=apply(M[0],M[1],(5*hist[0]-4*hist[1]+hist[2])/ds**2)-apply(fullad,fullao,lift);b=b.clone();b[0]=0
 for _ in range(updates):
  B=model.features(x)
  with torch.no_grad():sol,rank,head=ritz(B,anchor,b,ad,ao)
  # Optimal output head is recovered from the learned feature span, no target displacement.
  
  trial=anchor+B@head.detach();r=apply(ad,ao,trial)-b
  loss=(.5*trial@apply(ad,ao,trial)-trial@b)/(1+abs(float(trial.detach()@b)))
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 with torch.no_grad():
  B=model.features(x);sol,rank,head=ritz(B,anchor,b,ad,ao);u=sol+lift
  residual=apply(ad,ao,sol)-b;residual[0]=0
  res=float(torch.linalg.vector_norm(residual)/max(float(torch.linalg.vector_norm(b)),1e-15))
  
 return u,rank,res,head
def verify():
 M,K=matrices(100);x=np.linspace(0,1,101)
 assert abs(M.sum()-1)<1e-14 and np.max(abs(K@np.ones(101)))<1e-12
 assert abs(x@(K@x)-1)<1e-12
 ds=.00125;t=.31
 values=[(t-j*ds)**2 for j in range(4)]
 assert abs((2*values[0]-5*values[1]+4*values[2]-values[3])/ds**2-2)<1e-8
 assert abs((3*values[0]-4*values[1]+values[2])/(2*ds)-2*t)<1e-12
 assert all(load(t0)==0 and slope(t0)==0 for t0 in (0,-ds,-2*ds))
 for s in (.5,1.04,2.04,3.):
  u,e=analytic(x,s);assert abs(u[0]-load(s))<1e-12;assert abs(e[-1])<1e-12
 assert analytic(np.array([.9]),.94)[1][0]<0 and analytic(np.array([.9]),1.14)[1][0]>0
 atomic_json(OUT/'VERIFICATION.json',{'status':'PASS','checks':['consistent mass total','rigid mode','linear strain energy','Houbolt quadratic acceleration and velocity','zero Taylor startup histories','analytic Dirichlet','free strain cancellation','incident/reflected strain sign'],'c_m_s':C,'T_s':T})
 print('Structural / Houbolt startup / analytical reflection checks PASS',flush=True)
def run(args):
 started=time.time();budget=OUT/'BUDGET.json'
 if budget.exists():deadline=json.loads(budget.read_text())['deadline_epoch']
 else:
  deadline=started+3600;atomic_json(budget,{'first_numerical_start_epoch':started,'deadline_epoch':deadline,'maximum_total_wall_s':3600})
 n=args.elements;ds=args.dt_ns*1e-9/T;x=torch.linspace(0,1,n+1);M,K=matrices(n);A=K+2*M/ds**2
 ad=torch.tensor(A.diagonal());ao=torch.tensor(A.diagonal(1));mt=(torch.tensor(M.diagonal()),torch.tensor(M.diagonal(1)))
 # exact elimination; changing first row leaves free rows symmetric SPD.
 fullad=ad.clone();fullao=ao.clone();ad[0]=1;ao[0]=0
 solve=factorized(A[1:,1:]);model=RodK5();opt=torch.optim.Adam(model.parameters(),lr=2e-4)
 hist=[torch.zeros(n+1) for _ in range(3)];dh=[np.zeros(n+1) for _ in range(3)];rows=[];us=[];dus=[];ss=[];work=0.;dw=0.;reaction=0.;dr=0.;first=1
 cp=OUT/'checkpoint.pt'
 if cp.exists():
  q=torch.load(cp,weights_only=False);assert q['n']==n and q['ds']==ds
  model.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);hist=q['hist'];dh=q['dh'];rows=q['rows'];us=q['us'];dus=q['dus'];ss=q['ss'];work=q['work'];dw=q['dw'];reaction=q['reaction'];dr=q['dr'];first=q['step']+1
 status={'status':'RUNNING','pid':os.getpid(),'threads':2,'cpu_affinity':proc.cpu_affinity(),'device':'cpu','cuda_initialized':torch.cuda.is_initialized(),'target_step':args.target,'dt_ns':args.dt_ns,'elements':n,'last_committed':first-1,'deadline_epoch':deadline,'resume_command':f'python work/rod_wave_w0/worker.py --target {args.target} --elements {n} --dt-ns {args.dt_ns}','reference_in_training':False}
 atomic_json(OUT/'STATUS.json',status)
 atomic_json(OUT/'MANIFEST.json',{'material':{'L_m':L,'E_Pa':E,'rho_kg_m3':RHO,'c_m_s':C},'load':{'U0_m':U,'Tp_s':TP*T},'dt_s':ds*T,'h_m':L/n,'network':'shared 1-12-12 K5, 20 uniform Gaussian supports, learned coefficients and Ritz head','parameters':sum(p.numel() for p in model.parameters()),'reference_in_training':False,'initial_u_v_a':0,'startup':'zero consistent Taylor negative-time histories; g(0)=g_dot(0)=g_ddot(0)=0','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'budget_deadline':deadline})
 reason='TARGET_REACHED'
 for step in range(first,args.target+1):
  if time.time()>=deadline:reason='ONE_HOUR_BUDGET_EXHAUSTED';break
  if (OUT/'STOP_REQUEST.json').exists():reason='COOPERATIVE_STOP_REQUEST';break
  tic=time.time();s=step*ds;g=float(load(s));prev=hist[0]
  u,rank,res,head=neural_step(model,opt,hist,g,ds,mt,ad,ao,x,fullad,fullao)
  ua=u.numpy();b=M@(5*dh[0]-4*dh[1]+dh[2])/ds**2;du=np.empty(n+1);du[0]=g;du[1:]=solve(b[1:]-A[1:,0].toarray().ravel()*g)
  a=(2*ua-5*hist[0].numpy()+4*hist[1].numpy()-hist[2].numpy())/ds**2;v=(3*ua-4*hist[0].numpy()+hist[1].numpy())/(2*ds)
  da=(2*du-5*dh[0]+4*dh[1]-dh[2])/ds**2;dv=(3*du-4*dh[0]+dh[1])/(2*ds)
  r=float((K@ua+M@a)[0]);rr=float((K@du+M@da)[0]);dg=g-float(prev[0]);work+=.5*(reaction+r)*dg;dw+=.5*(dr+rr)*dg;reaction=r;dr=rr
  kin=.5*v@(M@v);pot=.5*ua@(K@ua);dkin=.5*dv@(M@dv);dpot=.5*du@(K@du)
  au,ae=analytic(x.numpy(),s);eu=np.diff(ua)*n;de=np.diff(du)*n;ax=(x.numpy()[:-1]+x.numpy()[1:])/2;_,ase=analytic(ax,s)
  row={'step':step,'time_s':s*T,'rank':rank,'residual_rel':res,'bc_error_m':abs(ua[0]-g)*U,'u_direct_peaknorm':float(np.sqrt((ua-du)@(M@(ua-du)))),'strain_direct_peaknorm':float(np.sqrt(np.mean((eu-de)**2))/18.75),'u_analytic_peaknorm':float(np.sqrt((ua-au)@(M@(ua-au)))),'strain_analytic_peaknorm':float(np.sqrt(np.mean((eu-ase)**2))/18.75),'kinetic_J_per_m2':kin*E*U*U/L,'elastic_J_per_m2':pot*E*U*U/L,'work_J_per_m2':work*E*U*U/L,'balance_fraction':float((kin+pot-work)/max(abs(work),1e-30)),'direct_balance_fraction':float((dkin+dpot-dw)/max(abs(dw),1e-30)),'wall_s':time.time()-tic}
  assert np.isfinite(ua).all() and np.isfinite(v).all()
  rows.append(row);hist=[u.detach().clone(),hist[0],hist[1]];dh=[du,dh[0],dh[1]]
  if step%16==0 or step==args.target:us.append(ua.copy());dus.append(du.copy());ss.append(s)
  if step%100==0 or step==args.target:
   q={'step':step,'n':n,'ds':ds,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'model':model.state_dict(),'optimizer':opt.state_dict(),'head':head,'hist':hist,'dh':dh,'v':v,'a':a,'rows':rows,'us':us,'dus':dus,'ss':ss,'work':work,'dw':dw,'reaction':reaction,'dr':dr}
   torch.save(q,OUT/'checkpoint.pt.tmp');os.replace(OUT/'checkpoint.pt.tmp',cp)
   status.update(last_committed=step,time_s=s*T,last_atomic_checkpoint=str(cp),last_checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),updated_epoch=time.time());atomic_json(OUT/'STATUS.json',status);atomic_json(OUT/'METRICS.json',rows)
   print(json.dumps(row),flush=True)
 if rows:
  np.savez_compressed(OUT/'trajectory.npz',x_m=x.numpy()*L,time_s=np.array(ss)*T,neural_u_m=np.array(us)*U,direct_u_m=np.array(dus)*U)
 status.update(status='COMPLETED' if reason=='TARGET_REACHED' else 'STOPPED',exit_reason=reason,exit_epoch=time.time(),last_committed=rows[-1]['step'] if rows else 0);atomic_json(OUT/'STATUS.json',status)
 atomic_json(OUT/'SUMMARY.json',{'last_step':rows[-1]['step'],'last_time_s':rows[-1]['time_s'],'max_strain_direct_peaknorm':max(r['strain_direct_peaknorm'] for r in rows),'max_strain_analytic_peaknorm':max(r['strain_analytic_peaknorm'] for r in rows),'max_residual_rel':max(r['residual_rel'] for r in rows),'wall_s':time.time()-started,'status':status['status']})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--target',type=int,default=100);p.add_argument('--elements',type=int,default=2000);p.add_argument('--dt-ns',type=float,default=.078125);args=p.parse_args()
 try:
  if args.verify:verify()
  else:run(args)
 except BaseException as e:
  atomic_json(OUT/'STATUS.json',{'status':'FAILED','pid':os.getpid(),'exit_reason':str(e),'traceback':traceback.format_exc(),'exit_epoch':time.time(),'last_checkpoint':str(OUT/'checkpoint.pt')});raise
