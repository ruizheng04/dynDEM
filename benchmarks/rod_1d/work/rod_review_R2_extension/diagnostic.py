from .common import *
from . import core as c
from .native import compare,cod
import torch,copy
from scipy.sparse.linalg import spsolve
def cached_ritz(B,anchor,b,ad,ao):

 Q,sv,Vh=torch.linalg.svd(B,full_matrices=False);keep=sv>sv[0]*1e-8;Q=Q[:,keep];G=Q.T@c.apply(ad,ao,Q);v=torch.linalg.solve(G,Q.T@(b-c.apply(ad,ao,anchor)));head=(Vh[keep].T/sv[keep])@v
 c._last_Q=Q.detach().numpy().copy()
 return anchor+Q@v,int(keep.sum()),head
c.ritz=cached_ritz
class ResidualK5(c.RodK5):
 def __init__(self):
  super().__init__();self.register_buffer('focus',torch.empty(0));self.register_buffer('scales',torch.logspace(np.log10(1.25e-6/c.L),np.log10(80e-6/c.L),8));self.register_buffer('residual_centers',torch.empty(0));self.register_buffer('residual_scales',torch.tensor([1.25,2.5,5.,10.])*1e-6/c.L)
 def load_state_dict(self,s,*a,**k):
  self.focus=s['focus'].clone();self.residual_centers=s['residual_centers'].clone();return super().load_state_dict(s,*a,**k)
 def features(self,x):
  B=super().features(x)
  if len(self.focus):
   z=(x[:,None]-self.focus[0])/self.scales;F=self.local_k5(z.reshape(-1,1)).reshape(len(x),8,8)*torch.exp(-z*z)[:,:,None];B=torch.cat((B,F.reshape(len(x),64)),1)
  if len(self.residual_centers):B=torch.cat((B,self.additional(x,self.residual_centers)),1)
  return B
 def additional(self,x,centers):
  z=(x[:,None,None]-centers[None,:,None])/self.residual_scales[None,None,:];F=self.local_k5(z.reshape(-1,1)).reshape(len(x),len(centers),4,8)*torch.exp(-z*z)[:,:,:,None];return F.reshape(len(x),-1)
 def discover(self,x,state):
  if not len(self.focus) and state['d'].max()>=.2:self.focus=torch.tensor([float(x[np.argmax(state['d'])])])
  M,K=c.matrices(x,c.degrade(state['d']));f=K@state['hist'][0];ma=M@state['a'];r=f+ma;den=np.linalg.norm(f)+np.linalg.norm(ma)
  if den<1e-15 or np.linalg.norm(r)/den<=.05:return
  self.residual_centers=torch.tensor(select_centers(x,r))
def select_centers(x,r):
 selected=[]
 for i in np.argsort(abs(r))[::-1]:
  if all(abs(x[i]-p)>=4*np.diff(x).min() for p in selected):selected.append(float(x[i]))
  if len(selected)==4:break
 return sorted(selected)
def model_from(q):
 model=ResidualK5();model.load_state_dict(q['model']);opt=torch.optim.Adam(model.parameters(),lr=2e-4);opt.load_state_dict(q['optimizer']);return model,opt
def ownstep(q,model,opt):
 x=q['x'];model.discover(x,q['state']);return c.advance(x,q['state'],q['U'],q['ds'],model,opt)
def state_u(parent,u,d,x,U,ds):
 old=parent['hist'];v=(3*u-4*old[0]+old[1])/(2*ds);a=(2*u-5*old[0]+4*old[1]-old[2])/ds**2;eps=np.diff(u)/np.diff(x)*U/c.L
 return {'hist':[u.copy(),old[0].copy(),old[1].copy()],'d':d.copy(),'H':np.maximum(parent['H'],.5*c.E*np.maximum(eps,0)**2),'v':v,'a':a}
def metrics(x,parent,state,ref,U,ds):
 M,K=c.matrices(x,c.degrade(state['d']));u=state['hist'][0];f=K@u;ma=M@state['a'];r=f+ma;scale=c.E*U/c.L;rphys=r*scale;Mphys=M*c.RHO*c.L
 norm=np.linalg.norm(rphys);dual=np.sqrt(max(rphys@spsolve(Mphys,rphys),0));den=np.linalg.norm(f)+np.linalg.norm(ma)
 field=compare(x*c.L,u*U,state['d'],x*c.L,ref['hist'][0]*U,ref['d']);field['COD_gauge_sensitivity_m']={str(m):{'a':cod(x*c.L,u*U,m),'b':cod(x*c.L,ref['hist'][0]*U,m)} for m in (2,4,8)};en=c.energies(x,state,M,K,U);_,Kprev=c.matrices(x,c.degrade(parent['d']));ep=c.energies(x,parent,M,Kprev,U);du=u-parent['hist'][0];eScale=c.E*U*U/c.L
 temporal=en['kinetic']-ep['kinetic']-(ma@du+.5*du@(K@du))*eScale
 phasework=.5*parent['hist'][0]@(K@parent['hist'][0])*eScale-ep['elastic']+en['fracture']-ep['fracture'];rwork=float(r@du*eScale);delta=sum(en.values())-sum(ep.values())
 nodalpos=np.abs(x*c.L-c.L/2);reg={'core':nodalpos<=2*c.ELL,'shoulder':(nodalpos>2*c.ELL)&(nodalpos<=8*c.ELL),'bulk':nodalpos>8*c.ELL};total=r@r
 eps=np.diff(u)/np.diff(x)*U/c.L;frontgrad=np.abs(np.diff(eps)/np.diff((x[:-1]+x[1:])*c.L/2));frontx=x[1:-1]*c.L;eligible=(abs(frontx-c.L/2)>8*c.ELL)&(frontx>80e-6)&(frontx<c.L-80e-6);front=float(frontx[np.argmax(np.where(eligible,frontgrad,-1))]);frontmask=abs(x*c.L-front)<=2*c.ELL
 out={'actual_weak_force_norm_Pa':float(norm),'actual_weak_force_fraction':float(np.linalg.norm(r)/den) if den else None,'dual_acceleration_m_per_s2_sqrt_mass':float(dual),'dual_fixed_scale':float(dual/(1.2e8*np.sqrt(c.RHO*c.L))),'net_weak_force_Pa':float(rphys.sum()),'momentum_per_area_kg_per_m_s':float(np.ones(len(x))@(Mphys@(state['v']*U/c.T))),'mass_acceleration_net_Pa':float(np.ones(len(x))@(Mphys@(state['a']*U/c.T**2))),'r_peak_x_m':float(x[np.argmax(abs(r))]*c.L),'residual_squared_euclidean_regions':{n:float(r[m]@r[m]/total) if total else None for n,m in reg.items()},'field':field,'energy':en,'energy_ledger':{'delta_total_J_per_m2':float(delta),'T_temporal_J_per_m2':float(temporal),'P_phase_J_per_m2':float(phasework),'R_residual_work_J_per_m2':rwork,'closure_J_per_m2':float(delta-temporal-phasework-rwork),'classification':'EXACT_DERIVED_FROM_COMPLETE_HISTORY'},'H_max_Pa':float(state['H'].max()),'H_excess_L2_Pa':float(np.sqrt(np.sum(np.diff(x)*np.maximum(state['H']-ref['H'],0)**2))),'d_min_increment':float(np.min(state['d']-parent['d']))}
 b=M@(5*parent['hist'][0]-4*parent['hist'][1]+parent['hist'][2])/ds**2;out['algebraic_residual_over_b']=float(np.linalg.norm(r)/max(np.linalg.norm(b),1e-30));out['b_norm_physical_Pa']=float(np.linalg.norm(b)*scale)
 out['own_wavefront_proxy']={'x_m':front,'definition':'max native strain slope in bulk excluding fixed80um end region, measured only own field','window_halfwidth_m':2*c.ELL,'overlaps_bulk':True,'weak_residual_squared_euclidean_share':float(r[frontmask]@r[frontmask]/total) if total else None}
 A=K+2*M/ds**2;e=u-ref['hist'][0];di=(u-parent['hist'][0])-(ref['hist'][0]-parent['hist'][0]);errA=float(np.sqrt(max(e@(A@e),0)));refinc=ref['hist'][0]-parent['hist'][0];out.update(A_error_norm_ND=errA,total_A_relative=errA/max(np.sqrt(max(ref['hist'][0]@(A@ref['hist'][0]),0)),1e-30),increment_A_error_norm_ND=float(np.sqrt(max(di@(A@di),0))),increment_A_relative=errA/max(np.sqrt(max(refinc@(A@refinc),0)),1e-30),displacement_mass_RMS_m=float(np.sqrt(max(e@(M@e),0))*U),net_force_mass_acceleration_difference_Pa=float(rphys.sum()-np.ones(len(x))@(Mphys@(state['a']*U/c.T**2))))
 return out,r
def frozen_trial(x,parent,new,model,U,ds):
 M,K=c.matrices(x,c.degrade(new['d']));A=K+2*M/ds**2;b=M@(5*parent['hist'][0]-4*parent['hist'][1]+parent['hist'][2])/ds**2;anchor=parent['hist'][0]
 Q=c._last_Q.copy();G=Q.T@(A@Q);u=anchor+Q@np.linalg.solve(G,Q.T@(b-A@anchor));direct=spsolve(A,b)
 mismatch=np.linalg.norm(u-new['hist'][0])/max(np.linalg.norm(new['hist'][0]),1e-30);assert mismatch<1e-7
 return M,K,A,b,anchor,Q,u,direct,mismatch
def correction(x,parent,new,model,U,ds,frozen):
 M,K,A,b,anchor,Q,u,ud,mismatch=frozen;tic=time.perf_counter();r=A@u-b;centers=select_centers(x,r)
 with torch.no_grad():F=model.additional(torch.tensor(x),torch.tensor(centers)).numpy()
 G=Q.T@(A@Q)

 for _ in range(2):F-=Q@np.linalg.solve(G,Q.T@(A@F))
 V,sv,_=np.linalg.svd(F,full_matrices=False);keep=sv>max(sv[0]*1e-8,1e-12);V=V[:,keep];Z=np.column_stack((Q,V));Gz=Z.T@(A@Z);uc=anchor+Z@np.linalg.solve(Gz,Z.T@(b-A@anchor));rs=A@uc-b
 energyold=.5*u@(A@u)-u@b;energynew=.5*uc@(A@uc)-uc@b;du=uc-u;stable_energy_change=float(r@du+.5*du@(A@du));oldrecon=anchor+Z@np.r_[np.linalg.solve(G,Q.T@(b-A@anchor)),np.zeros(V.shape[1])]
 checks={'old_rank':Q.shape[1],'added_columns':128,'added_rank':V.shape[1],'new_rank':Z.shape[1],'old_trial_reconstruction_relative':float(np.linalg.norm(oldrecon-u)/max(np.linalg.norm(u),1e-30)),'old_basis_retained_exact':bool(np.array_equal(Z[:,:Q.shape[1]],Q)),'Galerkin_relative':float(np.linalg.norm(Z.T@rs)/(np.linalg.norm(Z)*max(np.linalg.norm(b),1e-30))),'potential_change_ND':float(energynew-energyold),'current_d_A_b_unchanged':True,'centers_m':(np.array(centers)*c.L).tolist(),'widths_m':[1.25e-6,2.5e-6,5e-6,10e-6],'candidate_wall_s':time.perf_counter()-tic,'frozen_original_reconstruct_relative':mismatch}
 checks['potential_change_stable_increment_ND']=stable_energy_change;ones=np.ones(len(x));checks['constant_mode_projection_relative']=float(np.linalg.norm(ones-Q@(Q.T@ones))/np.linalg.norm(ones));checks['K_constant_mode_maxabs_ND']=float(np.max(abs(K@ones)))
 assert checks['old_trial_reconstruction_relative']<1e-8 and stable_energy_change<=1e-12*max(abs(float(r@du)),1e-12)
 candidate=state_u(parent,uc,new['d'],x,U,ds);checks['candidate_wall_s']=time.perf_counter()-tic
 return candidate,checks,{'Q_old':Q,'Q_extended':Z,'A_diagonal':A.diagonal(),'A_offdiagonal':A.diagonal(1),'b':b,'anchor':anchor,'old_u':u,'candidate_u':uc,'same_parent_direct_u':ud,'centers':centers}
