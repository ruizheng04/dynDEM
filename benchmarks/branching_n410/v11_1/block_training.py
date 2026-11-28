import copy
import numpy as np
import torch
from production_v8.training import EnergyTrainer,parameter_sha,rng_snapshot,rng_restore
from production_v8.energy import free_basis

ARM_MODULES={'arm1':('local4','local8','own_lower'),'arm2':('arm2_local4','arm2_local8','own_upper')}

def effective_rhs(A,r,z_global,B_block,c_block):
 other=z_global-B_block@c_block
 return r-A@other,other

class BlockView(torch.nn.Module):
 def __init__(self,parent,names):
  super().__init__();self.parent=parent;self.names=tuple(names);self.head_columns=sum(parent.mods[n].head_columns for n in self.names)
 def hidden_parameters(self):return [p for n in self.names for k,p in self.parent.mods[n].named_parameters() if not k.startswith('head')]
 def basis(self,P):
  cols=[];n=len(P)
  for name in self.names:
   f=self.parent.features(name,P);w=self.parent._weight(name,P)[1]*self.parent.specs[name]['scale']
   for comp in [0,1]:
    b=torch.zeros((2*n,f.shape[1]),dtype=P.dtype);b[comp::2]=f;cols.append(b)
   for comp in [0,1]:
    b=torch.zeros((2*n,1),dtype=P.dtype);b[comp::2,0]=w[:,0];cols.append(b)
  return torch.cat(cols,1)
 def support_mask(self,P):
  n=len(P);m=np.zeros(n,bool)
  for name in self.names:
   try:w=self.parent._weight(name,P)[1]
   except Exception:return None
   w=w.detach().cpu().numpy().reshape(n,-1)
   m|=np.any(w!=0.0,axis=1)
  return m
 def set_head_vector(self,v):
  offset=0
  for name in self.names:
   h=self.parent.mods[name].head;k=h.weight.numel()
   with torch.no_grad():h.weight.copy_(torch.as_tensor(v[offset:offset+k]).reshape(h.weight.shape));h.bias.copy_(torch.as_tensor(v[offset+k:offset+k+2]))
   offset+=k+2
  if offset!=len(v):raise ValueError('BLOCK_HEAD_DIMENSION')

def run_blocks(model,global_trainer,sysb,P,event,initial,*,rounds=3):
 if not 1<=rounds<=3:raise ValueError('BOUNDED_BLOCK_ROUNDS')
 history_columns=sysb['Z'].shape[1];J,c,z,head=initial;records=[];saved_optimizers={}
 zero_history=np.empty((len(sysb['free']),0))
 for round_index in range(rounds):
  for arm,names in ARM_MODULES.items():
   before=copy.deepcopy(model.state_dict());rng=rng_snapshot();Jbefore=J;cbefore=c.copy();zbefore=z.copy();headbefore=copy.deepcopy(head)
   view=BlockView(model,names);indices=np.r_[tuple(np.arange(history_columns+model.slices[n][0],history_columns+model.slices[n][1]) for n in names)]
   B=free_basis(view,P,sysb['free'],zero_history);rhs,other=effective_rhs(sysb['A_ff'],sysb['r'],z,B,c[indices]);del B


   local=EnergyTrainer(view,sysb['A_ff'],rhs,zero_history,P,sysb['free'],optimizer='lbfgs',lr=.1,chunk_nodes=max(int(global_trainer.chunk_nodes),16384),closure_cap=30)
   opt_before=copy.deepcopy(local.opt.state_dict());expected=set(map(id,view.hidden_parameters()));actual={id(p) for g in local.opt.param_groups for p in g['params']}
   if expected!=actual:raise ValueError('BLOCK_OPTIMIZER_COVERAGE')
   local.progress=lambda r,arm=arm,round_index=round_index:event({'event':'block_'+r['event'],'arm':arm,'round':round_index+1,**{k:v for k,v in r.items() if k!='event'}})
   local_record=local.proposal();Jtrial,ctrial,ztrial,htrial=global_trainer.evaluate();tol=1e-12*max(1.,abs(Jbefore))
   rank_unchanged=htrial['rank']==headbefore['rank']
   accepted=bool(local_record['accepted'] and rank_unchanged and np.isfinite(Jtrial) and Jtrial<=Jbefore+tol)
   if accepted:J,c,z,head=Jtrial,ctrial,ztrial,htrial;model.set_head_vector(c[history_columns:])
   else:
    model.load_state_dict(before);local.opt.load_state_dict(opt_before);rng_restore(rng);J,c,z,head=Jbefore,cbefore,zbefore,headbefore
   saved_optimizers[arm]=local.state_dict()
   record={'arm_id':int(arm[-1]),'round':round_index+1,'module_names':list(names),'accepted_after_global_ritz':accepted,'global_J_before':float(Jbefore),'global_J_trial':float(Jtrial),'global_J_after':float(J),'global_energy_nonincrease_tolerance':tol,'global_rank_before':headbefore['rank'],'global_rank_trial':htrial['rank'],'global_rank_after':head['rank'],'global_rank_change_rejected':not rank_unchanged,'global_head_before':headbefore,'global_head_trial':htrial,'local_training':local_record,'other_A_norm':float(np.sqrt(max(other@(sysb['A_ff']@other),0))),'history_columns_kept_in_other':history_columns,'target':'full-domain A, r_eff=r-A z_other; no ROI truncation','optimizer_rule':'new original-kind LBFGS per changed frozen-other objective; state serialized'}
   records.append(record);event({'event':'arm_block_proposal_complete',**record})
 return {'J':J,'c':c,'z':z,'head':head,'records':records,'optimizers':saved_optimizers,'budget':'base1 all-module proposal plus at most3 proposals each arm; original point50/pool50 follows','actual_global_accepts':sum(r['accepted_after_global_ritz'] for r in records)}
