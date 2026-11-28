import copy,hashlib,random,time
import numpy as np
import torch
from .energy import free_basis,head_solve,value,envelope_backward

def hidden(model):return list(model.hidden_parameters())
def parameter_sha(model):
    h=hashlib.sha256()
    for p in hidden(model):h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def rng_snapshot():return {'torch':torch.get_rng_state().clone(),'numpy':copy.deepcopy(np.random.get_state()),'python':random.getstate()}
def rng_restore(rng):torch.set_rng_state(rng['torch']);np.random.set_state(rng['numpy']);random.setstate(rng['python'])

class EnergyTrainer:
    def __init__(self,model,A,r,Z,points,free,*,lr=.1,chunk_nodes=2048,optimizer='lbfgs',closure_cap=300):
        self.model=model;self.A=A;self.r=r;self.Z=Z;self.points=points;self.free=np.asarray(free)
        self.chunk_nodes=int(chunk_nodes);self.kind=optimizer;self.closure_cap=closure_cap
        params=hidden(model)
        if optimizer=='lbfgs':self.opt=torch.optim.LBFGS(params,lr=lr,max_iter=1,max_eval=4,history_size=10,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
        elif optimizer=='adam':self.opt=torch.optim.Adam(params,lr=lr)
        else:raise ValueError('UNKNOWN_OPTIMIZER')
        self.trace=[];self.closures=0;self.last_rank=None;self.proposal_rank=None;self.progress=None
    def evaluate(self,grad=False):
        C=free_basis(self.model,self.points,self.free,self.Z,self.chunk_nodes)
        c,info=head_solve(C,self.A,self.r);z=C@c;J=value(z,self.A,self.r)
        if not np.isfinite(J) or not np.isfinite(c).all():raise ValueError('NONFINITE_OBJECTIVE')
        if grad:
            envelope_backward(self.model,self.points,self.free,self.A@z-self.r,c[self.Z.shape[1]:],self.chunk_nodes)
        return J,c,z,info
    def closure(self):
        if self.closures>=self.closure_cap:raise RuntimeError('CLOSURE_BUDGET_EXHAUSTED')
        self.closures+=1;self.opt.zero_grad(set_to_none=True)
        t0=time.monotonic()
        if self.progress:self.progress({'event':'closure_start','closure':self.closures})
        J,c,z,info=self.evaluate(grad=True)
        if self.proposal_rank is not None and info['rank']!=self.proposal_rank:raise RuntimeError('RITZ_RANK_CHANGED_DURING_LINE_SEARCH')
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in hidden(self.model)):raise ValueError('NONFINITE_OR_MISSING_HIDDEN_GRADIENT')
        if self.progress:self.progress({'event':'closure_end','closure':self.closures,'J':J,'head':info,'seconds':time.monotonic()-t0,'gradient_norm':float(torch.sqrt(sum((p.grad*p.grad).sum() for p in hidden(self.model))))})

        S=float(getattr(self,'S_ref',1.0))
        return torch.tensor(J/S,dtype=torch.float64)
    def proposal(self):
        before=copy.deepcopy(self.model.state_dict());opt_before=copy.deepcopy(self.opt.state_dict());rng=rng_snapshot()
        sha_before=parameter_sha(self.model);J0,_,z_before,initial=self.evaluate();residual_before=float(np.linalg.norm(self.A@z_before-self.r))
        if self.last_rank is not None and self.last_rank!=initial['rank']:
            self.opt.state.clear()
            opt_before=copy.deepcopy(self.opt.state_dict())
        self.S_ref=max(abs(float(J0)),1e-12*max(abs(float(J0)),1e-300))
        start=self.closures;accepted=False;reason=None;self.proposal_rank=initial['rank']
        try:
            self.opt.step(self.closure)
            self.lbfgs_n_iter=int(self.opt.state[self.opt._params[0]].get('n_iter',0)) if self.opt.state else 0
            self.lbfgs_func_evals=int(self.opt.state[self.opt._params[0]].get('func_evals',0)) if self.opt.state else 0
            J1,c,z,info=self.evaluate()
            accepted=bool(J1<J0 and parameter_sha(self.model)!=sha_before and info['rank']==initial['rank'])
            if accepted:reason='APPLIED'
            else:reason=f'NO_REAL_ENERGY_DECREASE_OR_ZERO_HIDDEN_UPDATE(n_iter={getattr(self,"lbfgs_n_iter",-1)},func_evals={getattr(self,"lbfgs_func_evals",-1)})'
        except Exception as e:
            reason=type(e).__name__+':'+str(e);J1=float('inf');info=initial
        if not accepted:
            self.model.load_state_dict(before);self.opt.load_state_dict(opt_before);rng_restore(rng)
            Jfinal,c,z,info=self.evaluate()
        else:Jfinal=J1
        self.last_rank=info['rank']
        self.model.set_head_vector(c[self.Z.shape[1]:])
        self.proposal_rank=None
        record={'accepted':accepted,'J_before':J0,'J_trial':J1 if np.isfinite(J1) else None,'J_after':Jfinal,'DeltaJ':Jfinal-J0,'residual_l2_before':residual_before,'residual_l2_after':float(np.linalg.norm(self.A@z-self.r)),'param_sha_before':sha_before,'param_sha_after':parameter_sha(self.model),'closures':self.closures-start,'closures_total':self.closures,'rank':info['rank'],'condition':info['condition'],'stationarity':info.get('stationarity'),'relative_stationarity':info.get('relative_stationarity'),'rank_rule':'reject trial rank change; reset secants when objective or starting rank changes','reason':reason,'trained':accepted,'optimizer':self.kind}
        self.trace.append(record);return record
    def state_dict(self):return {'optimizer':self.opt.state_dict(),'kind':self.kind,'closures':self.closures,'last_rank':self.last_rank,'trace':self.trace,'chunk_nodes':self.chunk_nodes}
    def load_state_dict(self,state):
        if state['kind']!=self.kind:raise ValueError('OPTIMIZER_KIND_MISMATCH')
        self.opt.load_state_dict(state['optimizer']);self.closures=state['closures'];self.last_rank=state['last_rank'];self.trace=state['trace']
