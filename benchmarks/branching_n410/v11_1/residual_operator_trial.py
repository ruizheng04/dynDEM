import copy,time
import numpy as np
import torch
from production_v8.n410_cheby.cheby import TrueChebyNet

class SparseAction(torch.autograd.Function):
    calls=0
    @staticmethod
    def forward(ctx,x,A):
        ctx.A=A;SparseAction.calls+=1
        return torch.as_tensor(A@x.detach().cpu().numpy(),dtype=x.dtype)
    @staticmethod
    def backward(ctx,g):
        SparseAction.calls+=1
        return torch.as_tensor(ctx.A.T@g.detach().cpu().numpy(),dtype=g.dtype),None

def objective(p,A,r):return .5*torch.dot(p,SparseAction.apply(p,A))-torch.dot(torch.as_tensor(r,dtype=p.dtype),p)

def own_features(state,sysb,residual,tip):
    n=len(state['points']);free=sysb['free'];rf=np.zeros(2*n);rf[free]=residual
    rms=max(float(np.sqrt(np.mean(residual**2))),1e-30);rscale=max(float(np.max(np.abs(residual))),1e-30);diag=sysb['A'].diagonal().reshape(-1,2)
    scale=float(np.median(sysb['A_ff'].diagonal()));positions=(state['points']-np.asarray(tip))/(8*2.5e-4)
    features=np.column_stack([rf.reshape(-1,2)/rscale,np.log(np.maximum(diag/scale,1e-15)),2*sysb['d']-1,positions])
    return features,{'residual_rms':rms,'residual_input_maxabs_scale':rscale,'diagonal_median':scale,'output_scale_m':rscale/scale,'physical_position_scale_m':8*2.5e-4,'feature_order':['own_r_x/r_maxabs','own_r_y/r_maxabs','log_Axx_diag/median','log_Ayy_diag/median','2*d_current-1','own_x_minus_tip/8ell','own_y_minus_tip/8ell'],'skip_connection':False}

def train_direction(features,free,A,r,scales,*,proposals=50,lr=.01,width=16,model=None,progress=None):
    if proposals>150:raise ValueError('FIRST_TRIAL_PROPOSAL_CAP_150')
    t0=time.monotonic();x=torch.as_tensor(features,dtype=torch.float64);free_t=torch.as_tensor(free,dtype=torch.int64)
    if model is None:model=TrueChebyNet(features.shape[1],2,width,2,5,zero_head=True).double()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr);output_scale=scales['output_scale_m']
    energy_scale=max(float(r@r)/scales['diagonal_median'],1e-30)
    def vector():return (model(x)*output_scale).reshape(-1)[free_t]
    initial={n:p.detach().clone() for n,p in model.named_parameters()};records=[];SparseAction.calls=0
    initial_J=float(objective(vector(),A,r));best=initial_J;accepted=0
    for step in range(proposals):
        before=copy.deepcopy(model.state_dict());opt_before=copy.deepcopy(optimizer.state_dict());optimizer.zero_grad(set_to_none=True)
        loss=objective(vector(),A,r)/energy_scale;loss.backward()
        hn=float(torch.sqrt(sum((p.grad*p.grad).sum() for n,p in model.named_parameters() if not n.startswith('head'))))
        headg=float(torch.sqrt(sum((p.grad*p.grad).sum() for n,p in model.named_parameters() if n.startswith('head'))))
        optimizer.step()
        with torch.no_grad():J=float(objective(vector(),A,r))
        good=bool(np.isfinite(J) and J<best)
        if good:best=J;accepted+=1
        else:
            model.load_state_dict(before);optimizer.load_state_dict(opt_before)
            for g in optimizer.param_groups:g['lr']*=.5
        rec={'proposal':step+1,'accepted':good,'Jcorr':best,'head_gradient_norm_normalized':headg,'hidden_gradient_norm_normalized':hn,'lr':optimizer.param_groups[0]['lr']};records.append(rec)
        if progress and ((step+1)%10==0 or step==0):progress({'event':'neural_residual_training',**rec,'A_products':SparseAction.calls})
        if optimizer.param_groups[0]['lr']<1e-8:break
    with torch.no_grad():direction=vector().numpy().copy()
    changes={n:float((p.detach()-initial[n]).norm()) for n,p in model.named_parameters()}
    report={'method':'B_LEARNED_LOCAL_RESIDUAL_INPUT_CHEBY','no_graph_or_cross_mesh_claim':True,'no_classical_skip_or_supervised_target':True,'proposals':len(records),'accepted':accepted,'J_initial':initial_J,'J_final':best,'direction_norm_m':float(np.linalg.norm(direction)),'parameter_changes':changes,'hidden_nonzero_update':any(v>0 for n,v in changes.items() if not n.startswith('head')),'A_products':SparseAction.calls,'seconds':time.monotonic()-t0,'training_records':records,'scales':scales}
    return direction,model,optimizer,report

def small_spd_check():
    from scipy.sparse import csr_matrix
    A=csr_matrix([[2.,.3],[.3,3.]]);r=np.array([1.,2.]);theta=torch.tensor([.2,.4],dtype=torch.float64,requires_grad=True)
    J=objective(theta,A,r);J.backward();g=theta.grad.numpy().copy();h=1e-6;fd=[]
    for i in range(2):
        plus=theta.detach().clone();minus=theta.detach().clone();plus[i]+=h;minus[i]-=h
        fd.append((float(objective(plus,A,r))-float(objective(minus,A,r)))/(2*h))
    np.testing.assert_allclose(g,fd,rtol=1e-8,atol=1e-9)
    return {'analytic_gradient':g.tolist(),'finite_difference':fd,'pass':True,'scope':'small SPD full Ap VJP check only; conditional prototype not native B trial'}

if __name__=='__main__':
    import json
    print(json.dumps(small_spd_check()))
