from pathlib import Path
import hashlib
import numpy as np
import torch
from production_v8.n410_cheby.cheby import TrueChebyNet
from residual_operator_trial import own_features,objective,train_direction as _train
class ConsistentCheby(TrueChebyNet):
    def forward(self,x):
        zero=x.clone();zero[...,:2]=0.
        return super().forward(x)-super().forward(zero)
def train_direction(features,free,A,r,scales,*,proposals=50,lr=.01,width=16,model=None,progress=None):
    if model is None:model=ConsistentCheby(features.shape[1],2,width,2,5,zero_head=True).double()
    direction,model,opt,report=_train(features,free,A,r,scales,proposals=proposals,lr=lr,width=width,model=model,progress=progress)
    report.update(method='B_ZERO_RESPONSE_LOCAL_RESIDUAL_INPUT_CHEBY',zero_response_rule='same NN(F_r)-same NN(F_0), only r input channels zeroed; both branches differentiated',nonlocal_inverse_claim=False,background_output_zero_by_construction=True,inherited_training_source_sha256=hashlib.sha256((Path(__file__).parent/'residual_operator_trial.py').read_bytes()).hexdigest())
    return direction,model,opt,report
def small_spd_check():
    from scipy.sparse import csr_matrix
    torch.manual_seed(715);m=ConsistentCheby(7,2,3,2,5,zero_head=False).double();x=torch.randn(2,7,dtype=torch.float64);A=csr_matrix(np.diag([2.,3.,4.,5.])+np.ones((4,4))*.1);r=np.array([1.,2.,-.5,.2]);parameters=list(m.parameters())
    def J():return objective(m(x).reshape(-1),A,r)
    loss=J();loss.backward();dirs=[torch.randn_like(p) for p in parameters];an=float(sum((p.grad*d).sum() for p,d in zip(parameters,dirs)));base=[p.detach().clone() for p in parameters];h=1e-6
    with torch.no_grad():
        for p,b,d in zip(parameters,base,dirs):p.copy_(b+h*d)
        fp=float(J())
        for p,b,d in zip(parameters,base,dirs):p.copy_(b-h*d)
        fm=float(J())
        for p,b in zip(parameters,base):p.copy_(b)
        zero=x.clone();zero[:,:2]=0.;z=m(zero)
    fd=(fp-fm)/(2*h);relative=abs(an-fd)/max(abs(fd),1e-30)
    assert relative<1e-6,(an,fd,relative)
    assert torch.count_nonzero(z)==0
    return {'analytic_directional_gradient':an,'finite_difference':fd,'relative_error':relative,'zero_local_residual_max_abs_output':float(z.abs().max()),'full_both_branch_backward':True,'pass':True,'scope':'one small SPD difference-network check only'}
if __name__=='__main__':
    import json
    result=small_spd_check();out=Path(__file__).parent/'runs/N410_V8/S09/CONSISTENT_RESIDUAL_SPD.json';out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
