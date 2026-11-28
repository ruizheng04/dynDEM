import copy,time
import numpy as np
import torch
from pure_pinn_common_v1 import physical_system,vector,indices


def _clone_parameters(model):
    with torch.no_grad():
        return [p.detach().clone() for p in model.parameters()]


def _restore_parameters(model,cloned):
    with torch.no_grad():
        for parameter,saved in zip(model.parameters(),cloned):
            parameter.copy_(saved)


def build_training_operator(matrix,device,dtype):
    coo=matrix.tocoo()
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([coo.row,coo.col]),device=device),
          torch.tensor(coo.data,dtype=dtype,device=device),coo.shape).coalesce()


def train_physical_increment(model,points,matrix,rhs,parent,*,updates=400,fixed=(),
                             learning_rate=1e-5,objective_scale=1e6,deadline=None,verbose=False,
                             train_dtype=torch.float64,reuse_op=None,keep_best='param_clone'):
    A,b=physical_system(matrix,rhs); a=vector(parent,len(b),'parent').copy()
    ids=indices(fixed,len(b))
    if np.any(a[ids]!=0): raise ValueError('parent violates hard boundary')
    if int(updates)!=updates or updates<0 or learning_rate<=0 or objective_scale<=0:
        raise ValueError('invalid training parameters')
    if keep_best not in ('param_clone','state_dict'):
        raise ValueError('unregistered keep_best')
    if train_dtype not in (torch.float32,torch.float64):
        raise ValueError('unregistered train_dtype')
    original_dtype=next(model.parameters()).dtype


    frozen_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    if train_dtype!=original_dtype:
        model.to(dtype=train_dtype)
    device=next(model.parameters()).device
    xy=torch.as_tensor(np.array(points,copy=True),dtype=train_dtype,device=device)
    if hasattr(model,'reset_origin'):


        model.reset_origin(xy)
    op=reuse_op if reuse_op is not None else build_training_operator(A,device,train_dtype)
    if tuple(op.shape)!=A.shape: raise ValueError('reuse_op shape mismatch')
    residual=torch.tensor(A@a-b,dtype=train_dtype,device=device)
    mask=torch.ones(len(b),dtype=train_dtype,device=device); mask[torch.tensor(ids,device=device)]=0
    optimizer=torch.optim.Rprop(model.parameters(),lr=learning_rate,etas=(.5,1.2),step_sizes=(1e-10,50.))
    best=0.; best_params=None; best_state=None; best_delta=np.zeros(len(b)); completed=0
    for update in range(int(updates)+1):
        if deadline is not None and time.monotonic()>=deadline: raise TimeoutError('TRAINING_PREPARATION_TIMEBOX')
        optimizer.zero_grad(set_to_none=True)
        delta=model(xy).reshape(-1)*mask
        Ad=torch.sparse.mm(op,delta[:,None]).reshape(-1)
        energy_change=.5*torch.dot(delta,Ad)+torch.dot(residual,delta)
        value=float(energy_change.detach().cpu())
        if verbose and update%100==0: print('native_update='+str(update)+' physical_energy_change='+str(value),flush=True)
        if not np.isfinite(value): raise ValueError('NONFINITE_NEURAL_ENERGY')
        if value<=best:
            best=value
            best_delta=delta.detach().cpu().numpy().astype(np.float64,copy=True)
            if keep_best=='param_clone':
                best_params=_clone_parameters(model)
            else:
                best_state=copy.deepcopy(model.state_dict())
        if update==int(updates): break
        (objective_scale*energy_change).backward(); optimizer.step(); completed+=1
    if (best_params is None and best_state is None) or best==0.0:


        if next(model.parameters()).dtype!=original_dtype:
            model.to(dtype=original_dtype)
        model.load_state_dict(frozen_state)
        return dict(field=a+best_delta,actual_delta_nn=best_delta.copy(),physical_affine_base=a.copy(),
                    energy_drop=-best,updates=completed,reference_inputs_used=False,
                    objective='PHYSICAL_INCREMENTAL_ENERGY',accepted=False,
                    train_dtype=str(train_dtype).replace('torch.',''),keep_best=keep_best,
                    no_improvement=True,state_restored=True,J_after_training=0.0,
                    no_improvement_meaning='NO_STRICT_DECREASE_ACCEPTED; full state rolled back, zero increment returned')
    if keep_best=='param_clone':
        _restore_parameters(model,best_params)
    else:
        model.load_state_dict(best_state)
    if next(model.parameters()).dtype!=original_dtype:
        model.to(dtype=original_dtype)
    field=a+best_delta
    return dict(field=field,actual_delta_nn=best_delta.copy(),physical_affine_base=a.copy(),energy_drop=-best,updates=completed,reference_inputs_used=False,
                objective='PHYSICAL_INCREMENTAL_ENERGY',accepted=bool(best<0.),train_dtype=str(train_dtype).replace('torch.',''),
                keep_best=keep_best,state_restored=False,J_after_training=float(best))
