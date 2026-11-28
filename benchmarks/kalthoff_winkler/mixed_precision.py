"""Explicit NN32/physics64 training kernel from the supplied KW continuation source.
Requires a caller-selected fresh origin archive path. No archived model is included.
"""
import pathlib,time,hashlib,json,sys,os
import numpy as np
import torch
from pure_pinn_common_v1 import physical_system,vector,indices
from pure_native_training_v23_1 import build_training_operator,_clone_parameters,_restore_parameters
def digest(a):
 a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(memoryview(a).cast('B'));return h.hexdigest()
def train_mixed_increment(model,points,matrix,rhs,parent,*,updates=400,fixed=(),learning_rate=1e-5,objective_scale=1e6,deadline=None,verbose=False,train_dtype=torch.float64,reuse_op=None,keep_best='param_clone',origin_archive_path=None):
 if not hasattr(model,'model')or not hasattr(model,'start_output'):raise ValueError('EXPLICIT_FULL_INCREMENT_ORIGIN_REQUIRED')
 if keep_best!='param_clone':raise ValueError('CANDIDATE_PARAM_CLONE_ONLY')
 if origin_archive_path is None:raise ValueError('ORIGIN_ARCHIVE_REQUIRED_FOR_MIXED_LINEAGE')
 if matrix.dtype!=np.float64 or np.asarray(rhs).dtype!=np.float64 or np.asarray(parent).dtype!=np.float64:raise ValueError('UNQUANTIZED_PHYSICAL_INPUTS_MUST_ORIGINATE64')
 A,b=physical_system(matrix,rhs);a=vector(parent,len(b),'parent').copy();ids=indices(fixed,len(b));assert not np.any(a[ids])
 if int(updates)!=updates or not 0<=updates<=400:raise ValueError('UPDATES_OUTSIDE_BOUND')
 original_dtype=next(model.parameters()).dtype
 if original_dtype!=torch.float64:raise ValueError('PHYSICS_AND_CHECKPOINT_PARENT_MUST_BE64')
 device=next(model.parameters()).device;original_buffers={k:v.detach().clone()for k,v in model.named_buffers()}
 if any(v.is_floating_point()and v.dtype!=torch.float64 for v in original_buffers.values()):raise ValueError('PARENT_NEURAL_FLOAT_BUFFERS_MUST_BE64')
 origin64=model.start_output.detach().cpu().numpy().copy();xy32=torch.as_tensor(np.array(points,copy=True),dtype=torch.float32,device=device)
 op=reuse_op if reuse_op is not None else build_training_operator(A,device,torch.float64)
 if op.dtype!=torch.float64 or tuple(op.shape)!=A.shape:raise ValueError('PHYSICAL_SPARSE_OPERATOR_MUST_BE64')
 residual=torch.tensor(A@a-b,dtype=torch.float64,device=device);mask32=torch.ones(len(b),dtype=torch.float32,device=device);mask32[torch.tensor(ids,device=device)]=0
 def memory(stage):
  return None
 if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
 memory('mixed_training_ready')
 archive=pathlib.Path(origin_archive_path);
 archive.parent.mkdir(parents=True,exist_ok=True)
 if archive.exists():raise ValueError('MIXED_ORIGIN_ARCHIVE_ALREADY_EXISTS_NO_OVERWRITE')
 best_delta=np.zeros(len(b));best=0.;best_params=None;completed=0;origin32=None;initial_zero=False;grad_dtype=None
 try:
  model.to(dtype=torch.float32)
  with torch.no_grad():
   # Casting a previously evaluated64 origin is insufficient: recompute32.
   model.start_output.copy_(model.model(xy32));origin32=model.start_output.detach().cpu().numpy().copy();initial=model(xy32).reshape(-1)*mask32;initial_zero=bool(torch.equal(initial,torch.zeros_like(initial)))
  if not initial_zero:raise ValueError('MIXED_ORIGIN_UPDATE_ZERO_NOT_EXACT')
  optimizer=torch.optim.Rprop(model.parameters(),lr=learning_rate,etas=(.5,1.2),step_sizes=(1e-10,50.))
  for update in range(int(updates)+1):
   if deadline is not None and time.monotonic()>=deadline:raise TimeoutError('MIXED_CANDIDATE_DEADLINE')
   optimizer.zero_grad(set_to_none=True);delta32=model(xy32).reshape(-1)*mask32;delta64=delta32.to(dtype=torch.float64)
   Ad=torch.sparse.mm(op,delta64[:,None]).reshape(-1);energy=.5*torch.dot(delta64,Ad)+torch.dot(residual,delta64);value=float(energy.detach().cpu())
   if delta32.dtype!=torch.float32 or energy.dtype!=torch.float64:raise ValueError('MIXED_DTYPE_CONTRACT')
   if not np.isfinite(value):raise ValueError('NONFINITE_NEURAL_ENERGY')
   if verbose and update%100==0:print('native_update='+str(update)+' physical64_energy_change='+str(value),flush=True)
   if value<=best:best=value;best_delta=delta64.detach().cpu().numpy().copy();best_params=_clone_parameters(model)
   if update==int(updates):break
   (objective_scale*energy).backward()
   for parameter in model.parameters():
    if parameter.grad is not None:
     if parameter.grad.dtype!=torch.float32 or not torch.isfinite(parameter.grad).all():raise ValueError('MIXED_GRADIENT_DTYPE_OR_FINITE')
     grad_dtype=str(parameter.grad.dtype)
   optimizer.step();completed+=1
  if best_params is None:raise ValueError('NO_NONINCREASING_NEURAL_INCREMENT')
  _restore_parameters(model,best_params)
  with torch.no_grad():rebuilt=(model(xy32).reshape(-1)*mask32).double().cpu().numpy().copy()
  np.savez_compressed(archive,origin32=origin32,original_origin64=origin64,actual_delta_nn=best_delta,rebuilt_best32_delta=rebuilt,points32=xy32.detach().cpu().numpy())
  if not np.array_equal(rebuilt,best_delta):raise ValueError('BEST32_MODEL_DOES_NOT_REBUILD_EXACT_ACTUAL_DELTA:'+str(archive))
  if np.any(best_delta[ids]!=0):raise ValueError('MIXED_FIXED_ROWS_NOT_EXACT_ZERO')
 except BaseException as ex:
  # Failure evidence is separate from any legitimate physical checkpoint.
  if origin32 is not None:
   try:
    np.savez_compressed(archive.with_suffix('.failed_fields.npz'),origin32=origin32,original_origin64=origin64,best_actual_delta_nn=best_delta,physical_affine_base=a,points32=xy32.detach().cpu().numpy())
    torch.save(model.model.state_dict(),archive.with_suffix('.failed_model.pt'))
    archive.with_suffix('.failure.json').write_text(json.dumps(dict(error=repr(ex),actual_optimizer_updates=completed,training_dtype='float32',physics_dtype='float64',no_physical_commit=True),indent=2),encoding='utf-8')
   except BaseException as io_error:print('MIXED_DIAGNOSTIC_IO_FAILED original='+repr(ex)+' diagnostic='+repr(io_error),file=sys.stderr,flush=True)
  raise
 finally:
  model.to(dtype=original_dtype)
  # Restore exact original geometric/input buffers, rather than permanently
  # rounding them through32. Casting these restored values back32 reconstructs
  # the same training geometry; actual best delta/origin32 remain archived.
  with torch.no_grad():
   buffers=dict(model.named_buffers())
   for name,value in original_buffers.items():buffers[name].copy_(value)
 memory('mixed_training_finished_before_function_return')
 # Promoted checkpoint weights are exactly the chosen32 parameter values. A
 # new64 evaluation need not equal the32 delta; preserve the actual direction.
 return dict(field=a+best_delta,actual_delta_nn=best_delta.copy(),physical_affine_base=a.copy(),energy_drop=-best,updates=completed,reference_inputs_used=False,objective='PHYSICAL_INCREMENTAL_ENERGY_FP64',accepted=False,train_dtype='float32',physical_operator_dtype='float64',physical_objective_dtype='float64',parameter_gradient_dtype=grad_dtype,checkpoint_dtype='float64_promoted_exact32_parameter_values_original64_buffers',original_geometry_buffers_restored_exact=True,keep_best='param_clone',initial_delta_exact_zero=initial_zero,actual_delta_definition='masked best NN32 output minus exact recomputed round-start NN32 origin, then cast64; never replaced by later network64 evaluation',origin_archive=str(archive.resolve()),origin_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),origin32_sha256=digest(origin32),original_origin64_sha256=digest(origin64),actual_delta_sha256=digest(best_delta),best32_model_rebuild_exact=True,not_equivalent_to_full64_training=True)
