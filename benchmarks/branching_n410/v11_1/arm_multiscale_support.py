import copy, types
import numpy as np
import torch
from adaptive_side_support import weight as original_weight

VARIANTS={'N0':'N410_ZERO_RESPONSE_TWO_NETWORK_UNION_OWN_SIDES',
          'SWAP':'N410_V10_SWAP_PROBE','N1':'N410_V10_EQUAL_ARMS','N2':'N410_V10_BLOCK_ARMS'}
EXTRA=('arm2_local4','arm2_local8')

def weight(m,name,P):
 if name not in ('local4','local8',*EXTRA):return original_weight(m,name,P)
 i=1 if name in EXTRA or m.v10_variant=='SWAP' else 0
 x=(P-m.side_centres[i])/m.specs[name]['radius']
 w=(1-(x*x).sum(1)).clamp(min=0).square()[:,None]
 rad=torch.sqrt((x*x).sum(1)+.01**2);co=x[:,0]/rad;si=x[:,1]/rad
 return torch.cat([x,torch.stack([co,si,co*co-si*si,2*co*si],1)],1),w

def configure(m,weights,variant):
 if variant not in VARIANTS:raise ValueError('UNKNOWN_V10_VARIANT')
 restoring='v10_arm_ids' in weights
 if restoring:
  if variant=='N0':raise ValueError('V10_CHECKPOINT_RELABELED_N0')
  expected=[1,1,2,2] if variant in ('N1','N2') else [2,2]
  if weights['v10_arm_ids'].tolist()!=expected:raise ValueError('ARM_ID_IDENTITY_MISMATCH')
  add(m,variant)
  m.load_state_dict(weights,strict=True)
 else:
  m.load_state_dict(weights,strict=True)
  if variant!='N0':
   if torch.count_nonzero(m.head_vector()):


    m.set_head_vector(np.zeros(m.head_columns))
   add(m,variant)
 return restoring

def add(m,variant):
 if hasattr(m,'v10_arm_ids'):raise ValueError('V10_ALREADY_REGISTERED')
 m.v10_variant=variant
 if variant in ('N1','N2'):
  for old,new in zip(('local4','local8'),EXTRA):
   net=copy.deepcopy(m.mods[old]);net.head.weight.data.zero_();net.head.bias.data.zero_()
   m._add(new,net,m.specs[old]['scale'],m.specs[old]['radius'],None)
 m.register_buffer('v10_arm_ids',torch.tensor([1,1,2,2] if variant in ('N1','N2') else [2,2],dtype=torch.int64))
 m._rebuild_slices();m._weight=types.MethodType(weight,m)
 validate(m,variant)

def validate(m,variant):
 if variant=='N0':return True
 required=['local4','local8']+(list(EXTRA) if variant in ('N1','N2') else [])
 if any(n not in m.mods for n in required):raise ValueError('MISSING_ARM_MODULE')
 if m._weight.__func__ is not weight:raise ValueError('ARM_WEIGHT_DISPATCH_OVERRIDDEN')
 expected=[1,1,2,2] if variant in ('N1','N2') else [2,2]
 if m.v10_arm_ids.tolist()!=expected:raise ValueError('ARM_ID_IDENTITY_MISMATCH')
 if m.head_columns!=(654 if variant in ('N1','N2') else 522):raise ValueError('V10_COLUMN_BUDGET')
 for name,arm in zip(required,expected):
  centre=m.side_centres[arm-1:arm]
  if float(m._weight(name,centre)[1].item())<1-1e-12:raise ValueError('WRONG_ARM_CENTRE')
 return True

def optimizer_coverage(m,trainer):
 params=[p for group in trainer.opt.param_groups for p in group['params']]
 m.validate_optimizer_coverage(params)
 if len(params)!=len(m.hidden_parameters()) or len(set(map(id,params)))!=len(params):raise ValueError('OPTIMIZER_DUPLICATE_OR_EXTRA')
 return True
