from __future__ import annotations
import hashlib,json,shutil
from pathlib import Path
import numpy as np

def canonical_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def atomic_commit(folder,*,fields,model_state,geometry,observer,case_contract,source_manifest,step,time_s,parent,history_times_s,metadata):
    folder=Path(folder);pending=folder.with_name(folder.name+'.pending')
    if folder.exists() or pending.exists():raise FileExistsError('COMMIT_TARGET_EXISTS')
    if step<1 or time_s<=0 or len(history_times_s)!=4 or any(history_times_s[i]>=history_times_s[i+1] for i in range(3)):raise ValueError('INVALID_TIME_CONTRACT')
    for name,value in fields.items():
        if isinstance(value,np.ndarray) and not np.isfinite(value).all():raise ValueError(f'NONFINITE_FIELD:{name}')
    pending.mkdir(parents=True)
    try:
        np.savez_compressed(pending/'FIELDS.npz',**fields)
        import torch;torch.save(model_state,pending/'STATES.pt')
        write_json(pending/'GEOMETRY.json',geometry);write_json(pending/'OBSERVER.json',observer)
        contract_hash=canonical_hash(case_contract);source_hash=canonical_hash(source_manifest)
        manifest={'schema':'KW_SENT_ATOMIC_COMMIT_V2','step':int(step),'time_s':float(time_s),'history_times_s':[float(x) for x in history_times_s],
          'parent':parent,'case_contract_hash':contract_hash,'source_manifest_hash':source_hash,'case_contract':case_contract,'source_manifest':source_manifest,
          'metadata':metadata,'files':{name:sha(pending/name) for name in ('FIELDS.npz','STATES.pt','GEOMETRY.json','OBSERVER.json')}}
        write_json(pending/'COMMIT_MANIFEST.json',manifest)


        with np.load(pending/'FIELDS.npz',allow_pickle=False) as z:
            if not z.files:raise ValueError('EMPTY_FIELDS')
        for name,digest in manifest['files'].items():
            if sha(pending/name)!=digest:raise ValueError(f'PRECOMMIT_HASH_MISMATCH:{name}')
        pending.rename(folder)
    except Exception:
        if pending.exists():shutil.rmtree(pending)
        raise
    return manifest

def load_commit(folder,*,expected_contract,expected_sources,expected_parent=None,expected_step=None,expected_time_s=None):
    folder=Path(folder);manifest=json.loads((folder/'COMMIT_MANIFEST.json').read_text(encoding='utf-8'))
    if manifest['case_contract_hash']!=canonical_hash(expected_contract):raise ValueError('RECOVERY_CASE_CONTRACT_MISMATCH')
    if manifest['source_manifest_hash']!=canonical_hash(expected_sources):raise ValueError('RECOVERY_SOURCE_MANIFEST_MISMATCH')
    if expected_parent is not None and manifest['parent']!=expected_parent:raise ValueError('RECOVERY_PARENT_MISMATCH')
    if expected_step is not None and manifest['step']!=expected_step:raise ValueError('RECOVERY_STEP_MISMATCH')
    if expected_time_s is not None and abs(manifest['time_s']-expected_time_s)>max(1e-15,abs(expected_time_s)*1e-13):raise ValueError('RECOVERY_TIME_MISMATCH')
    for name,digest in manifest['files'].items():
        if sha(folder/name)!=digest:raise ValueError(f'RECOVERY_FILE_HASH_MISMATCH:{name}')
    with np.load(folder/'FIELDS.npz',allow_pickle=False) as z:fields={k:z[k].copy() for k in z.files}
    import torch;state=torch.load(folder/'STATES.pt',map_location='cpu',weights_only=True)
    geometry=json.loads((folder/'GEOMETRY.json').read_text(encoding='utf-8'));observer=json.loads((folder/'OBSERVER.json').read_text(encoding='utf-8'))
    return fields,state,geometry,observer,manifest
