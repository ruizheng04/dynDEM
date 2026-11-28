from pathlib import Path
import hashlib,json,os
import numpy as np


def predictor(state):
    return (5*state['displacement']-4*state['previous_displacement_1']+state['previous_displacement_2'])/2


def advance_history(old,u,d,H,driving,dt):
    if dt<=0: raise ValueError('dt must be positive')
    u1=old['displacement']; u2=old['previous_displacement_1']; u3=old['previous_displacement_2']
    return dict(displacement=np.array(u,copy=True),damage=np.array(d,copy=True),history=np.array(H,copy=True),
                current_driving=np.array(driving,copy=True),predictor=predictor(old),
                velocity=(3*u-4*u1+u2)/(2*dt),acceleration=(2*u-5*u1+4*u2-u3)/dt**2,
                previous_displacement_1=u1.copy(),previous_displacement_2=u2.copy(),previous_displacement_3=u3.copy())


def driving_energy(points,triangles,u,lame_lambda,lame_mu):
    v=points[triangles]; e1=v[:,1]-v[:,0]; e2=v[:,2]-v[:,0]
    det=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
    if np.any(det==0): raise ValueError('degenerate mesh')
    du1=u[triangles[:,1]]-u[triangles[:,0]]; du2=u[triangles[:,2]]-u[triangles[:,0]]
    dx=(du1*e2[:,1,None]-du2*e1[:,1,None])/det[:,None]
    dy=(-du1*e2[:,0,None]+du2*e1[:,0,None])/det[:,None]
    exx=dx[:,0]; eyy=dy[:,1]; exy=.5*(dy[:,0]+dx[:,1]); tr=exx+eyy
    return .5*(lame_lambda+lame_mu)*np.maximum(tr,0)**2+lame_mu*((exx-tr/2)**2+(eyy-tr/2)**2+2*exy**2)


def save_checkpoint(folder,fields,metadata,states=None):
    folder=Path(folder); temp=folder.with_name(folder.name+'.pending')
    if folder.exists() or temp.exists(): raise FileExistsError('checkpoint already exists')
    temp.mkdir(parents=True)
    if not all(np.isfinite(v).all() for v in fields.values()): raise ValueError('nonfinite checkpoint')
    np.savez_compressed(temp/'FIELDS.npz',**fields)
    meta=dict(metadata,fields_sha256=hashlib.sha256((temp/'FIELDS.npz').read_bytes()).hexdigest())
    if states is not None:
        import torch
        torch.save(states,temp/'STATES.pt')
        meta['states_sha256']=hashlib.sha256((temp/'STATES.pt').read_bytes()).hexdigest()
    (temp/'METADATA.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    temp.rename(folder)


def load_checkpoint(folder,*,source_sha):
    folder=Path(folder); meta=json.loads((folder/'METADATA.json').read_text(encoding='utf-8'))
    if meta['source_sha']!=source_sha: raise ValueError('checkpoint source drift')
    blob=(folder/'FIELDS.npz').read_bytes()
    if hashlib.sha256(blob).hexdigest()!=meta['fields_sha256']: raise ValueError('checkpoint field drift')
    if 'states_sha256' in meta:
        if hashlib.sha256((folder/'STATES.pt').read_bytes()).hexdigest()!=meta['states_sha256']: raise ValueError('checkpoint model drift')
    import io
    with np.load(io.BytesIO(blob),allow_pickle=False) as z: fields={k:z[k].copy() for k in z.files}
    return fields,meta
