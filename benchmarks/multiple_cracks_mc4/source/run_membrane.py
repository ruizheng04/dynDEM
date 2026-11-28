import os
_DEFAULT_THREADS=str(min(32,os.cpu_count() or 1))
_forced=os.environ.get('MEMBRANE_THREADS')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key,_forced or _DEFAULT_THREADS)
import argparse, hashlib, json, platform, secrets, shutil, sys, time, traceback, random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import psutil
from scipy.sparse.linalg import spsolve
from membrane_model import MembraneChebyNetwork,Increment,mesh,parameters,material_values,initial,operators,energies
from pure_native_training_v23_1 import train_physical_increment
from pure_rank_v1 import reduce_physical_basis,resolve_increment
from mainline_h_pure_subspace_solver_v2 import solve_subspace
from pure_time_state_v1 import advance_history
from work.v24.phase_v2 import assemble_phase_problem,solve_phase_fem
from work.kw_pinn_spectral_v1.driver_binding import spectral_drive
import tiles_ritz as tiles
import patch_bank as patchbank


class HarnessError(RuntimeError):

    status='FAILED_HARD'


class ResourceRefusal(HarnessError):
    status='BLOCKED_RESOURCE'


class IdentityConflict(HarnessError):
    status='IDENTITY_CONFLICT'


class PhysicalHardFailure(HarnessError):
    status='FAILED_HARD'


class BudgetStop(HarnessError):
    status='STOPPED_BUDGET'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.pending')
    q.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');os.replace(q,p)
def sources():return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ROOT.rglob('*.py'))}
def identity(cfg,method):
    return dict(config=cfg,method=method,sources=sources(),material_sha256=sha(ROOT.parent/'assets/gc_pixels.npz'))
def audit_modules():
    bad=[];modules={}
    for name,m in list(sys.modules.items()):
        f=getattr(m,'__file__',None)
        if not f or not Path(f).is_file():continue
        p=Path(f).resolve()
        if name.split('.')[0] in ('work','membrane_model') or name.startswith('pure_') or name=='mainline_h_pure_subspace_solver_v2':
            modules[name]=str(p)
            if ROOT!=p and ROOT not in p.parents:bad.append(str(p))
    if bad:raise IdentityConflict('EXTERNAL_PROJECT_SOURCE:'+str(bad))
    return dict(passed=True,project_modules=modules)


def commit(run,step,state,model,ident,rows,parent_hash,extras=None):
    dest=run/f'step_{step:06d}';temp=run/f'step_{step:06d}.pending'
    if dest.exists():raise IdentityConflict('COMMIT_OVERWRITE_REFUSED')
    put(run/'NEXT.json',dict(step=step,parent_sha256=parent_hash,epoch=time.time(),
                             meaning='intent record; the step directory may be renamed but LATEST not yet written'))
    if temp.exists():temp.rename(run/f'failed_candidate_{step:06d}_{time.time_ns()}')
    temp.mkdir(parents=True)
    if not all(np.isfinite(v).all() for v in state.values()):raise PhysicalHardFailure('NONFINITE_CHECKPOINT')
    static=run/'MESH.npz'
    if not static.exists():np.savez_compressed(static,**{k:state[k] for k in ('points','triangles','fixed')})
    np.savez_compressed(temp/'FIELDS.npz',**{k:v for k,v in state.items() if k not in ('points','triangles','fixed')})
    extra_names=[]
    for name,payload in (extras or {}).items():
        np.savez_compressed(temp/name,**payload);extra_names.append(name)
    torch.save(dict(model=model.state_dict() if model is not None else None,torch_rng=torch.get_rng_state(),
                    numpy_rng=np.random.get_state(),python_rng=random.getstate()),temp/'STATES.pt')
    saved=[n for n in ('FIELDS.npz','STATES.pt')+tuple(extra_names)]
    manifest=dict(step=step,time_s=step*ident['config']['dt_s'],identity=ident,parent_sha256=parent_hash,
                  files={n:sha(temp/n) for n in saved},rows=rows[-1:],mesh_sha256=sha(static),
                  optimizer='Rprop recreated each physical training round; no mid-round resume',
                  iteration_change_criterion='du/dd/de<=coupling_tolerance is an ITERATION STAGNATION test, not a coupled-equation certificate',
                  history_times_s=[(step-i)*ident['config']['dt_s'] for i in (3,2,1,0)])
    put(temp/'COMMIT.json',manifest);temp.rename(dest)
    put(run/'LATEST.json',dict(step=step,commit_sha256=sha(dest/'COMMIT.json')))
    (run/'NEXT.json').unlink()
    return sha(dest/'COMMIT.json')


def repair_commit_boundary(run,ident):

    events=[];intent=run/'NEXT.json'
    if intent.exists():
        try:record=read(intent)
        except Exception:record={}
        step=record.get('step');target=run/f'step_{step:06d}' if isinstance(step,int) else None
        if target is not None and (target/'COMMIT.json').exists():
            manifest=read(target/'COMMIT.json')
            compatible=(manifest.get('step')==step and manifest.get('identity')==ident
                        and manifest.get('parent_sha256')==record.get('parent_sha256'))
            if compatible:
                put(run/'LATEST.json',dict(step=step,commit_sha256=sha(target/'COMMIT.json')))
                events.append(dict(action='ADOPT_UNBOUND_COMMIT',step=step,
                                   meaning='complete commit existed but LATEST was not written; claimed as the unique legal successor'))
            else:
                quarantine=run/'orphan_commits'/f'step_{step:06d}_{time.time_ns()}'
                quarantine.parent.mkdir(parents=True,exist_ok=True);target.rename(quarantine)
                events.append(dict(action='QUARANTINE_INCOMPATIBLE_COMMIT',step=step,path=str(quarantine),
                                   meaning='its identity or parent does not match this run; isolated, not deleted'))
        intent.unlink()
    for pending in sorted(run.glob('step_*.pending')):
        quarantine=run/'failed_candidates'/f'{pending.name}_{time.time_ns()}'
        quarantine.parent.mkdir(parents=True,exist_ok=True);pending.rename(quarantine)
        events.append(dict(action='QUARANTINE_PENDING_DIRECTORY',path=str(quarantine)))
    if (run/'LATEST.json').exists():
        latest=read(run/'LATEST.json');target=run/f"step_{latest['step']:06d}"
        if not (target/'COMMIT.json').exists() or sha(target/'COMMIT.json')!=latest['commit_sha256']:
            raise IdentityConflict('LATEST_BINDING_CORRUPT')
    if events:put(run/'RECOVERY.json',dict(events=events,epoch=time.time(),
                                           classification='BOUNDARY_REPAIR_NOT_A_PHYSICS_RESULT'))
    return events


def acquire_writer_lock(run):
    lock=run/'WRITER.lock';me=psutil.Process()
    body=dict(pid=me.pid,create_time=me.create_time(),boot_time=psutil.boot_time(),
              token=secrets.token_hex(16),started_epoch=time.time())
    try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:
        raise IdentityConflict('EXISTING_WRITER_LOCK: run inspect_run.py and verify the recorded pid/create_time before any removal')
    with os.fdopen(fd,'w',encoding='utf-8') as handle:
        json.dump(body,handle);handle.flush();os.fsync(handle.fileno())
    return body


def release_writer_lock(run,body):
    lock=run/'WRITER.lock'
    try:
        if lock.exists() and read(lock).get('token')==body['token']:lock.unlink()
    except Exception:
        pass


def cgroup_memory_limit():
    for path,kind in (('/sys/fs/cgroup/memory.max','v2'),('/sys/fs/cgroup/memory/memory.limit_in_bytes','v1')):
        p=Path(path)
        if p.exists():
            text=p.read_text().strip()
            if text not in ('max','-1') and text.isdigit():return int(text),kind
    return None,None


def feature_columns(model):
    device=next(model.parameters()).device
    with torch.no_grad():
        return int(model.features(torch.zeros((2,2),dtype=torch.float64,device=device)).shape[1])


def admit_resources(cfg,model,device,run_dir):
    nodes=(cfg['mesh_intervals']+1)**2
    cols=feature_columns(model) if model is not None else 0
    feature_bytes=2*nodes*cols*8
    need=int(10*feature_bytes+512*1024**2+2*1024**3)
    available=int(psutil.virtual_memory().available)
    limit,kind=cgroup_memory_limit()
    effective=min(available,limit) if limit else available
    report=dict(nodes=nodes,raw_features=cols,feature_GiB=feature_bytes/1024**3,
                estimated_need_GiB=need/1024**3,available_RAM_GiB=available/1024**3,
                cgroup_limit_GiB=(limit/1024**3 if limit else None),cgroup_kind=kind,
                effective_limit_GiB=effective/1024**3)
    if effective<need:
        raise ResourceRefusal('RAM_ADMISSION_REFUSED:'+json.dumps(report))
    free_disk=shutil.disk_usage(run_dir).free
    per_step=int(120*nodes+8*1024**2)
    report.update(disk_free_GiB=free_disk/1024**3,disk_per_step_MiB=per_step/1024**2,
                  disk_reserve_GiB=(free_disk-3*per_step-1024**3)/1024**3)
    if free_disk<3*per_step+1024**3:raise ResourceRefusal('DISK_ADMISSION_REFUSED:'+json.dumps(report))
    if device=='cuda':
        free_gpu,total_gpu=torch.cuda.mem_get_info()
        report.update(gpu_free_GiB=free_gpu/1024**3,gpu_total_GiB=total_gpu/1024**3)


        if free_gpu<4*1024**3:raise ResourceRefusal('GPU_ADMISSION_REFUSED:'+json.dumps(report))
    return report


def field_features(model,points,fixed):
    device=next(model.parameters()).device
    ncols=sum(2*m.in_features+2 for m in model.modules() if isinstance(m,torch.nn.Linear) and m.out_features==2)
    needed=2*len(points)*ncols*8
    if psutil.virtual_memory().available<5*needed+512*1024**2:
        raise ResourceRefusal('FEATURE_RANK_MEMORY_REFUSED:estimated 5*B +512MiB for B='+str(needed/1024**3)+'GiB')
    B=np.empty((2*len(points),ncols),dtype=np.float64)
    with torch.no_grad():
        for i in range(0,len(points),1024):
            z=model.features(torch.as_tensor(points[i:i+1024],dtype=torch.float64,device=device)).cpu().numpy()
            B[2*i:2*i+len(z)]=z
    B[fixed]=0.;return B


def joint(A,rhs,base,B,delta,fixed,ell,basis_out=None):

    if delta is None:
        delta=np.zeros(rhs.shape)
    Q,rank=reduce_physical_basis(A,B,physical_spd_verified=True)
    del B
    column,increment=resolve_increment(A,Q,delta,physical_spd_verified=True)
    trial=Q if column is None else np.column_stack((Q,column))
    if basis_out is not None:
        basis_out.append(trial)
    sol=solve_subspace(A,rhs,base,trial,fixed=fixed,u_char=ell,mu=0.)
    residual=A@sol['field']-rhs
    return sol['field'],dict(rank=rank,increment=increment,
        actual_delta_A_energy=increment['delta_A_energy'],
        actual_delta_sha256=hashlib.sha256(np.ascontiguousarray(delta).tobytes()).hexdigest(),
        trial_columns=int(trial.shape[1]),retained_residual=float(np.linalg.norm(trial.T@residual)),
        direct_used_for_correction=False)


def select_tiles(A,b,rhs,x,pts,fixed,cfg,active_tiles,d_trial=None,deadline=None):

    L=cfg['length_m']
    _,_,centres=tiles.tile_centres(L,stride=cfg['tile_stride_m'])
    if active_tiles is None:
        active_tiles=np.zeros(len(centres),dtype=bool)
    else:
        active_tiles=np.asarray(active_tiles,dtype=bool).copy()
    if deadline is not None and time.monotonic()>=deadline:
        raise BudgetStop('WALLTIME_STOP_BEFORE_TILES')
    free=np.setdiff1d(np.arange(len(b)),fixed)
    residual=np.zeros(len(b)); residual[free]=(A@x-rhs)[free]
    residual_relative=float(np.linalg.norm(residual[free])/max(np.linalg.norm(rhs[free]),1e-300))
    if residual_relative<cfg.get('tile_min_residual_relative',1e-6):
        return active_tiles,dict(centres=centres,n_active=int(active_tiles.sum()),n_new=0,
                                 mode='BELOW_THRESHOLD',new_index=np.zeros(0,dtype=int),
                                 residual_relative=residual_relative,
                                 damage_trigger_max=float(np.max(d_trial)) if d_trial is not None else 0.,
                                 damage_mean=float(np.mean(d_trial)) if d_trial is not None else 0.,
                                 residual_max=0.,cap=int(cfg['tile_total_cap']))
    nodal=np.abs(residual.reshape(-1,2)).sum(axis=1)
    score=np.empty(len(centres))
    damage_score=np.empty(len(centres))
    for k,c in enumerate(centres):
        nodes=tiles.tile_nodes(pts,c,half=cfg['tile_half_m'])
        score[k]=nodal[nodes].sum() if nodes.size else 0.
        damage_score[k]=d_trial[nodes].max() if (d_trial is not None and nodes.size) else 0.
    dmean=float(np.mean(d_trial)) if d_trial is not None else 0.
    triggered=(damage_score>=cfg['tile_abs_threshold'])|(damage_score>=dmean+cfg['tile_delta_threshold'])
    candidates=triggered&(~active_tiles)
    mode='DAMAGE_TRIGGER'
    if not candidates.any():
        candidates=(~active_tiles)&(score>0.)
        mode='RESIDUAL_CONCENTRATION_FALLBACK'
    new=np.zeros(len(centres),dtype=bool)
    if candidates.any():
        order=np.argsort(-score*np.where(candidates,1.,0.))[:int(cfg['tile_max_new_per_step'])]
        new[order]=True
        new&=candidates
    room=max(int(cfg['tile_total_cap'])-int(active_tiles.sum()),0)
    if new.sum()>room:
        idx=np.flatnonzero(new)[np.argsort(-score[np.flatnonzero(new)])[:room]]
        new[:]=False; new[idx]=True
    active_tiles|=new
    cert=dict(centres=centres,n_active=int(active_tiles.sum()),n_new=int(new.sum()),
              mode=mode,new_index=np.flatnonzero(new),
              residual_definition='A@x-rhs with rhs=b-A@lift',
              rhs_norm=float(np.linalg.norm(rhs[free])),
              damage_trigger_max=float(damage_score.max()) if damage_score.size else 0.,
              damage_mean=dmean,residual_max=float(score.max()) if score.size else 0.,
              cap=int(cfg['tile_total_cap']))
    return active_tiles,cert


def tiles_joint_ritz(A,rhs,B,T,free):

    return tiles.joint_ritz(A,rhs,B,T,free)


def bank_patch_nodes(pts,centre,R):
    import patch_bank as _pb
    return _pb.patch_nodes(pts,centre,R)[0]

def physical_step(parent,cfg,p,gc,model,method,step,deadline,bank=None):
    pts=parent['points'];tri=parent['triangles'];fixed=parent['fixed'];free=np.setdiff1d(np.arange(2*len(pts)),fixed)
    train_dtype=torch.float32 if str(cfg.get('train_dtype','float64')).lower()=='float32' else torch.float64
    lift=(cfg['strain_rate_s_inv']*step*p['dt']*pts).ravel()
    d=parent['damage'].copy();u=parent['displacement'].ravel().copy();rows=[];B=None;delta=None;base=None
    training=None;oldE=None;active_tiles=None
    if time.monotonic()>=deadline:raise BudgetStop('WALLTIME_STOP_BEFORE_ROUND')


    if cfg['damage_enabled']:
        prob=assemble_phase_problem(pts,tri,parent['history'],parent['damage'],gc=gc,ell=p['ell'])
        phase=solve_phase_fem(prob);d=phase.damage
        if not phase.passed:raise PhysicalHardFailure('PHASE_KKT_HARD_FAILURE')
        phase_cert=phase.certificate
    else:phase_cert=dict(passed=True,mode='M0_FIXED_ZERO_DAMAGE')
    old_u=u.copy();old_d=d.copy()
    K,M,A,b=operators(parent,p,d);rhs=b-A@lift
    if method=='pinn' and cfg['training_rounds']>0:
        base=(parent['displacement']+p['dt']*parent['velocity']).ravel()-lift;base[fixed]=0.
        xy=torch.as_tensor(pts,dtype=torch.float64,device=next(model.parameters()).device)
        inc=Increment(model,xy)
        training=train_physical_increment(inc,pts,A,rhs,base,updates=cfg['updates'],fixed=fixed,
            deadline=deadline,train_dtype=train_dtype,objective_scale=cfg['objective_scale'])
        delta=training['actual_delta_nn']
        B=field_features(model,pts,fixed)
    if method=='pinn':
        trial_out=[]
        x,joint_cert=joint(A,rhs,base,B,delta,fixed,p['ell'],basis_out=trial_out)


        patch_cert=dict(enabled=bool(cfg.get('neural_patches_enabled',False)),n_new=0,n_total=0,
                        columns=0,patches=[],gain_abs_total=0.)
        if bank is not None and cfg.get('neural_patches_enabled',False):
            trig,mx=bank.triggered(d,cfg)
            caps=int(cfg.get('patch_max_new_per_step',2))
            room=max(int(cfg.get('patch_total_cap',64))-len(bank.blocks),0)
            order=np.flatnonzero(trig)
            order=order[np.argsort(-mx[order])] if order.size else order
            reserve_mode=False
            if order.size==0 and len(bank.blocks)<int(cfg.get('patch_reserve_cap',8)):

                r_probe=np.zeros(len(rhs));r_probe[free]=(A@x-rhs)[free]
                nodal=np.abs(r_probe.reshape(-1,2)).sum(axis=1)
                score=np.array([nodal[bank_patch_nodes(pts,c,cfg['patch_radius_m'])].sum()
                                for c in bank.centres])
                pick=np.argsort(-score)[:int(cfg.get('patch_reserve_per_step',2))]
                pick=pick[score[pick]>0.]
                order=pick;reserve_mode=True
            order=order[:min(caps,room)]
            r_hom=np.zeros(len(rhs));r_hom[free]=(A@x-rhs)[free]
            trained=[]
            for idx in order:
                if time.monotonic()>=deadline:break
                meta=bank.train(bank.centres[int(idx)],A,r_hom,
                                time_left=lambda: time.monotonic()<deadline,
                                iters=int(cfg.get('patch_train_iters',200)),
                                lr=float(cfg.get('patch_train_lr',3e-3)))
                if meta is not None:
                    meta['step_birth']=step;trained.append(meta)
            if trained:
                Pcols=bank.sparse_block()
                if Pcols is not None and Pcols.shape[1]:

                    PP=(Pcols.T@(A@Pcols)).toarray()
                    anorm=np.sqrt(np.abs(np.diag(PP)))
                    keep=anorm>=float(cfg.get('patch_independence_tol',1e-6))*max(anorm.max(),1e-300)
                    if not keep.any():
                        patch_cert.update(accepted=False,reason='NO_INDEPENDENT_COLUMNS')
                        Pcols=None
                    else:
                        Pcols=Pcols[:,np.flatnonzero(keep)].tocsc()
                        patch_cert['columns_kept']=int(keep.sum())
                        patch_cert['columns_dropped']=int((~keep).sum())
                extra=Pcols
                if extra is not None and extra.shape[1]>0:
                    z_p,cert_p=tiles_joint_ritz(A,rhs-A@base,trial_out[0] if trial_out else B,extra,free)
                    x_p=base+z_p
                    Jb=(A@base-rhs)
                    J_p=float(0.5*(x_p-base)@(A@(x_p-base))+Jb@(x_p-base))
                    J_g=float(0.5*(x-base)@(A@(x-base))+Jb@(x-base))
                    r_new=np.zeros(len(rhs));r_new[free]=(A@x_p-rhs)[free]
                    r_old=np.zeros(len(rhs));r_old[free]=(A@x-rhs)[free]
                    res_new=float(np.linalg.norm(r_new[free]));res_old=float(np.linalg.norm(r_old[free]))
                    patch_cert.update(residual_before=res_old,residual_after=res_new)
                    if J_p<=J_g+1e-18 and res_new<=res_old*(1.+float(cfg.get('patch_residual_slack',1e-6))):
                        patch_cert.update(accepted=True,J_global=J_g,J_patch=J_p,
                                          galerkin=cert_p.get('galerkin_residual_relative'))
                        x=x_p
                    elif J_p>J_g+1e-18:
                        patch_cert.update(accepted=False,reason='ENERGY_NOT_LOWER',J_global=J_g,J_patch=J_p)
                    else:
                        patch_cert.update(accepted=False,reason='RESIDUAL_INCREASED',J_global=J_g,J_patch=J_p)
                patch_cert['gain_abs_total']=float(sum(m['gain_abs'] for m in trained))
            patch_cert['reserve_mode']=bool(reserve_mode)
            patch_cert.update(n_new=len(trained),n_total=len(bank.blocks),columns=int(bank.n_columns()),
                              patches=[{k:v for k,v in m.items() if k in
                                        ('patch_id','centre','J_initial','J_best','gain_abs','gain_rel',
                                         'n_nodes','n_columns','iterations','step_birth')} for m in trained])
            joint_cert['patches']=patch_cert


        active_tiles=parent.get('active_tiles')
        if cfg.get('tiles_enabled',False):
            active_tiles, tile_cert = select_tiles(A,b,rhs,x,pts,fixed,cfg,active_tiles,
                                                   d_trial=d,deadline=deadline)
            if tile_cert['n_active']>0:
                T=tiles.assemble_tiles(pts,fixed,tile_cert['centres'],active_tiles,
                                 half=cfg['tile_half_m'],p=cfg['tile_degree'])


                residual_anchor=rhs-A@base
                z_t,cert_t=tiles_joint_ritz(A,residual_anchor,trial_out[0] if trial_out else B,T,
                                            np.setdiff1d(np.arange(len(rhs)),fixed))
                x_t=base+z_t
                J_base=(A@base-rhs)
                J_global=float(0.5*(x-base)@(A@(x-base))+J_base@(x-base))
                J_enriched=float(0.5*(x_t-base)@(A@(x_t-base))+J_base@(x_t-base))
                if J_enriched <= J_global+1e-18:
                    x=x_t
                    joint_cert['tiles']=dict(n_active=int(active_tiles.sum()),nT=int(T.shape[1]),
                                             galerkin=cert_t['galerkin_residual_relative'],
                                             schur_min_over_max=cert_t.get('schur_min_over_max'),
                                             accepted=True,J_global=J_global,J_enriched=J_enriched)
                else:
                    joint_cert['tiles']=dict(n_active=int(active_tiles.sum()),nT=int(T.shape[1]),
                                             accepted=False,reason='ENERGY_NOT_LOWER',
                                             J_global=J_global,J_enriched=J_enriched)
            else:
                joint_cert['tiles']=dict(n_active=0,nT=0,accepted=False,reason='NO_TILE_SELECTED')
        joint_cert['A_sha256']=hashlib.sha256(np.ascontiguousarray(A.data).tobytes()).hexdigest()
        joint_cert['b_sha256']=hashlib.sha256(np.ascontiguousarray(rhs).tobytes()).hexdigest()
        joint_cert['base_sha256']=hashlib.sha256(np.ascontiguousarray(base).tobytes()).hexdigest()
        joint_cert['parent_commit_sha256']=parent.get('commit_sha256')


        anchor=base if base is not None else np.zeros(len(rhs))
        step_vec=x-anchor
        joint_cert['J_anchor']=0.0
        joint_cert['J_after_training']=float(-(training['energy_drop'] if training else 0.))
        joint_cert['J_after_ritz']=float(0.5*step_vec@(A@step_vec)+(A@anchor-rhs)@step_vec)
        joint_cert['training_accepted']=bool(training['accepted']) if training else False
        joint_cert['nesting_monotone']=bool(joint_cert['J_after_ritz']<=joint_cert['J_after_training']+1e-12*abs(joint_cert['J_after_training'])+1e-18)
    else:
        x=np.zeros(len(rhs));x[free]=spsolve(A[free][:,free],rhs[free]);joint_cert=dict(method='INDEPENDENT_SAME_MODEL_DIRECT')
    u=x+lift
    drive=spectral_drive(pts,tri,u.reshape(-1,2),p['lame_lambda'],p['lame_mu'])
    H=np.maximum(parent['history'],drive)
    if not cfg['damage_enabled']:H=np.zeros_like(H)
    cand=advance_history(parent,u.reshape(-1,2),d,H,drive,p['dt'])
    if active_tiles is not None:
        cand['active_tiles']=np.asarray(active_tiles,dtype=bool)
    reaction=A@u-b
    dW=float(.5*(parent['boundary_reaction'][fixed]+reaction[fixed])@(u[fixed]-parent['displacement'].ravel()[fixed]))
    cand.update(points=pts,triangles=tri,fixed=fixed,external_work=np.array(float(parent['external_work'])+dW),boundary_reaction=reaction)
    e=energies(cand,p,gc);energy=sum(e[k] for k in ('kinetic','elastic','fracture'))
    du=float(np.linalg.norm(u-old_u)/max(np.linalg.norm(u),1e-14));dd=float(np.linalg.norm(d-old_d)/max(np.linalg.norm(d),1e-14))
    de=1. if oldE is None else abs(energy-oldE)/max(abs(energy),1e-14);oldE=energy
    massdiag=M.diagonal()[free]
    res=(A@u-b)[free]/np.sqrt(massdiag)
    scale=max(np.linalg.norm(b[free]/np.sqrt(massdiag)),np.linalg.norm((A@u)[free]/np.sqrt(massdiag)),1e-14)
    residual=float(np.linalg.norm(res)/scale)
    internal=K@u;inertial=p['density']*(M@cand['acceleration'].ravel())
    momentum=(internal+inertial)[free]
    physical_scale=max(np.linalg.norm(internal),np.linalg.norm(inertial),1e-14)
    physical_residual=float(np.linalg.norm(momentum)/physical_scale)
    weighted_momentum=float(np.linalg.norm(momentum/np.sqrt(p['density']*M.diagonal()[free])))
    row=dict(round=1,du=du,dd=dd,de=de,residual_mass_relative=residual,
        physical_momentum_force_relative=physical_residual,physical_momentum_mass_weighted_absolute=weighted_momentum,
        physical_force_normalization=physical_scale,phase=phase_cert,joint=joint_cert,energies=e,
        training=None if training is None else dict(updates=training['updates'],energy_drop=training['energy_drop'],
            accepted=training['accepted'],objective=training['objective'],train_dtype=training['train_dtype'],
            state_restored=training.get('state_restored',False),
            J_after_training=training.get('J_after_training'),
            delta_A_energy=float(delta@(A@delta)) if delta is not None else 0.))
    rows.append(row)
    if not all(np.isfinite(v).all() for v in cand.values()):raise PhysicalHardFailure('NONFINITE_HARD_FAILURE')
    bc=float(np.max(np.abs(u[fixed]-lift[fixed]),initial=0.))
    if bc>1e-14 or np.any(d<parent['damage']) or np.any(d>1) or np.any(H<parent['history']):raise PhysicalHardFailure('BOUNDARY_OR_IRREVERSIBILITY_HARD_FAILURE')
    if residual>cfg['residual_hard_limit']:raise PhysicalHardFailure('PHYSICAL_RESIDUAL_HARD_FAILURE:'+str(residual))


    previous=parent.get('previous_displacement_1')
    if previous is not None:
        du_n=u-old_u
        du_prev=old_u-np.asarray(previous).ravel()
        growth_jump=float(np.linalg.norm(du_n-du_prev)/max(np.linalg.norm(du_n),1e-30))
        if growth_jump>cfg.get('displacement_jump_limit',0.05):
            raise PhysicalHardFailure('DISPLACEMENT_JUMP_HARD_FAILURE:'+str(growth_jump))
    else:
        growth_jump=0.0
    if physical_residual>cfg['momentum_hard_limit']:raise PhysicalHardFailure('MOMENTUM_FORCE_HARD_FAILURE:'+str(physical_residual))
    old=energies(parent,p,gc);old_total=sum(old[k] for k in ('kinetic','elastic','fracture'))
    scale=max(abs(energy),abs(old_total),abs(e['work']),1e-14)
    local_balance=abs(energy-old_total-dW)/scale
    if local_balance>cfg['energy_local_hard_limit']:raise PhysicalHardFailure('LOCAL_WORK_ENERGY_HARD_FAILURE:'+str(local_balance))
    extras={}
    if bank is not None and cfg.get('neural_patches_enabled',False) and len(bank.blocks):
        extras['PATCHES.npz']=bank.payload()
    if method=='pinn' and cfg.get('save_increment',True) and delta is not None and np.any(delta):
        extras['DELTA.npz']=dict(actual_delta_nn=np.ascontiguousarray(delta),
                                 affine_base=np.ascontiguousarray(base))
    return cand,dict(step=step,time_s=step*p['dt'],rounds=rows,boundary_error=bc,
        local_work_energy_relative=local_balance,reference_fields_in_training=False),extras


def make_model(cfg,device):
    L=cfg['length_m']
    return MembraneChebyNetwork((-L/2,L/2,-L/2,L/2),cfg['material']['ell_m'],
        cfg['output_scale_m'],cfg['network_seed']).to(device=device,dtype=torch.float64)


def run(cfg,run_dir,method,steps,wall,device,deadline_epoch=None,threads=None,save_reserve=60.):
    if steps<1 or not np.isfinite(wall) or wall<=0:raise ValueError('positive finite steps and wall-seconds required')
    if steps>cfg['max_target_steps']:raise IdentityConflict('TARGET_EXCEEDS_REGISTERED_EXPERIMENT')
    if device=='cuda' and not torch.cuda.is_available():raise ResourceRefusal('CUDA_UNAVAILABLE')
    torch.set_num_threads(int(threads or cfg['cpu_threads']))
    p=parameters(cfg);ident=identity(cfg,method)
    model=make_model(cfg,device) if method=='pinn' else None
    run_dir=Path(run_dir).resolve();run_dir.mkdir(parents=True,exist_ok=True)
    try:
        admission=admit_resources(cfg,model,device,run_dir)
        lock=acquire_writer_lock(run_dir)
    except HarnessError as ex:
        put(run_dir/'STATUS.json',dict(status=ex.status,reason=str(ex),stage='PRE_ADMISSION',
            resume='resource or identity condition must change; no trajectory was started'))
        raise
    me=psutil.Process();started=time.time()
    deadline=time.monotonic()+wall
    if deadline_epoch:
        deadline=min(deadline,time.monotonic()+max(0.,float(deadline_epoch)-time.time()))
    state=None;rows=[];last=0;reason='STARTING';first_error=None
    put(run_dir/'PROCESS.json',dict(status='RUNNING',pid=me.pid,create_time=me.create_time(),boot_time=lock['boot_time'],
        token=lock['token'],started_epoch=started,wall_seconds=wall,deadline_epoch=started+wall,
        absolute_deadline_epoch=deadline_epoch,device=device,threads=int(threads or cfg['cpu_threads'])))
    try:
        if (run_dir/'STATUS.json').exists() and read(run_dir/'STATUS.json')['status']=='FAILED_HARD':
            raise PhysicalHardFailure('PERSISTENT_HARD_HOLD_REQUIRES_REVIEW_NEW_BRANCH')
        boundary=repair_commit_boundary(run_dir,ident)
        put(run_dir/'ADMISSION.json',dict(admission=admission,device=device,method=method,
            threads=int(threads or cfg['cpu_threads']),cuda=torch.cuda.is_available(),
            cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            boundary_repair=boundary,platform=platform.platform(),torch=str(torch.__version__)))
        pts,tri,fixed=mesh(cfg['mesh_intervals'],cfg['length_m']);state=initial(pts,tri,fixed,cfg)
        parent_hash=commit(run_dir,0,state,model,ident,rows,'PHYSICAL_T0_WITH_AFFINE_INITIAL_VELOCITY')
        bank=None
        if cfg.get('neural_patches_enabled',False):
            bank=patchbank.NeuralPatchBank(state['points'],state['fixed'],cfg,device='cpu')
            pfile=run_dir/f'step_{last:06d}'/'PATCHES.npz'
            if pfile.exists():bank.load(pfile)
        with np.load(ROOT.parent/'assets/gc_pixels.npz',allow_pickle=False) as z:pixels=z['gc_J_m2']
        gc=material_values(state['points'],state['triangles'],pixels,cfg['length_m'])
        if cfg['uniform_gc'] is not None:gc=np.full(len(gc),cfg['uniform_gc'])
        t0energy=energies(initial(state['points'],state['triangles'],state['fixed'],cfg),p,gc)
        K0=t0energy['kinetic']
        for step in range(last+1,steps+1):
            if time.monotonic()>=deadline or (run_dir/'STOP_REQUEST').exists():
                reason='STOPPED_BUDGET' if time.monotonic()>=deadline else 'STOPPED_REQUEST';break
            if time.monotonic()+save_reserve>=deadline:
                reason='STOPPED_BUDGET';break
            estimate=120*len(state['points'])+8*1024**2
            if shutil.disk_usage(run_dir).free<3*estimate+1024**3:raise ResourceRefusal('DISK_SPACE_HARD_ADMISSION')
            clock=time.monotonic();candidate,row,extras=physical_step(state,cfg,p,gc,model,method,step,deadline-save_reserve,bank=bank)
            es=row['rounds'][-1]['energies'];total=sum(es[k] for k in ('kinetic','elastic','fracture'))
            balance=abs(total-K0-es['work'])/max(abs(total),abs(K0),abs(es['work']),1e-14)
            row.update(cumulative_work_energy_relative=balance,wall_seconds=time.monotonic()-clock,damage_max=float(candidate['damage'].max()))
            if method=='pinn' and row['rounds'][-1].get('joint') is not None:
                row['rounds'][-1]['joint']['parent_commit_sha256']=parent_hash
            if balance>cfg['energy_cumulative_hard_limit']:raise PhysicalHardFailure('CUMULATIVE_WORK_ENERGY_HARD_FAILURE:'+str(balance))
            rows.append(row);parent_hash=commit(run_dir,step,candidate,model,ident,rows,parent_hash,extras)
            state=candidate;last=step
            put(run_dir/'STATUS.json',dict(status='RUNNING',last_committed=last,time_s=last*p['dt'],latest_commit_sha256=parent_hash))
            print(json.dumps(dict(step=last,time_s=last*p['dt'],damage_max=row['damage_max'],wall_seconds=row['wall_seconds'],energy_balance=balance)),flush=True)
        else:reason='COMPLETED_REQUESTED_STEPS'
        put(run_dir/'MODULE_AUDIT.json',audit_modules())
    except BudgetStop as ex:
        reason='STOPPED_BUDGET';first_error=first_error or str(ex)
    except TimeoutError as ex:
        reason='RECOVERABLE_INTERRUPTION';first_error=first_error or ('WALLTIME_STOP_DURING_TRAINING:'+str(ex))
    except KeyboardInterrupt:
        reason='RECOVERABLE_INTERRUPTION';first_error=first_error or 'INTERRUPTED_BY_USER'
    except (ResourceRefusal,MemoryError) as ex:
        reason='BLOCKED_RESOURCE';first_error=first_error or (str(ex) or type(ex).__name__)
    except OSError as ex:
        reason='BLOCKED_RESOURCE';first_error=first_error or ('FILESYSTEM:'+str(ex))
    except IdentityConflict as ex:
        reason='IDENTITY_CONFLICT';first_error=first_error or str(ex)
    except BaseException as ex:
        reason='FAILED_HARD';first_error=first_error or (str(ex) or type(ex).__name__)
        put(run_dir/'TRACEBACK.txt',traceback.format_exc())
        raise
    finally:
        latest=read(run_dir/'LATEST.json') if (run_dir/'LATEST.json').exists() else {}
        if first_error:
            record=dict(epoch=time.time(),status=reason,error=first_error,classification=reason)
            if not (run_dir/'ERROR.json').exists():
                put(run_dir/'ERROR.json',dict(record,meaning='FIRST_CAUSE_IS_NEVER_OVERWRITTEN'))
            put(run_dir/'ERROR_LAST.json',record)
        put(run_dir/'STATUS.json',dict(status=reason,last_committed=latest.get('step'),latest_commit_sha256=latest.get('commit_sha256'),
            start='Use a new output directory for each run.'))
        put(run_dir/'PROCESS.json',dict(status='EXITED',pid=me.pid,create_time=me.create_time(),boot_time=lock['boot_time'],
            token=lock['token'],started_epoch=started,ended_epoch=time.time(),exit_reason=reason,last_committed=latest.get('step')))
        release_writer_lock(run_dir,lock)
    return dict(status=reason,last_committed=last,rows=rows)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    a.add_argument('--method',choices=('dyndem','direct'),default='dyndem')
    a.add_argument('--steps',type=int,required=True)
    a.add_argument('--wall-seconds',type=float,required=True)
    a.add_argument('--threads',type=int,default=None)
    args=a.parse_args()
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit('A fresh output directory is required for t=0 initialization.')
    cfg=read(ROOT.parent/'configs/main.json')
    result=run(cfg,out,'pinn' if args.method=='dyndem' else 'direct',args.steps,args.wall_seconds,args.device,threads=args.threads)
    print(json.dumps(dict(status=result['status'],last_committed=result['last_committed'])))
if __name__=='__main__':main()
