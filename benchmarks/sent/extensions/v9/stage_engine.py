import copy,hashlib,json,os,shutil,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from sent_runtime.paths import PACKAGE
from sent_runtime.config import digest
from sent_runtime.mesh import build
from sent_runtime.numeric_functions import initial_state,consistent_houbolt_start as core_start,components
from extensions.v9.stage_hooks import timeline,sources as stage_sources,prepare as stage_prepare,start as stage_start,displacement_system as stage_system,advance_history as stage_advance
from sent_runtime.model import prepare,train_increment
from pure_runtime_v21 import _total_energy
from pure_gates_v23_2 import committed_calibration,energy_balance
from pure_mass_residual_v1 import residual_metrics
from work.kw_sent_pinn.cases import CASES,physics,lifting,fixed_dofs_from_points
from work.kw_sent_pinn.work_ledger_v1 import committed_ledger_fields,increment_from_committed_parent
from work.kw_sent_pinn.geometry_v2 import initial_patch,update_case_geometry
from work.kw_sent_pinn.mesh_adapt_v8_mapping_roundoff import adapt_parent
from work.kw_sent_pinn.mesh_adapt_v7_targeted_quality import store_mesh_artifacts
from work.kw_sent_pinn.checkpoint_v2 import atomic_commit,load_commit
from work.kw_sent_pinn.gate_v2 import assess_candidate_v2
from work.kw_direction_r3.drivers import spectral_driver
from work.v24 import phase_v2
from work.sent_memory_block_v1 import kernels as memory
TAU=.0007240670055995369
def utc():return datetime.now(timezone.utc).isoformat()
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.pending.{os.getpid()}')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sources():
    files=list((PACKAGE/'code').rglob('*.py'))+list((PACKAGE/'assets').glob('*.npz'))
    return {str(p.relative_to(PACKAGE)).replace('\\','/'):sha(p) for p in sorted(files)}
def gate_policy(raw,c):
    out=copy.deepcopy(raw);hard=['finite','hard_boundary','irreversible','phase_converged','step_time']
    if c['solver']['energy_policy']=='strict':hard+=['energy_cumulative','energy_balance']
    failed=[k for k in hard if not raw['checks'].get(k,False)]
    out.update(passed=not failed,reason='HARD_CHECK:'+','.join(failed) if failed else 'ACCEPT_WITH_RECORDED_DIAGNOSTICS',
        raw_gate=copy.deepcopy(raw),energy_policy=c['solver']['energy_policy'],precision_certified=False)
    return out
def relative_artifact_paths(obj,out):
    if isinstance(obj,dict):return {k:relative_artifact_paths(v,out) for k,v in obj.items()}
    if isinstance(obj,list):return [relative_artifact_paths(v,out) for v in obj]
    if isinstance(obj,str) and obj.startswith(str(out)):
        try:return str(Path(obj).relative_to(out)).replace('\\','/')
        except ValueError:return obj
    return obj
def observe(state,step,dt,first,ell):
    p=state['points'];tri=state['triangles'];d=state['damage'];root=np.linalg.norm(p-[.02,.02],axis=1)<=ell
    right=np.isclose(p[:,0],.04,atol=1e-10,rtol=0);e=np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
    result={'step':step,'time_s':step*dt,'right_damage_max':float(d[right].max()),'max_damage':float(d.max()),'nodes':len(p)}
    for th in (.5,.99):
        high=d>=th;ee=e[np.all(high[e],axis=1)]
        g=coo_matrix((np.ones(len(ee)),(ee[:,0],ee[:,1])),shape=(len(p),len(p))).tocsr();_,labels=connected_components(g,directed=False)
        connected=high&np.isin(labels,np.unique(labels[root&high]));reached=bool(np.any(connected&right))
        result[str(th)]={'root_to_right':reached,'root_front_x_m':float(p[connected,0].max()) if connected.any() else None}
    if result['0.5']['root_to_right']:
        if first is None:first=step*dt
    else:first=None
    result['d0p5_persistence_s']=0. if first is None else step*dt-first
    result['completion_confirmed']=(result['d0p5_persistence_s']>=.4e-6-1e-14 and result['0.99']['root_to_right'])
    return result,first
def run(c,out,*,steps,device='cpu',wall_hours=None,threads=None,resume=False,stop_file=None,continue_until=False):
    global sources,prepare,displacement_system,advance_history,consistent_houbolt_start
    sources=stage_sources;prepare=stage_prepare;displacement_system=stage_system;advance_history=stage_advance
    consistent_houbolt_start=lambda *a,**k:stage_start(core_start,*a,**k)
    times=timeline(c)
    if steps>=len(times):raise ValueError('REGISTERED_60US_LIMIT')
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)

    preexisting=out/'RUN_MANIFEST.json'
    if preexisting.exists():
        prior_manifest=load(preexisting)
        if not resume:raise ValueError('EXISTING_RUN_REQUIRES_RESUME')
        if prior_manifest['config_sha256']!=digest(c) or prior_manifest['source_manifest']!=sources():
            raise ValueError('RESUME_CONFIG_OR_SOURCE_DRIFT_REJECTED_WITHOUT_MUTATING_RUN')
    lock=out/'OWNER.lock'
    if lock.exists():
        previous=load(lock)

        import psutil
        if psutil.pid_exists(previous['pid']):raise RuntimeError('LIVE_RUN_OWNER:'+str(previous['pid']))
        lock.rename(out/f'OWNER.stale.{int(time.time())}.json')
    atomic(lock,{'pid':os.getpid(),'created_utc':utc()})
    started=time.monotonic();cap=(wall_hours if wall_hours is not None else c['resources']['wall_hours'])*3600
    deadline=started+cap;last=0;rows=[];status={'status':'STARTING','pid':os.getpid(),'last_committed':0,'created_utc':utc()}
    statusfile=out/'STATUS.json';first_reach=None
    status['recovery_entry']='python run.py --out <output> --until-us <time> --method <dyndem|direct> --resume'
    try:
        torch.set_num_threads(threads or c['resources']['threads'])
        if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA_UNAVAILABLE_NO_SILENT_CPU_FALLBACK')
        q=CASES['sent'];q.update(E_pa=c['material']['E_pa'],nu=c['material']['nu'],density_kg_m3=c['material']['density_kg_m3'],
            gc_n_m=c['material']['gc_n_m'],ell_m=c['ell_mm']*.001,ramp_s=c['ramp_us']*1e-6,amplitude_m=c['amplitude_um']*1e-6)
        p=physics('sent');p.update(dt=c['dt_us']*1e-6,residual_stiffness=c['material']['residual_stiffness'])
        mesh,meshcert=build(c);points=mesh['points'];tri=mesh['triangles'];fixed=fixed_dofs_from_points('sent',points)
        bounds=tuple(float(x) for x in (points[:,0].min(),points[:,0].max(),points[:,1].min(),points[:,1].max()))
        geometry=initial_patch(q);observer={};model=None if c['solver']['route']=='direct' else prepare(c,bounds,geometry,p['ell'],device=device)
        contract={'schema':'SENT_SPECTRAL_CASE_V1','model_id':'SENT_SCALAR_G_FULL_ELASTIC_SPECTRAL_HISTORY_AT2_HLAG_V1',
            'case':'sent','material':copy.deepcopy(p),'loading':{'ramp_s':q['ramp_s'],'amplitude_m':q['amplitude_m'],'top_bottom_signs':[1,-1]},
            'network':c['network'],'training':c['training'],'solver':c['solver'],'mesh_policy':c['mesh'],'mesh_certificate':meshcert,
            'config_sha256':digest(c),'initial_mesh_sha256':hashlib.sha256(points.tobytes()+tri.tobytes()).hexdigest(),
            'time_method':'generalized Houbolt actual nodes; aligned 5,19.3,27us; dt multiplier2 after27us','phase_model':'P1 AT2 spectral Hlag, hardmax Hcommit',
            'reference_fields_read':False,'fresh_architecture_from_t0':False,'physical_units':'SI',

            'architecture_adoption_after_commit_us':{'side':5.,'root':19.3},'energy_policy':'record'}
        manifest=sources();memory.SCRATCH=out/'SCRATCH'
        original_box=phase_v2.phase_fem.solve_box_active_set
        def configured_box(*args,**kwargs):
            kwargs.update(max_iter=200 if p.get('_target_time_s',0)<=32.4e-6+1e-14 else 600,mult_rtol=1e-14);return original_box(*args,**kwargs)
        phase_v2.phase_fem.solve_box_active_set=configured_box
        old=out/'RUN_MANIFEST.json'
        if old.exists():
            if not resume:raise ValueError('EXISTING_RUN_REQUIRES_RESUME')
            rm=load(old)
            if rm['config_sha256']!=digest(c) or rm['source_manifest']!=manifest:raise ValueError('RESUME_CONFIG_OR_SOURCE_DRIFT')
            prior=load(statusfile);last=int(prior.get('last_committed',0));rows=prior.get('rows',[])
            if last:
                cp=out/f'step_{last:04d}/COMMITTED'
                state,weights,geometry,observer,meta=load_commit(cp,expected_contract=contract,expected_sources=manifest,expected_step=last,expected_time_s=times[last])
                points,tri,fixed=state['points'],state['triangles'],state['fixed']
                if model is not None:model=prepare(c,bounds,geometry,p['ell'],time_s=times[last],device=device);model.load_state_dict(weights,strict=True)
                calibration=meta['metadata']['calibration'];parent_comp=meta['metadata']['rounds'][-1]['energy_components'];parent_ref=sha(cp/'COMMIT_MANIFEST.json')
                first_reach=meta['metadata'].get('d0p5_first_root_reach_s')
            else:
                with np.load(out/'T0_PHYSICAL_STATE.npz',allow_pickle=False) as z:
                    state={k:z[k].copy() for k in z.files if k!='startup_acceleration'}
                calibration={};parent_comp=components(points,tri,state,p,0.);parent_ref='GENESIS_PHYSICAL_ZERO_FULL_ARCHITECTURE'
        else:
            state,acc=consistent_houbolt_start('sent',points,tri,{},fixed,p);state['boundary_edges']=mesh['boundary_edges']
            state.update(committed_ledger_fields('sent',points,fixed,state['boundary_reaction'],0.))
            calibration={};parent_comp=components(points,tri,state,p,0.);parent_ref='GENESIS_PHYSICAL_ZERO_FULL_ARCHITECTURE'
            atomic(old,{'schema':'SENT_RUN_V1','config':c,'config_sha256':digest(c),'case_contract':contract,
                'source_manifest':manifest,'fresh_start':True,'old_weights_or_fields_loaded':False,'network_initialization_seed':c['seed'],
                'reference_fields_read':False,'device':device,'created_utc':utc(),
                'history_model':'spectral tension'})
            atomic(out/'MESH_CERTIFICATE.json',meshcert);np.savez_compressed(out/'INITIAL_MESH.npz',**mesh)
            np.savez_compressed(out/'T0_PHYSICAL_STATE.npz',**state,startup_acceleration=acc)
        status.update(status='RUNNING',last_committed=last,target=steps,rows=rows,config_sha256=digest(c));atomic(statusfile,status)
        for step in range(last+1,steps+1):
            p['dt']=float(times[step]-times[step-1])
            p['_target_time_s']=float(times[step])
            if time.monotonic()>=deadline:status.update(status='STOPPED_WALL_BUDGET',exit_reason='EXPLICIT_WALL_CAP');break
            if stop_file and Path(stop_file).exists():status.update(status='STOPPED_BEFORE_NEXT_STEP',exit_reason='STOP_FILE');break
            if shutil.disk_usage(out).free<4*1024**3:raise RuntimeError('DISK_GUARD_4GIB')
            unfinished=out/f'step_{step:04d}'
            if unfinished.exists():
                if (unfinished/'COMMITTED').exists():raise RuntimeError('STATUS_TRAILS_VALID_COMMIT_REQUIRES_RECONCILIATION')
                raise RuntimeError('OUTPUT_CONTAINS_UNFINISHED_STEP')
            totalstepstart=time.monotonic();timings={k:0. for k in ('mesh_geometry','assembly','training','features','rank_reduction','ritz','phase','audit')}
            mesh_transfer=None;phase_clock=time.monotonic()
            if c['mesh']['adaptive'] and state['damage'].max()>=.15:
                adapted,cert,P=adapt_parent(state,p,fixed_dofs_fn=lambda x:fixed_dofs_from_points('sent',x),force_fn=lambda x,t:np.zeros(2*len(x)),
                    max_passes=c['mesh']['max_passes'],node_cap=c['mesh']['node_cap'])
                if cert['changed']:
                    state=adapted;points,tri,fixed=state['points'],state['triangles'],state['fixed']
                    parent_comp=components(points,tri,state,p,float(state['external_work']))
                    mesh_transfer=store_mesh_artifacts(out/'MESHES',state,cert,P)
                    certpath=Path(mesh_transfer['certificate_path'])
                    atomic(certpath,relative_artifact_paths(load(certpath),out))
                    mesh_transfer=relative_artifact_paths(mesh_transfer,out)
            nextg,nextobs,ga=update_case_geometry(points,tri,state['damage'],q,step=step-1,previous_observer=observer,previous_geometry=geometry)
            if model is not None:model=prepare(c,bounds,nextg,p['ell'],time_s=times[step-1],old=model,previous_geometry=geometry,device=device)
            geometry,observer=nextg,nextobs
            timings['mesh_geometry']+=time.monotonic()-phase_clock
            stepstart=time.monotonic();t=float(times[step]);lift=lifting('sent',points,{},t).reshape(-1)
            parent=state;pd=parent['damage'].copy();pH=parent['history'].copy();u=parent['displacement'].ravel().copy();d=pd.copy()
            previous_energy=None;anchor=None;Q=None;rounds=[];training={};rank={};accepted=None

            phase=None
            for rnd in range(1,c['solver']['round_cap']+1):
                if time.monotonic()>=deadline:raise TimeoutError('STEP_WALL_BUDGET_NO_PARTIAL_COMMIT')
                oldu,oldd=u.copy(),d.copy();phase_clock=time.monotonic();A,b,mass=displacement_system(parent,p,d);rhs=b-A@lift
                if previous_energy is None:
                    prob0=phase_v2.assemble_phase_problem(points,tri,pH,pd,gc=p['gc'],ell=p['ell'])
                    previous_energy=_total_energy(A,b,u,prob0.matrix,prob0.rhs,d);phase_v2._issued.pop(id(prob0),None)
                timings['assembly']+=time.monotonic()-phase_clock
                base=parent['displacement'].ravel()-lift
                base[fixed]=0.
                if c['solver']['route']=='direct':
                    free=np.setdiff1d(np.arange(len(rhs)),fixed);x=np.zeros_like(rhs);x[free]=spsolve(A[free][:,free],rhs[free]);solved={'energy_drop':None}
                    training={'origin':'DIRECT_SPARSE_SAME_SPECTRAL_MODEL','reference_inputs_used':False}
                else:
                    if rnd<=c['training']['trained_rounds']:
                        local=copy.deepcopy(c)
                        local['_fixed']=fixed
                        phase_clock=time.monotonic()
                        trained=train_increment(model,points,A,rhs,base,local,deadline)
                        timings['training']+=time.monotonic()-phase_clock
                        anchor=trained['field']
                        training={k:v for k,v in trained.items() if k!='field'}
                        phase_clock=time.monotonic()
                        basis=memory.features(model,points,fixed)
                        timings['features']+=time.monotonic()-phase_clock
                        phase_clock=time.monotonic()
                        Q,rank=memory.reduce_physical_basis(A,basis,physical_spd_verified=True)
                        del basis
                        timings['rank_reduction']+=time.monotonic()-phase_clock
                    phase_clock=time.monotonic()
                    solved=memory.solve_subspace(A,rhs,anchor,Q,fixed=fixed,u_char=p['ell'],mass_diagonal=mass,mu=0.)
                    x=solved['field']
                    timings['ritz']+=time.monotonic()-phase_clock
                u=x+lift;drive=spectral_driver(points,tri,u.reshape(-1,2),p['lame_lambda'],p['lame_mu']);Hc=np.maximum(pH,drive)
                phase_clock=time.monotonic()
                if phase is None:
                    problem=phase_v2.assemble_phase_problem(points,tri,pH,pd,gc=p['gc'],ell=p['ell']);phase=phase_v2.solve_phase_fem(problem)
                    phase.certificate.update(mult_rtol=1e-14,max_iter=200 if t<=32.4e-6+1e-14 else 600)
                else:

                    gate=phase_v2.assess_phase(problem.matrix,problem.rhs,phase.damage,pd)
                    if not gate['passed']:raise ValueError('CACHED_PHASE_KKT_FAILURE')
                timings['phase']+=time.monotonic()-phase_clock;phase_clock=time.monotonic()
                d=phase.damage
                fA,fb,fm=displacement_system(parent,p,d);frhs=fb-fA@lift
                residual=residual_metrics(fA,frhs,x,mass_diagonal=fm,u_char=p['ell'],tau=TAU,fixed=fixed)
                energy=_total_energy(fA,fb,u,problem.matrix,problem.rhs,d)
                du=float(np.linalg.norm(u-oldu)/max(np.linalg.norm(u),1e-14));dd=float(np.linalg.norm(d-oldd)/max(np.linalg.norm(d),1e-14));de=abs(energy-previous_energy)/max(abs(energy),1e-14)
                coupled=max(du,dd,de)<=c['solver']['coupling_limit']
                candidate=advance_history(parent,u.reshape(-1,2),d,Hc,drive,p['dt']);reaction=fA@u-fb
                dW,ledger=increment_from_committed_parent('sent',parent,current_points=points,current_fixed=fixed,current_reaction=reaction,current_time_s=t)
                W=float(parent['external_work'])+dW;comp=components(points,tri,candidate,p,W);balance=energy_balance(comp,parent_comp,dW)
                raw=assess_candidate_v2(x,d,pH,parent_d=pd,parent_H=pH,fixed=fixed,res_rel=residual['res_rel'],balance=balance,
                    calibration=calibration,elapsed=time.monotonic()-stepstart,energies=comp,phase_converged=phase.passed,coupled=coupled,current_time_s=t,ramp_end_s=q['ramp_s'])
                gate=gate_policy(raw,c);bc=float(np.max(abs(u[fixed]-lift[fixed]),initial=0.))
                pc=copy.deepcopy(phase.certificate);pc['same_qp_reuse']=rnd>1;pc['actual_new_factorizations']=0 if rnd>1 else pc['n_factorizations']
                row={'round':rnd,'du':du,'dd':dd,'de':de,'coupled':coupled,'residual':residual,'gate':gate,'gate_before_policy':raw,
                    'energy_components':comp,'energy_balance':balance,'phase_certificate':pc,'training':training,'basis_rank':rank,
                    'ritz_energy_drop':solved['energy_drop'],'bc_max_abs_error':bc,'geometry_audit':ga,'H_commit_finite_monotone':bool(np.isfinite(Hc).all() and np.all(Hc>=pH))}
                if not row['H_commit_finite_monotone']:raise ValueError('H_COMMIT_INTEGRITY')
                timings['audit']+=time.monotonic()-phase_clock
                rounds.append(row);rd=out/f'step_{step:04d}/round_{rnd:02d}';rd.mkdir(parents=True,exist_ok=False)
                atomic(rd/'METADATA.json',row);np.savez_compressed(rd/'H_SOLVE.npz',H_solve=pH)
                previous_energy=energy
                if not gate['passed']:raise ValueError('PHYSICAL_HARD_GATE:'+gate['reason'])
                if coupled:
                    candidate.update(points=points,triangles=tri,fixed=fixed,boundary_edges=state['boundary_edges'],force=np.zeros(2*len(points)),
                        boundary_reaction=reaction,external_work=np.asarray(W),**ledger)
                    state=candidate;calibration=committed_calibration(calibration,residual['res_rel'],balance);parent_comp=comp;accepted=True;break
            if accepted is None:raise RuntimeError('COUPLING_ROUND_CAP_NO_COMMIT')
            event,first_reach=observe(state,step,t/step,first_reach,p['ell'])
            if model is not None:model=prepare(c,bounds,geometry,p['ell'],time_s=t,old=model,device=device)
            cp=out/f'step_{step:04d}/COMMITTED'
            meta={'step':step,'time_s':t,'rounds':rounds,'calibration':calibration,'geometry':geometry,'geometry_audit':ga,'mesh_transfer':mesh_transfer,
                'wall_seconds':time.monotonic()-totalstepstart,'component_seconds_before_checkpoint':timings,
                'source_manifest':manifest,'config_sha256':digest(c),'reference_fields_read':False,
                'completion_event':event,'d0p5_first_root_reach_s':first_reach,'model_id':contract['model_id'],'case':'SENT'}
            phase_clock=time.monotonic();atomic_commit(cp,fields={k:v for k,v in state.items() if isinstance(v,np.ndarray)},model_state={} if model is None else model.state_dict(),
                geometry=geometry,observer=observer,case_contract=contract,source_manifest=manifest,step=step,time_s=t,parent=parent_ref,
                history_times_s=state['time_history_s'].tolist(),metadata=meta)
            parent_ref=sha(cp/'COMMIT_MANIFEST.json');atomic(cp.parent/'STEP_DONE.json',{'step':step,'commit_manifest_sha256':parent_ref})
            timings['checkpoint_write']=time.monotonic()-phase_clock;timings['total']=time.monotonic()-totalstepstart
            atomic(cp.parent/'COMPONENT_TIMING.json',timings)
            last=step;rows.append({'step':step,'time_s':t,'rounds':len(rounds),'wall_seconds':meta['wall_seconds'],'res_rel':residual['res_rel'],
                'cum_bal':gate['cum_bal'],'max_damage':float(d.max()),'nodes':len(points),'component_seconds':timings})
            status.update(status='RUNNING',last_committed=last,rows=rows,latest_event=event,latest_commit_manifest_sha256=parent_ref);atomic(statusfile,status)
            if event['completion_confirmed'] and c['resources']['stop_at_completion'] and not continue_until:
                status.update(status='COMPLETE_THROUGH_BOTH_THRESHOLDS',exit_reason='D0P5_PERSISTENT_AND_D0P99_ROOT_CONNECTED');break
            if stop_file and Path(stop_file).exists():status.update(status='STOPPED_AFTER_COMMIT',exit_reason='STOP_FILE');break
        else:status.update(status='COMPLETE_REQUESTED_WINDOW',exit_reason='REQUESTED_STEPS_COMPLETED')
        return status
    except BaseException as e:
        status.update(status='STOPPED_ERROR',exit_reason=repr(e),traceback=traceback.format_exc(),last_committed=last,rows=rows)
        atomic(out/'FAILURE.json',status);raise
    finally:
        if 'original_box' in locals():phase_v2.phase_fem.solve_box_active_set=original_box
        status.update(ended_utc=utc(),elapsed_wall_seconds=time.monotonic()-started,last_committed=last)
        atomic(statusfile,status);lock.unlink(missing_ok=True)
