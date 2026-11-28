import inspect
import numpy as np
from sent_runtime.paths import ASSETS,EXTERNAL
from work.kw_sent_pinn import v4_mesh as v4
from work.kw_sent_pinn import mesh_adapt_v7_targeted_quality as adapt7
from work.kw_sent_pinn.mesh_adapt_v7_targeted_quality import boundary_edges,mesh_certificate
def metrics(mesh,ell):
    p,t=mesh['points'],mesh['triangles'];v=p[t]
    h=np.stack([np.linalg.norm(v[:,i]-v[:,j],axis=1) for i,j in ((0,1),(1,2),(2,0))],axis=1).max(axis=1)
    zone=v4.target_zone(p,t,np.array([.02,.02]),4*ell)
    return {'nodes':len(p),'triangles':len(t),'h_global_min_m':float(h.min()),'h_global_max_m':float(h.max()),
        'h_global_median_m':float(np.median(h)),'tip_zone_h_max_m':float(h[zone].max()),
        'tip_zone_h_over_ell_max':float(h[zone].max()/ell),'tip_zone_cells':int(zone.sum())}
def build(c):
    ell=c['ell_mm']*.001;scale=c['mesh']['scale']
    with np.load(ASSETS/'sent_native_geometry.npz',allow_pickle=False) as z:
        native={'points':z['points_mm']*.001,'triangles':z['triangles']}
    native['boundary_edges']=np.column_stack((boundary_edges(native['triangles']),np.ones(len(boundary_edges(native['triangles'])),dtype=int)))
    v4.CASES['sent']['ell_m']=ell;v4.load_case=lambda case:(v4.CASES[case],native)
    if c['mesh']['initial_refinement']=='none':mesh=native;cert={'status':'QA_OR_ABLATION_NATIVE_UNREFINED'}
    elif c['mesh']['initial_refinement']=='tip':
        src=inspect.getsource(v4.build_v4_mesh).replace('0.5 * ell','H_SCALE * 0.5 * ell').replace('maximum > 0.5 *','maximum > H_SCALE * 0.5 *')
        ns=dict(v4.__dict__,H_SCALE=scale);exec(compile(src,'portable_tip_target_h','exec'),ns)
        mesh,cert=ns['build_v4_mesh']('sent',max_passes=c['mesh']['max_passes'],node_cap=c['mesh']['node_cap'])
    else:
        from dynamic_dem.core_dynamic_ritz_v1.rrq034_phase_space import refine_p1_mesh
        mesh=native
        for _ in range(c['mesh']['max_passes']+1):
            p,t=mesh['points'],mesh['triangles'];v=p[t]
            h=np.stack([np.linalg.norm(v[:,i]-v[:,j],axis=1) for i,j in ((0,1),(1,2),(2,0))],axis=1).max(axis=1)
            marked=h>scale*ell/2*(1+1e-12)
            if not marked.any():break
            nxt=refine_p1_mesh(p,t,mesh['boundary_edges'],red_marked_cells=marked)
            if len(nxt.points)>c['mesh']['node_cap']:raise RuntimeError('INITIAL_GLOBAL_MESH_NODE_CAP')
            mesh={'points':nxt.points,'triangles':nxt.triangles,'boundary_edges':nxt.boundary_edges}
        else:raise RuntimeError('INITIAL_GLOBAL_MESH_PASS_CAP')
        cert={'status':'GLOBAL_GEOMETRY_ONLY_PRE_REFINEMENT'}
    cert.update(metrics(mesh,ell),local_target_h_m=scale*ell/2,
        definition='original native geometry; closed tip disk r<=4ell local target, original red/green refiner; scale is not a global h multiplier',
        geometry_source='bundled native mesh geometry only; no displacement, damage or reference history labels')
    mesh_certificate(mesh['points'],mesh['triangles'],mesh['boundary_edges'])
    adapt7.H_SCALE=scale
    return mesh,cert
