from pathlib import Path

import numpy as np
import torch
from scipy.sparse.linalg import spsolve
from pure_physics_v1 import displacement_matrices
from work.kw_sent_pinn.cases import CASES, physics, neural_output_scale
from work.kw_sent_pinn.geometry_v2 import initial_patch
from work.kw_pinn_spectral_v1.network_full_cheby_dynamic_v1 import FullChebyNetwork
from work.v24.network import freeze_geometry

def initial_state(case, points, triangles, fixed):
    n = len(points); m = len(triangles); zero = np.zeros((n,2),dtype=np.float64)
    return {"points":points,"triangles":triangles,"fixed":fixed,"force":np.zeros(2*n),
            "displacement":zero.copy(),"previous_displacement_1":zero.copy(),
            "previous_displacement_2":zero.copy(),"previous_displacement_3":zero.copy(),
            "velocity":zero.copy(),"acceleration":zero.copy(),"damage":np.zeros(n),
            "history":np.zeros(m),"current_driving":np.zeros(m),"predictor":zero.copy()}

def consistent_houbolt_start(case,points,tri,groups,fixed,p):

    state=initial_state(case,points,tri,fixed);dt=p['dt'];q=CASES[case]
    a0=np.zeros((len(points),2))
    if case=='sent':
      scalar=6*q['amplitude_m']/q['ramp_s']**2;y0,y1=points[:,1].min(),points[:,1].max()
      a0[:,1]=scalar*(2*(points[:,1]-y0)/(y1-y0)-1)
    else:
      scalar=q['velocity_m_s']/q['ramp_s'];x0,x1=points[:,0].min(),points[:,0].max()
      a0[:,0]=scalar*(x1-points[:,0])/(x1-x0)
    _,M,_=displacement_matrices(points,tri,state['damage'],**{k:p[k] for k in ('lame_lambda','lame_mu','density','dt','residual_stiffness')})
    af=a0.reshape(-1);free=np.setdiff1d(np.arange(len(af)),fixed)
    af[free]=spsolve(M[free][:,free],-(M[free][:,fixed]@af[fixed]))
    state['previous_displacement_1']=(.5*dt**2*af).reshape(-1,2)
    state['previous_displacement_2']=(2*dt**2*af).reshape(-1,2)
    state['previous_displacement_3']=(4.5*dt**2*af).reshape(-1,2)

    state['boundary_reaction']=p['density']*(M@af)
    state['external_work']=np.array(0.)
    return state,af


def initialize():
    with np.load(Path(__file__).with_name("assets") / "mesh.npz", allow_pickle=False) as mesh:
        points, triangles, fixed = (mesh[key] for key in ("points", "triangles", "fixed"))
    parameters = physics("kw")
    parameters["dt"] = 0.05e-6
    state, acceleration = consistent_houbolt_start("kw", points, triangles, {}, fixed, parameters)
    bounds = (points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max())
    geometry = freeze_geometry(initial_patch(CASES["kw"]), ell=parameters["ell"], cartesian_qualified=True)
    model = FullChebyNetwork(bounds, geometry, parameters["ell"], seed=20260928,
                             output_scale=neural_output_scale("kw")).to(dtype=torch.float64)
    return state, acceleration, model


if __name__ == "__main__":
    state, acceleration, model = initialize()
    print(f"Nodes: {len(state['points'])}, elements: {len(state['triangles'])}")
