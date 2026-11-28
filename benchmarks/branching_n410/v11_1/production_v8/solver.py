import hashlib
import numpy as np
import torch
from .native_api import load as native_load
from .n410_cheby import units
from .n410_cheby.module_registry import N410Modules
from .n410_cheby.phase_solve import solve_box_strict
from .energy import free_basis,head_solve,value
from .training import EnergyTrainer,parameter_sha
from .state import predictor,advance,verify_commit

def assemble(parent):
    native=native_load();si=units.to_si_physics()
    pp=native['pure_phase_fem_v17'].assemble_phase_problem(parent['points'],parent['triangles'],parent['history'],parent['damage'],gc=si['gc'],ell=si['ell'])
    d,kkt=solve_box_strict(pp.matrix,pp.rhs,parent['damage'],1.,tol=1e-8)
    K,M,A=native['pure_physics_v1'].displacement_matrices(parent['points'],parent['triangles'],d,lame_lambda=si['lame_lambda'],lame_mu=si['lame_mu'],density=si['density'],dt=si['dt'],residual_stiffness=si['residual_stiffness'])
    fixed=np.asarray(parent['fixed']);free=np.setdiff1d(np.arange(A.shape[0]),fixed)
    b=(2*si['density']/si['dt']**2)*(M@predictor(parent).reshape(-1))+parent['force'].reshape(-1)
    anchor=parent['displacement'].reshape(-1).copy();r=(b-A@anchor)[free];A_ff=A[free][:,free].tocsr()
    hist=[(parent[a]-parent[b]).reshape(-1) for a,b in (('displacement','previous_displacement_1'),('previous_displacement_1','previous_displacement_2'),('previous_displacement_2','previous_displacement_3'))]
    for h in hist:h[fixed]=0.;h/=max(np.linalg.norm(h),1e-30)
    Z=np.column_stack(hist)[free]
    return {'A':A,'K':K,'M':M,'b':b,'A_ff':A_ff,'r':r,'anchor':anchor,'Z':Z,'d':d,'kkt':kkt,'free':free,'fixed':fixed,'pp':pp}

def representation(model,points,free,anchor,Z,c,chunk_nodes):

    u=anchor.copy();u[free]+=Z@c[:Z.shape[1]]
    full=np.zeros_like(anchor)
    with torch.no_grad():
        for first in range(0,len(points),chunk_nodes):
            end=min(first+chunk_nodes,len(points));full[2*first:2*end]=model.correction(points[first:end]).numpy().reshape(-1)
    u[free]+=full[free]
    return u
