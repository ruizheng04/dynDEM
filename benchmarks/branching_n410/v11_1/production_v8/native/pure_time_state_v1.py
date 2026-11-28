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
