import numpy as np

def external_load_vector(points,triangles,traction_y):
    points=np.asarray(points);tri=np.asarray(triangles)
    edges=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1)
    unique,counts=np.unique(edges,axis=0,return_counts=True);edges=unique[counts==1]
    mid=points[edges].mean(axis=1);lengths=np.linalg.norm(points[edges[:,1]]-points[edges[:,0]],axis=1)
    sign=np.isclose(mid[:,1],.2,atol=1e-10,rtol=0).astype(float)-np.isclose(mid[:,1],-.2,atol=1e-10,rtol=0).astype(float)
    force=np.zeros(points.size)
    for i in (0,1):np.add.at(force,2*edges[:,i]+1,.5*sign*traction_y*lengths)
    return force
