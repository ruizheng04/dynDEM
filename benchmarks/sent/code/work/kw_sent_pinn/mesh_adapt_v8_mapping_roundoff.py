import numpy as np
from scipy import sparse
from work.kw_sent_pinn import mesh_adapt_v7_targeted_quality as base
TransferError=base.TransferError
LAST_CERTIFICATES=[]
def validate_mapping(op,ot,mesh,P):
 P=sparse.csr_matrix(P,copy=True);P.eliminate_zeros();parents=np.asarray(mesh.parent_cells)
 if parents.shape!=(len(mesh.triangles),) or not np.issubdtype(parents.dtype,np.integer) or np.any(parents<0) or np.any(parents>=len(ot)):raise TransferError('bad parent cell mapping')
 if P.shape!=(len(mesh.points),len(op)) or not np.isfinite(P.data).all() or np.any(P.data<0):raise TransferError('invalid interpolation map')
 if np.max(abs(np.asarray(P.sum(axis=1)).ravel()-1))>1e-13:raise TransferError('interpolation row sum')
 nc=len(parents);row=np.broadcast_to(mesh.triangles[:,:,None],(nc,3,3)).ravel();col=np.broadcast_to(ot[parents,None,:],(nc,3,3)).ravel();w=np.asarray(P[row,col]).reshape(nc,3,3)

 if np.any(P.getnnz(axis=1)[mesh.triangles]!=np.count_nonzero(w,axis=2)):raise TransferError('P has support outside mapped parent')
 if np.any(w<0) or np.max(abs(w.sum(2)-1))>1e-13:raise TransferError('P not parent-local convex shapes')
 ov,oa,_=base._geometry(op,ot);cv,ca,_=base._geometry(mesh.points,mesh.triangles)
 if np.any(oa<=0) or np.any(ca<=0):raise TransferError('nonpositive parent/child area')
 v=ov[parents];eps=np.finfo(float).eps;gamma3=3*eps/(1-3*eps)


 reconstructed=np.einsum('cjk,ckl->cjl',w.astype(np.longdouble),v.astype(np.longdouble));ce=(gamma3+eps)*np.einsum('cjk,ckl->cjl',w,np.abs(v))
 coord_error=np.abs(cv.astype(np.longdouble)-reconstructed)
 if np.any(coord_error>ce):raise TransferError('child coordinate differs beyond convex interpolation roundoff')
 e1,e2=v[:,1]-v[:,0],v[:,2]-v[:,0];dx=cv-v[:,:1]
 a=(dx[:,:,0]*e2[:,None,1]-dx[:,:,1]*e2[:,None,0])/oa[parents,None];b=(e1[:,None,0]*dx[:,:,1]-e1[:,None,1]*dx[:,:,0])/oa[parents,None]


 de=ce+eps*np.abs(dx);den=oa[parents,None]
 ba=(de[:,:,0]*abs(e2[:,None,1])+de[:,:,1]*abs(e2[:,None,0])+8*eps*(abs(dx[:,:,0]*e2[:,None,1])+abs(dx[:,:,1]*e2[:,None,0])))/den
 bb=(abs(e1[:,None,0])*de[:,:,1]+abs(e1[:,None,1])*de[:,:,0]+8*eps*(abs(e1[:,None,0]*dx[:,:,1])+abs(e1[:,None,1]*dx[:,:,0])))/den
 if np.any(abs(a-w[:,:,1])>ba) or np.any(abs(b-w[:,:,2])>bb):raise TransferError('inverse P1 shapes exceed local forward-error bound')


 wa=w[:,1]-w[:,0];wb=w[:,2]-w[:,0];ratio=wa[:,1]*wb[:,2]-wa[:,2]*wb[:,1]
 if np.any(ratio<=0) or np.max(abs(np.bincount(parents,weights=ratio,minlength=len(ot))-1))>1e-13:raise TransferError('incomplete parent-reference partition')
 c1,c2=cv[:,1]-cv[:,0],cv[:,2]-cv[:,0];d1=ce[:,1]+ce[:,0]+eps*abs(c1);d2=ce[:,2]+ce[:,0]+eps*abs(c2)
 area_bound=abs(c1[:,0])*d2[:,1]+abs(c1[:,1])*d2[:,0]+abs(c2[:,0])*d1[:,1]+abs(c2[:,1])*d1[:,0]+d1[:,0]*d2[:,1]+d1[:,1]*d2[:,0]+8*eps*(abs(c1[:,0]*c2[:,1])+abs(c1[:,1]*c2[:,0]))
 old_area_bound=8*eps*(abs(e1[:,0]*e2[:,1])+abs(e1[:,1]*e2[:,0]))
 if np.any(abs(ca-ratio*oa[parents])>area_bound+ratio*old_area_bound):raise TransferError('physical child area beyond geometric forward-error bound')
 cert={'schema':'PARENT_LOCAL_MAPPING_ROUNDOFF_V1','min_inverse_weight':float(np.min(np.stack((1-a-b,a,b)))),'max_inverse_shape_error':float(max(abs(a-w[:,:,1]).max(),abs(b-w[:,:,2]).max())),'max_local_inverse_error_bound':float(max(ba.max(),bb.max())),'max_coordinate_error_m':float(coord_error.max()),'max_coordinate_roundoff_bound_m':float(ce.max()),'parent_reference_partition_error':float(abs(np.bincount(parents,weights=ratio,minlength=len(ot))-1).max()),'physical_partition_relative_error':float((abs(np.bincount(parents,weights=ca,minlength=len(ot))-oa)/oa).max()),'nonnegative_parent_local_P':True,'remote_support_rejected':True,'refiner_changed':False}
 LAST_CERTIFICATES.append(cert);return cert
def adapt_parent(*args,**kwargs):
 original=base.validate_mapping;LAST_CERTIFICATES.clear();base.validate_mapping=validate_mapping
 try:
  transferred,certificate,P=base.adapt_parent(*args,**kwargs)
  certificate['mapping_roundoff_certificate']=list(LAST_CERTIFICATES);return transferred,certificate,P
 finally:base.validate_mapping=original
