import numpy as np

def value(z,A,r):return float(.5*z@(A@z)-r@z)
def head_solve(C,A,r,rcond=1e-10,column_block=32):

    C=np.asarray(C,dtype=np.float64)
    norms=np.linalg.norm(C,axis=0);norms[norms==0]=1
    m=C.shape[1];rhs=(C.T@r)/norms
    nrows=C.shape[0]

    if m>1:
        nz=np.any(C!=0.0,axis=1)
        if nz.all():
            support=None
        else:
            support=np.flatnonzero(nz)
            if support.size==0:
                support=None
            elif support.size>0.5*nrows:
                support=None
    else:
        support=None
    if support is None:
        G=np.empty((m,m))
        for j in range(0,m,column_block):
            end=min(j+column_block,m)
            G[:,j:end]=C.T@(A@C[:,j:end])
    else:


        Cs=C[support]
        As=A[support][:,support] if hasattr(A,'tocsr') else A[np.ix_(support,support)]
        As=As.tocsr() if hasattr(As,'tocsr') else As
        G=np.empty((m,m))
        for j in range(0,m,column_block):
            end=min(j+column_block,m)
            G[:,j:end]=C[support].T@(As@Cs[:,j:end])
    G/=norms[:,None];G/=norms[None,:];G=.5*(G+G.T)
    eig,U=np.linalg.eigh(G);cutoff=rcond*max(float(eig[-1]),0)
    keep=eig>cutoff
    if not keep.any():return np.zeros(m),{'rank':0,'columns':m,'condition':float('inf'),'stationarity':float(np.linalg.norm(rhs))}
    cn=U[:,keep]@((U[:,keep].T@rhs)/eig[keep]);c=cn/norms
    stationarity=float(np.linalg.norm(G@cn-rhs))
    return c,{'rank':int(keep.sum()),'columns':m,'condition':float(eig[-1]/eig[keep][0]),'stationarity':stationarity,'relative_stationarity':stationarity/max(float(np.linalg.norm(rhs)),1e-30),'max_eigenvalue':float(eig[-1]),'min_retained_eigenvalue':float(eig[keep][0])}

def free_basis(model,points,free,history,chunk_nodes=2048):

    import torch
    free=np.asarray(free);n=len(points);h=history.shape[1]
    C=np.zeros((len(free),h+model.head_columns),dtype=np.float64);C[:,:h]=history
    mask=None
    if hasattr(model,'support_mask'):
        try:mask=model.support_mask(points)
        except Exception:mask=None
    if mask is not None and not mask.all():
        idx=np.flatnonzero(mask);dofs=np.empty(2*len(idx),dtype=np.int64)
        dofs[0::2]=2*idx;dofs[1::2]=2*idx+1
        pos=np.searchsorted(free,dofs);ok=pos<len(free)
        ok2=np.zeros(len(dofs),bool);ok2[ok]=free[pos[ok]]==dofs[ok]
        if not ok2.any():return C
        rows=pos[ok2];keep=np.flatnonzero(ok2)
        for first in range(0,len(idx),chunk_nodes):
            end=min(first+chunk_nodes,len(idx))
            with torch.no_grad():B=model.basis(points[idx[first:end]]).detach().cpu().numpy()
            local=np.zeros(2*(end-first),bool)

            sel=(keep//2>=first)&(keep//2<end)
            if not sel.any():continue
            k=keep[sel];local=2*(k//2-first)+(k%2)
            C[rows[sel],h:]=B[local]
        return C
    for first in range(0,n,chunk_nodes):
        end=min(first+chunk_nodes,n)
        lo=np.searchsorted(free,2*first);hi=np.searchsorted(free,2*end)
        local=free[lo:hi]-2*first
        with torch.no_grad():B=model.basis(points[first:end]).detach().cpu().numpy()
        C[lo:hi,h:]=B[local]
    return C

def envelope_backward(model,points,free,residual,c_nn,chunk_nodes=2048):

    import torch
    free=np.asarray(free)
    c=torch.as_tensor(c_nn,dtype=torch.float64)
    for first in range(0,len(points),chunk_nodes):
        end=min(first+chunk_nodes,len(points));lo=np.searchsorted(free,2*first);hi=np.searchsorted(free,2*end)
        if hi==lo:continue
        rows=torch.as_tensor(free[lo:hi]-2*first,dtype=torch.int64)
        B=model.basis(points[first:end])
        nn=B[rows]@c
        (nn*torch.as_tensor(residual[lo:hi],dtype=torch.float64)).sum().backward()
