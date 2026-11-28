import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra

def mesh_graph(P,T):
    e=np.unique(np.sort(np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),axis=1),axis=0)
    w=np.linalg.norm(P[e[:,0]]-P[e[:,1]],axis=1)
    return coo_matrix((np.r_[w,w],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(P),len(P))).tocsr()
class FrontSensor:
    def __init__(self,P,T,ell=2.5e-4):
        self.P=P;self.T=T;self.ell=ell;self.G=mesh_graph(P,T)
        v=P[T];self.area=.5*np.abs(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]));self.centres=v.mean(axis=1)
    def observe(self,d,*,previous=None,time_s=None,threshold=.5):
        P=self.P;mask=d>=threshold;ids=np.flatnonzero(mask)

        ids=ids[np.lexsort((P[ids,1],P[ids,0]))]
        if not len(ids):return {'status':'NO_ROOT_FRONT','tips':[],'time_s':time_s,'confirmed':False}
        G=self.G[ids][:,ids].tocsr();G.sort_indices();ncomp,labels=connected_components(G,directed=False)

        seed=int(np.lexsort((P[ids,1],P[ids,0]))[0]);root=labels[seed];keep=np.flatnonzero(labels==root);root_ids=ids[keep]
        sub=G[keep][:,keep].tocsr();sub.sort_indices();seedsub=int(np.flatnonzero(keep==seed)[0]);dist,pred=dijkstra(sub,directed=False,indices=seedsub,return_predecessors=True)
        candidates=[]
        for k,node in enumerate(root_ids):
            nb=sub[k].indices
            if nb.size and dist[k]>=2*self.ell and dist[k]>=float(dist[nb].max())-1e-12:candidates.append((float(dist[k]),int(node),k))
        candidates.sort(key=lambda q:(q[0],P[q[1],0],P[q[1],1]),reverse=True)
        tips=[]
        for item in candidates:
            if all(np.linalg.norm(P[item[1]]-P[x[1]])>self.ell for x in tips):tips.append(item)
        tips=tips[:4]
        xmax=float(P[root_ids,0].max());front=root_ids[P[root_ids,0]>=xmax-.2*self.ell]
        centre=np.array([xmax,float(np.mean(P[front,1]))])
        maskroot=np.zeros(len(P),bool);maskroot[root_ids]=True
        band_area=float(self.area[np.all(maskroot[self.T],axis=1)].sum());length=max(float(dist.max()),self.ell)
        width=band_area/length
        candidate=False;fork=None
        if width<=4*self.ell:
            for i,a in enumerate(tips):
                for b in tips[i+1:]:
                    paths=[]
                    for item in (a,b):
                        k=item[2];path=[]
                        while k>=0 and k!=-9999:path.append(k);k=int(pred[k])
                        paths.append(set(path))
                    common=paths[0]&paths[1];depth=max((float(dist[k]) for k in common),default=0.)
                    sep=float(np.linalg.norm(P[a[1]]-P[b[1]]));arms=[a[0]-depth,b[0]-depth]
                    if depth>=1.5*self.ell and sep>=2*self.ell and min(arms)>=self.ell:
                        candidate=True;fork={'shared_stem_m':depth,'tip_separation_m':sep,'arm_geodesic_m':arms};break
                if candidate:break
        oldtip=np.asarray(previous.get('tip',centre)) if previous else centre
        dt=(time_s-previous['time_s']) if previous and previous.get('time_s') is not None and time_s is not None else None
        tip_delta=centre-oldtip;speed=float(np.linalg.norm(tip_delta)/dt) if dt and dt>0 else None
        out={'status':'MORPHOLOGY_CANDIDATE' if candidate else ('REJECTED_WIDE_BAND' if width>4*self.ell else 'SINGLE_FRONT'),'confirmed':False,'tip':centre.tolist(),'tips':[P[x[1]].tolist() for x in tips],'root_nodes':len(root_ids),'components':int(ncomp),'root_band_area_m2':band_area,'mean_band_width_m':width,'geodesic_length_m':length,'fork':fork,'time_s':time_s,'tip_velocity_m_s':speed,'tip_delta_m':tip_delta.tolist(),'threshold':threshold,'label':'ROOT_FRONT_SENSOR_NOT_G3_CONFIRMATION'}
        return out
    def sectors(self,state,parent,front):
        tip=np.asarray(front['tip']);rel=self.centres-tip;rad=np.linalg.norm(rel,axis=1);ell=self.ell
        masks={'process':rad<=8*ell,'forward':(rel[:,0]>=0)&(np.abs(rel[:,1])<=ell)&(rad<=8*ell),'upper':(rel[:,1]>.25*ell)&(rel[:,0]>=-ell)&(rad<=8*ell),'lower':(rel[:,1]<-.25*ell)&(rel[:,0]>=-ell)&(rad<=8*ell),'bulk':rad>8*ell}
        dd=np.mean((state['damage']-parent['damage'])[self.T],axis=1)
        return {name:{'area_m2':float(self.area[m].sum()),'psi_area_integral':float(self.area[m]@state['current_driving'][m]),'H_area_integral':float(self.area[m]@state['history'][m]),'delta_d_area_integral':float(self.area[m]@dd[m])} for name,m in masks.items()}
