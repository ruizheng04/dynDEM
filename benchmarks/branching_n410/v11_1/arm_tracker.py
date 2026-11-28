import copy
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components,dijkstra
from production_v8.observer import mesh_graph

def legal_boundary(P,T,ell=.00025):
    e=np.sort(np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),axis=1);e,c=np.unique(e,axis=0,return_counts=True);e=e[c==1];lo=P.min(0);hi=P.max(0);mid=P[e].mean(1);tol=1e-10;outer=np.any((np.abs(mid-lo)<tol)|(np.abs(mid-hi)<tol),axis=1);nodes=np.unique(e[outer]);mask=np.zeros(len(P),bool);mask[nodes]=True
    notch_nodes=np.unique(e[~outer]);half=float(np.abs(P[notch_nodes,1]).max()) if len(notch_nodes) else 0.;entry=(np.abs(P[:,0]-lo[0])<tol)&(np.abs(P[:,1])<=half+ell);mask[entry]=False
    tags=[]
    for x,y in P:
        tags.append([name for name,hit in [('left',abs(x-lo[0])<tol),('right',abs(x-hi[0])<tol),('bottom',abs(y-lo[1])<tol),('top',abs(y-hi[1])<tol)] if hit] if mask[len(tags)] else [])
    return mask,tags,{'bounds_m':[lo.tolist(),hi.tolist()],'notch_halfwidth_m':half,'excluded_left_entry_halfheight_m':half+ell,'all_rectangle_sides_legal_except_entry':True,'material_separation':'NOT_EVALUATED'}

class ArmTracker:
    def __init__(self,P,T,d,labels,stem,bases,tips,root,metadata=None):
        self.P=P;self.T=T;self.G=mesh_graph(P,T);self.labels=labels.copy();self.stem=stem.astype(bool);self.bases=np.asarray(bases,dtype=int);self.root=int(root);self.previous_active=d>=.5;self.legal,self.tags,self.geometry=legal_boundary(P,T);self.meta=copy.deepcopy(metadata) if metadata else {'last_step':None,'tips_m':P[tips].tolist(),'count':[0,0],'first_contact':[None,None],'confirmed_contact':[None,None],'current_contact':[False,False],'frozen_centres':[None,None],'last_report':None}
    def component(self,mask,seed):
        ids=np.flatnonzero(mask)
        if not mask[seed]:return np.empty(0,dtype=int)
        _,lab=connected_components(self.G[ids][:,ids],directed=False);return ids[lab==lab[np.searchsorted(ids,seed)]]
    def update(self,state,centres=None):
        n=int(state['step'])
        if self.meta['last_step']==n:return self.meta['last_report']
        if self.meta['last_step'] is not None and n!=self.meta['last_step']+1:self.meta['count']=[0,0]
        active=state['damage']>=.5;rootids=self.component(active,self.root);rootmask=np.zeros(len(active),bool);rootmask[rootids]=True;eligible=rootmask&~self.stem;ids=np.flatnonzero(eligible);new=eligible&(self.labels==0);dist=[]
        for arm in (1,2):
            owned=self.component(active&(self.labels==arm),self.bases[arm-1]);allowed=eligible&((self.labels==0)|(self.labels==arm));walk=np.flatnonzero(allowed);sources=np.searchsorted(walk,owned[np.isin(owned,walk)]);result=np.full(len(active),np.inf)
            if len(sources):result[walk]=dijkstra(self.G[walk][:,walk],directed=False,indices=sources,min_only=True)
            dist.append(result[ids])
        for j in np.flatnonzero(new[ids]):
            a,b=dist[0][j],dist[1][j]
            if not np.isfinite(min(a,b)):continue
            if abs(a-b)<=1e-12:
                point=self.P[ids[j]];cost=[np.linalg.norm(point-np.asarray(t)) for t in self.meta['tips_m']];arm=1 if cost[0]<=cost[1] else 2
            else:arm=1 if a<b else 2
            self.labels[ids[j]]=arm
        reports=[];events=[]
        for i in (0,1):
            owned=self.component(active&(self.labels==i+1)&rootmask,self.bases[i]);contacts=owned[self.legal[owned]];old=self.meta['current_contact'][i];hit=bool(len(contacts));self.meta['current_contact'][i]=hit;self.meta['count'][i]=self.meta['count'][i]+1 if hit else 0
            if hit:
                contact=int(sorted(contacts,key=lambda k:tuple(self.P[k]))[0]);record={'step':n,'node':contact,'position_m':self.P[contact].tolist(),'boundary_tags':self.tags[contact],'root_and_own_base_connected':True}
                if self.meta['first_contact'][i] is None:self.meta['first_contact'][i]=record;events.append('arm'+str(i+1)+'_first_contact')
                if self.meta['count'][i]>=3 and self.meta['confirmed_contact'][i] is None:
                    self.meta['confirmed_contact'][i]=record;events.append('arm'+str(i+1)+'_confirmed_contact');self.meta['frozen_centres'][i]=list(centres[i]) if centres is not None else self.meta['tips_m'][i]
            if old and not hit:events.append('arm'+str(i+1)+'_contact_lost')
            tip=None
            if len(owned):
                ds=dijkstra(self.G[owned][:,owned],directed=False,indices=int(np.searchsorted(owned,self.bases[i])));candidates=np.flatnonzero((state['damage'][owned]>=.8)&np.isfinite(ds))
                if len(candidates):
                    maximum=float(ds[candidates].max());tied=owned[candidates[ds[candidates]>=maximum-1e-10]];previous=np.asarray(self.meta['tips_m'][i]);tip=int(sorted(tied,key=lambda k:(float(np.linalg.norm(self.P[k]-previous)),*self.P[k],i))[0]);self.meta['tips_m'][i]=self.P[tip].tolist()
            reports.append({'arm_id':i+1,'seed_base_node':int(self.bases[i]),'owned_base_connected_nodes':len(owned),'missing_tip':tip is None,'tip_node':tip,'tip_m':self.meta['tips_m'][i],'current_contact':hit,'contact_count':self.meta['count'][i],'confirmed_contact':self.meta['confirmed_contact'][i],'support_frozen':self.meta['confirmed_contact'][i] is not None})
        self.previous_active=active.copy();self.meta['last_step']=n;report={'step':n,'arms':reports,'first_contact':self.meta['first_contact'],'both_contact':all(self.meta['current_contact']),'both_confirmed':all(v is not None for v in self.meta['confirmed_contact']),'events':events,'material_separation':'NOT_EVALUATED','policy':'two_arms_3_consecutive_own_base_and_global_root_connected_legal_boundary'};self.meta['last_report']=report;state['lr_arm_labels']=self.labels.copy();state['lr_fixed_stem']=self.stem.copy();state['longrun_tracker']=copy.deepcopy(self.meta);return report
    def move_supports(self,m):
        if torch.count_nonzero(m.head_vector()):raise ValueError('TRACKING_REQUIRES_ZERO_HEAD_REANCHOR')
        raw=np.asarray(self.meta['tips_m']);old=m.side_centres.detach().numpy().copy();history=np.concatenate([m.side_target_history.detach().numpy()[1:],raw[None]],axis=0);target=np.median(history,axis=0);new=old.copy()
        for i in (0,1):
            if self.meta['confirmed_contact'][i] is not None:new[i]=np.asarray(self.meta['frozen_centres'][i]);history[:,i]=new[i];continue
            if self.meta['last_report']['arms'][i]['missing_tip']:continue
            delta=target[i]-old[i];norm=np.linalg.norm(delta)
            if norm>=.25*m.ell:new[i]+=delta*min(1.,.5*m.ell/norm)
        with torch.no_grad():m.side_centres.copy_(torch.as_tensor(new));m.side_target_history.copy_(torch.as_tensor(history))
        return {'old_centres_m':old.tolist(),'raw_fixed_identity_targets_m':raw.tolist(),'median3_targets_m':target.tolist(),'new_centres_m':new.tolist(),'maximum_move_m':.5*m.ell,'rule':'fixed seed identity/owned graph geodesic, not global xmax/dynamic y; validated median3,.25ell hysteresis,.5ell max preserved; freeze only confirmed contact'}
