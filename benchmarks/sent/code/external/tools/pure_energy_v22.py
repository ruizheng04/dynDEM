import numpy as np
from pure_physics_v1 import displacement_matrices,assemble_at2_phase_hessian
from pure_time_state_v1 import driving_energy
from pure_external_load_v22 import external_load_vector

class EnergyAudit:
    def __init__(self,data,physics):
        self.points=data['points'];self.tri=data['triangles'];self.p=physics
        self.force=np.array(data['force'],copy=True)
        self.G=assemble_at2_phase_hessian(points=self.points,triangles=self.tri,element_history=np.zeros(len(self.tri)),gc=physics['gc'],length_scale=physics['ell'])
        v=self.points[self.tri];e1=v[:,1]-v[:,0];e2=v[:,2]-v[:,0]
        self.det=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0];self.area=abs(self.det)/2
        self.e1=e1;self.e2=e2
    def components(self,fields):
        p=self.p;u=np.asarray(fields['displacement']);d=np.asarray(fields['damage']);v=np.asarray(fields['velocity']).ravel()
        K,M,_=displacement_matrices(self.points,self.tri,d,**{k:p[k] for k in ('lame_lambda','lame_mu','density','dt','residual_stiffness')})
        uf=u.ravel();du1=u[self.tri[:,1]]-u[self.tri[:,0]];du2=u[self.tri[:,2]]-u[self.tri[:,0]]
        dx=(du1*self.e2[:,1,None]-du2*self.e1[:,1,None])/self.det[:,None]
        dy=(-du1*self.e2[:,0,None]+du2*self.e1[:,0,None])/self.det[:,None]
        tr=dx[:,0]+dy[:,1]
        plus=driving_energy(self.points,self.tri,u,p['lame_lambda'],p['lame_mu'])
        minus=.5*(p['lame_lambda']+p['lame_mu'])*np.minimum(tr,0)**2
        a=1-d[self.tri];g=(np.sum(a*a,axis=1)+a[:,0]*a[:,1]+a[:,1]*a[:,2]+a[:,2]*a[:,0])/6+p['residual_stiffness']
        psi=float(.5*uf@(K@uf));split=float(np.sum(self.area*(g*plus+minus)))
        return dict(K=float(.5*p['density']*v@(M@v)),Psi=psi,Gamma=float(.5*d@(self.G@d)),W=float(self.force@uf),
                    Psi_split=split,Psi_split_minus_operator=split-psi)
    def delta_work(self,current,parent):return float(self.force@(current['displacement']-parent['displacement']).ravel())
