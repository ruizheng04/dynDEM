import numpy as np
from .native_api import load
from .n410_cheby import units
from .state import acceleration
def dual_norm(x,lumped):return float(np.sqrt(np.sum(np.asarray(x)**2/np.maximum(lumped,1e-300))))
class Diagnostics:
    def __init__(self,parent,sensor):
        self.native=load();self.si=units.to_si_physics();self.sensor=sensor
        self.G=self.native['pure_physics_v1'].assemble_at2_phase_hessian(points=parent['points'],triangles=parent['triangles'],element_history=np.zeros(len(parent['triangles'])),gc=self.si['gc'],length_scale=self.si['ell'])
        self.Kprev,self.M,_=self.native['pure_physics_v1'].displacement_matrices(parent['points'],parent['triangles'],parent['damage'],**{k:self.si[k] for k in ('lame_lambda','lame_mu','density','dt','residual_stiffness')})
        self.lumped=np.asarray(self.M.sum(axis=1)).reshape(-1)
    def energies(self,s,K):
        u=s['displacement'].reshape(-1);v=s['velocity'].reshape(-1);d=s['damage']
        return {'Psi_J_per_m':float(.5*u@(K@u)),'K_J_per_m':float(.5*self.si['density']*v@(self.M@v)),'Gamma_J_per_m':float(.5*d@(self.G@d))}
    def measure(self,parent,s,sysb,front):
        u=s['displacement'].reshape(-1);up=parent['displacement'].reshape(-1);du=u-up
        acc=acceleration(s['displacement'],parent,self.si['dt']).reshape(-1);K=sysb['K'];free=sysb['free'];lump=self.lumped[free]
        ku=(K@u)[free];ma=(self.si['density']*(self.M@acc))[free];f=s['force'][free];r=f-ku-ma
        den=dual_norm(ku,lump)+dual_norm(ma,lump)+dual_norm(f,lump)
        eta=dual_norm(r,lump)/max(den,1e-300)
        region=np.linalg.norm(s['points']-np.asarray(front['tip']),axis=1)<=8*self.si['ell'];local=region.repeat(2)[free]&(np.repeat(s['damage']<.95,2)[free])
        lden=dual_norm(ku[local],lump[local])+dual_norm(ma[local],lump[local])+dual_norm(f[local],lump[local])
        ep=self.energies(parent,self.Kprev);en=self.energies(s,K);delta={k:en[k]-ep[k] for k in ep}
        work=float(s['force']@du);din=float(self.si['density']*acc@(self.M@du)-delta['K_J_per_m']);delast=float(.5*du@(K@du));operator_change=float(.5*up@((self.Kprev-K)@up));signed=din+delast
        residual=work-delta['K_J_per_m']-delta['Psi_J_per_m']-delta['Gamma_J_per_m']-signed
        dd=s['damage']-parent['damage'];area=self.sensor.area;dd_elem=dd[self.sensor.T].mean(axis=1)
        outside=np.linalg.norm(self.sensor.centres-np.asarray(front['tip']),axis=1)>8*self.si['ell']
        data={'eta_dual_mass_lumped':eta,'eta_local_unsaturated_8ell':dual_norm(r[local],lump[local])/max(lden,1e-300),'dual_scale':'frozen geometric lumped M^-1, free DOF; not yet scientifically calibrated','physics_residual_vs_assembled_maxabs':float(np.max(np.abs(r-(sysb['b']-sysb['A']@u)[free]))),'energies':en,'delta_energy':delta,'delta_W_ext_J_per_m':work,'signed_discrete_work_correction_J_per_m':signed,'operator_change_J_per_m':operator_change,'unresolved_energy_defect_J_per_m':residual,'residual_work_J_per_m':float(r@du[free]),'ledger_identity_error_J_per_m':residual-(operator_change-delta['Gamma_J_per_m']+float(r@du[free])),'energy_status':'UNRESOLVED_ENERGY_DEFECT','Gamma_dot_W_per_m':delta['Gamma_J_per_m']/self.si['dt'],'Gamma_dot_is_tip_input_flux':False,'delta_d_max':float(dd.max()),'delta_d_area_m2':float(area@dd_elem),'new_d05_area_m2':float(area@((s['damage'][self.sensor.T].mean(axis=1)>=.5)&(parent['damage'][self.sensor.T].mean(axis=1)<.5))),'bulk_large_delta_d_area_m2':float(area[outside&(dd_elem>.2)].sum()),'delta_d_causal_label':'current phase increment uses previous H; pair with previous-step psi/H for next-step response'}
        self.Kprev=K
        return data
