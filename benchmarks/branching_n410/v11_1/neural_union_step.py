import hashlib,time
import numpy as np
import torch
from production_v8.energy import head_solve,value
from production_v8.solver import representation
from residual_operator_consistent import own_features as point_features,train_direction as point_train
from residual_operator_pooled import own_features as pool_features,train_direction as pool_train
def network_sha(net):return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
def solve_union(m,P,state,sysb,front,C,rbase,rn,pn,proposals,progress):
    start=time.monotonic();all_dirs=[];arrays={};descriptors=[];reports={};opts={};heads={};versions={};nets={'point':rn,'pool':pn};fs={**state,'damage':sysb['d']}
    for name,features,train in [('point',point_features,point_train),('pool',pool_features,pool_train)]:
        before=network_sha(nets[name]);f1,s1=features(fs,sysb,rbase,front['tip']);p1,net,opt,report=train(f1,sysb['free'],sysb['A_ff'],rbase,s1,proposals=proposals,model=nets[name],progress=progress);nets[name]=net;opts[name]=opt;reports[name]=report;versions[name]={'before':before,'after':network_sha(net)}
        q1=np.column_stack([C,p1]);c1,h1=head_solve(q1,sysb['A_ff'],sysb['r']);z1=q1@c1;J1=value(z1,sysb['A_ff'],sysb['r']);u1=sysb['anchor'].copy();u1[sysb['free']]+=z1;r1=(sysb['b']-sysb['A']@u1)[sysb['free']];f2,s2=features(fs,sysb,r1,front['tip'])
        with torch.no_grad():p2=(net(torch.as_tensor(f2,dtype=torch.float64))*s2['output_scale_m']).numpy().reshape(-1)[sysb['free']]
        q2=np.column_stack([C,p1,p2]);c2,h2=head_solve(q2,sysb['A_ff'],sysb['r']);J2=value(q2@c2,sysb['A_ff'],sysb['r']);retained=2 if h2['rank']>h1['rank'] and J2<J1-1e-12 else 1
        heads[name]={'one_direction':h1,'two_direction':h2,'one_J':J1,'two_J':J2,'retained':retained,'second_new_training':False};arrays[name+'_features_1']=f1;arrays[name+'_features_2']=f2
        for j,p,s in [(1,p1,s1)]+([(2,p2,s2)] if retained==2 else []):all_dirs.append(p);descriptors.append({'network':name,'within_network_pass':j,'feature_key':name+'_features_'+str(j),'output_scale_m':s['output_scale_m'],'input_scales':s,'network_sha256':versions[name]['after']})
        del q1,q2
    Q=np.column_stack([C,*all_dirs]);cc,head=head_solve(Q,sysb['A_ff'],sysb['r']);z=Q@cc;J=value(z,sysb['A_ff'],sysb['r']);u=sysb['anchor'].copy();u[sysb['free']]+=z;nd=len(all_dirs);m.set_head_vector(cc[3:-nd]);recon=representation(m,P,sysb['free'],sysb['anchor'],sysb['Z'],cc[:-nd],2048)
    with torch.no_grad():
        for alpha,d in zip(cc[-nd:],descriptors):reconstructed=(nets[d['network']](torch.as_tensor(arrays[d['feature_key']],dtype=torch.float64))*d['output_scale_m']).numpy().reshape(-1)[sysb['free']];recon[sysb['free']]+=alpha*reconstructed
    error=float(np.max(np.abs(recon-u)));arrays.update(anchor=sysb['anchor'],Z=sysb['Z'],c=cc,free=sysb['free'],z=z,residual_output_scales=np.array([d['output_scale_m'] for d in descriptors]),residual_alphas=cc[-nd:]);return {'rn':nets['point'],'pn':nets['pool'],'ro':opts['point'],'po':opts['pool'],'rr':reports['point'],'pr':reports['pool'],'cc':cc,'z':z,'J':J,'u':u,'head':head,'error':error,'representation':arrays,'direction_order':descriptors,'network_versions':versions,'individual_heads':heads,'seconds':time.monotonic()-start}
