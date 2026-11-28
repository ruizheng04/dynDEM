import numpy as np
L=.005;E=275e9;ELL=20e-6;KAPPA=1e-7;GC=200.
def width(x,d,q):
 a=d[:-1];b=d[1:];h=np.diff(x);both=(a>=q)&(b>=q);cross=(a-q)*(b-q)<0
 return float(np.sum(h[both])+np.sum(h[cross]*np.abs(np.maximum(a[cross],b[cross])-q)/np.abs(b[cross]-a[cross])))
def gamma(x,d):
 h=np.diff(x);return float(GC/2*np.sum(h*(d[:-1]**2+d[:-1]*d[1:]+d[1:]**2)/(3*ELL)+ELL*np.diff(d)**2/h))
def cod(x,u,mult=4):
 return float(np.interp(L/2+mult*ELL,x,u)-np.interp(L/2-mult*ELL,x,u))
def compare(xa,ua,da,xb,ub,db):

 z=np.unique(np.round(np.r_[xa,xb],15));left=z[:-1];h=np.diff(z);mid=left+h/2
 ia=np.clip(np.searchsorted(xa,mid)-1,0,len(xa)-2);ib=np.clip(np.searchsorted(xb,mid)-1,0,len(xb)-2)
 ea=np.diff(ua)/np.diff(xa);eb=np.diff(ub)/np.diff(xb);de=ea[ia]-eb[ib]
 nodes,weights=np.polynomial.legendre.leggauss(3);pt=mid[:,None]+h[:,None]*nodes/2
 def interp(x,v,i):return v[i,None]+(pt-x[i,None])*(np.diff(v)/np.diff(x))[i,None]
 au=interp(xa,ua,ia);bu=interp(xb,ub,ib);ad=interp(xa,da,ia);bd=interp(xb,db,ib);ga=(1-ad)**2+KAPPA;gb=(1-bd)**2+KAPPA
 def integral(v):return np.sum(h[:,None]*weights[None,:]*v/2)/L
 stress=E*(ga*ea[ia,None]-gb*eb[ib,None]);raw_sq=h*de**2/L;stress_sq=h*np.sum(weights*stress**2,axis=1)/(2*L)

 r=np.abs(mid-L/2);regions={'core':r<=2*ELL,'shoulder':(r>2*ELL)&(r<=8*ELL),'bulk':r>8*ELL}
 out=dict(u_RMS_m=float(np.sqrt(integral((au-bu)**2))),d_RMS=float(np.sqrt(integral((ad-bd)**2))),raw_strain_RMS=float(np.sqrt(raw_sq.sum())),weighted_strain_RMS_reference=float(np.sqrt(integral(gb*de[:,None]**2))),weighted_strain_RMS_symmetric=float(np.sqrt(integral((ga+gb)/2*de[:,None]**2))),stress_RMS_Pa=float(np.sqrt(stress_sq.sum())),reference_stress_RMS_Pa=float(np.sqrt(integral((E*gb*eb[ib,None])**2))),reference_raw_strain_RMS=float(np.sqrt(np.sum(h*eb[ib]**2)/L)),gamma_a=gamma(xa,da),gamma_b=gamma(xb,db),w05_a=width(xa,da,.5),w05_b=width(xb,db,.5),w09_a=width(xa,da,.9),w09_b=width(xb,db,.9),COD_gauge_4ell_a_m=cod(xa,ua),COD_gauge_4ell_b_m=cod(xb,ub),regions={})
 for n,m in regions.items():out['regions'][n]={'raw_error_squared_integral':float(raw_sq[m].sum()),'stress_error_squared_integral_Pa2':float(stress_sq[m].sum())}
 out['probes_strain_a']=np.interp([.001,.004],(xa[:-1]+xa[1:])/2,ea).tolist();out['probes_strain_b']=np.interp([.001,.004],(xb[:-1]+xb[1:])/2,eb).tolist()
 return out
def validate():
 xa=np.linspace(0,L,11);xb=np.linspace(0,L,23);a=compare(xa,2*xa,np.zeros(11),xb,xb,np.zeros(23))
 assert abs(a['raw_strain_RMS']-1)<1e-12 and abs(a['stress_RMS_Pa']/E-(1+KAPPA))<1e-12
 assert abs(a['u_RMS_m']-L/np.sqrt(3))<1e-12
 return {'linear_P1_union_exact':True,'g_stress_squared_gauss_degree':4,'gauss_points':3}
