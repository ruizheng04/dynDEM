from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import numpy as np
import run_membrane as r
from membrane_model import mesh,initial,material_values,parameters,energies
cfg=r.read(ROOT/'configs/main.json')
material=ROOT/'assets/gc_pixels.npz'
assert r.sha(material)=='8c85291108070407c58468f059fdd873ece1350f37d479f2a6722887ca29cade'
with np.load(material,allow_pickle=False) as z:pixels=z['gc_J_m2']
points,triangles,fixed=mesh(cfg['mesh_intervals'],cfg['length_m'])
state=initial(points,triangles,fixed,cfg)
gc=material_values(points,triangles,pixels,cfg['length_m'])
assert np.isfinite(gc).all() and (gc>0).all()
assert np.all(state['damage']==0) and np.all(state['history']==0)
model=r.make_model(cfg,'cpu')
audit=r.audit_modules()
print(json.dumps(dict(status='PASS_INPUT_AND_T0_INITIALIZATION',nodes=len(points),elements=len(triangles),gc_shape=list(gc.shape),gc_min=float(gc.min()),gc_max=float(gc.max()),parameters=sum(p.numel() for p in model.parameters()),source_closure=audit['passed'])))
