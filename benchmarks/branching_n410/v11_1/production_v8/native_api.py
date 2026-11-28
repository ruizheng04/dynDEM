from pathlib import Path
import importlib,sys
NATIVE=Path(__file__).resolve().parent/'native'
def load():
    sys.path.insert(0,str(NATIVE))
    names=['pure_physics_v1','pure_runtime_guards_v1','pure_pinn_common_v1','pure_phase_acceptance_v1','pure_phase_fem_v17','pure_time_state_v1','pure_external_load_v22']
    mods={}
    for name in names:
        m=importlib.import_module(name)
        if Path(m.__file__).resolve()!=NATIVE/(name+'.py'):raise RuntimeError('NATIVE_IMPORT_DRIFT:'+name)
        mods[name]=m
    if Path(mods['pure_phase_fem_v17'].phase_fem.__file__).resolve()!=NATIVE/'phase_fem.py':raise RuntimeError('PINNED_PHASE_DRIFT')
    return mods
