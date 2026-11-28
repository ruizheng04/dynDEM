import sys,os,hashlib,inspect,contextlib
import importlib.machinery,importlib.util
from pathlib import Path
import numpy as np
from scipy import linalg
from scipy.sparse import linalg as sparse_linalg


class GuardViolation(RuntimeError): pass


class PinnedSourceLoader(importlib.machinery.SourceFileLoader):
    def __init__(self,name,path,digest):
        super().__init__(name,path); self.digest=digest
    def get_code(self,fullname):
        path=self.get_filename(fullname); source=self.get_data(path)
        if hashlib.sha256(source).hexdigest()!=self.digest:
            if ACTIVE_GUARD is not None: ACTIVE_GUARD._deny('SOURCE_HASH_DRIFT:'+path)
            raise GuardViolation('SOURCE_HASH_DRIFT:'+path)
        return self.source_to_code(source,path)

ACTIVE_GUARD=None


def registered_solve(matrix,rhs):
    if ACTIVE_GUARD is None: return np.linalg.solve(matrix,rhs)
    with ACTIVE_GUARD.reduced(matrix): return np.linalg.solve(matrix,rhs)


def registered_lstsq(matrix,rhs,**kwargs):


    if ACTIVE_GUARD is None: return linalg.lstsq(matrix,rhs,**kwargs)
    with ACTIVE_GUARD.reduced(matrix,rectangular=True): return linalg.lstsq(matrix,rhs,**kwargs)


def registered_numpy_lstsq(matrix,rhs,**kwargs):
    if ACTIVE_GUARD is None: return np.linalg.lstsq(matrix,rhs,**kwargs)
    with ACTIVE_GUARD.reduced(matrix,rectangular=True): return np.linalg.lstsq(matrix,rhs,**kwargs)


class PureRuntimeGuard:
    def __init__(self,*,physical_size,project_root,allowed_inputs=(),allowed_outputs=(),fatal=False,source_hashes=None):
        self.physical_size=int(physical_size); self.root=Path(project_root).resolve()
        if self.physical_size<2: raise ValueError('invalid physical size')
        self.inputs={str(Path(p).resolve()).lower() for p in allowed_inputs}
        self.source_hashes={str(Path(p).resolve()).lower():digest for p,digest in (source_hashes or {}).items()}
        for p in allowed_inputs:
            path=Path(p).resolve()
            if path.suffix=='.py' and str(path).lower() not in self.source_hashes:
                self.source_hashes[str(path).lower()]=hashlib.sha256(path.read_bytes()).hexdigest()
        self.outputs=tuple(Path(p).resolve() for p in allowed_outputs)
        self.fatal=fatal; self.active=False; self.registered={}; self.events=set()
        self.forbidden_codes={}; self.dense_codes={}; self.spectral_codes=set(); self.internal_change=False
        for name in ('eigh','eig','eigvalsh','eigvals','svd','cholesky'):
            self.spectral_codes.add(inspect.unwrap(getattr(np.linalg,name)).__code__)
        for owner,names,kind in (
            (np.linalg,('solve','inv','pinv','lstsq','tensorsolve','tensorinv'),'dense'),
            (linalg,('solve','inv','pinv','lstsq','lu_factor','lu_solve','cho_solve','solve_triangular'),'dense'),
            (sparse_linalg,('spsolve','splu','spilu','factorized','spsolve_triangular'),'sparse')):
            for name in names:
                fn=inspect.unwrap(getattr(owner,name))
                code=getattr(fn,'__code__',None)
                if code is not None:
                    target=self.dense_codes if kind=='dense' else self.forbidden_codes
                    target[code]=name
        self.old_profile=None
    def _deny(self,reason):
        self.events.add('BLOCK:'+reason)
        if self.fatal:
            os.write(2,('PURE_RUNTIME_GUARD_BLOCK:'+reason+'\n').encode())
            os._exit(86)
        raise GuardViolation(reason)
    def find_spec(self,fullname,path=None,target=None):
        if self.active and any(x in fullname.lower() for x in ('direct_phase_reference','local_goal_otpg','mainline_h_judge','rrq033_common_p1_shadow')):
            self._deny('REFERENCE_MODULE:'+fullname)
        if self.active and fullname.startswith(('pure_','mainline_h_pure_')):
            candidates=[p for p in self.source_hashes if Path(p).stem==fullname]
            if len(candidates)!=1: self._deny('UNREGISTERED_SOURCE_MODULE:'+fullname)
            source=candidates[0]
            return importlib.util.spec_from_file_location(fullname,source,loader=PinnedSourceLoader(fullname,source,self.source_hashes[source]))
        return None
    def _audit(self,event,args):
        if not self.active: return
        if event=='sys.setprofile' and not self.internal_change:
            self._deny('PROFILE_DISABLE')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if self.root==path or self.root in path.parents:
                flags=args[2] if len(args)>2 else 0
                writing=bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
                output=any(p==path or p in path.parents for p in self.outputs)
                if not (output or (not writing and str(path).lower() in self.inputs)):
                    self._deny('UNREGISTERED_PROJECT_FILE:'+str(path))
        if event in ('subprocess.Popen','os.system','ctypes.dlopen'):
            self._deny('UNREGISTERED_ESCAPE:'+event)
    @staticmethod
    def _digest(A):
        return hashlib.sha256(np.ascontiguousarray(A).tobytes()).hexdigest()
    def _profile(self,frame,event,arg):
        if not self.active: return
        if event=='call':
            code=frame.f_code
            if code in self.forbidden_codes: self._deny('FULL_DOF_SPARSE_SOLVE:'+self.forbidden_codes[code])
            if code in self.dense_codes:
                name=self.dense_codes[code]
                A=frame.f_locals.get('a',frame.f_locals.get('A'))
                if name not in ('solve','lstsq') or A is None: self._deny('UNREGISTERED_DENSE_SOLVE:'+name)
                signature=self.registered.get(id(A))
                if signature is None or signature!=self._digest(A): self._deny('UNREGISTERED_OR_CHANGED_REDUCED_MATRIX')
                self.events.add('ALLOW:REGISTERED_REDUCED_SOLVE')
            if code in self.spectral_codes:
                A=frame.f_locals.get('a')
                if A is not None and np.ndim(A)==2 and min(A.shape)>=self.physical_size:
                    self._deny('FULL_DOF_SPECTRAL_FACTORIZATION')
        if event=='c_call':
            name=getattr(arg,'__name__','')
            owner=type(getattr(arg,'__self__',None)).__name__
            if owner=='SuperLU' and name=='solve': self._deny('PREFACTORED_FULL_SOLVE')
            if name.startswith('linalg_') and any(x in name for x in ('solve','inv','lstsq','pinv')):
                self._deny('UNREGISTERED_TORCH_SOLVE')
    @contextlib.contextmanager
    def reduced(self,matrix,rectangular=False):
        A=np.asarray(matrix)
        if A is not matrix or A.ndim!=2 or (not rectangular and A.shape[0]!=A.shape[1]) or not 0<A.shape[1]<self.physical_size or not np.isfinite(A).all():
            self._deny('INVALID_REDUCED_REGISTRATION')
        key=id(A)
        if key in self.registered: raise ValueError('nested duplicate registration')
        self.registered[key]=self._digest(A)
        try: yield
        finally: self.registered.pop(key,None)
    def install(self):
        global ACTIVE_GUARD
        if ACTIVE_GUARD is not None: raise RuntimeError('another pure guard active')
        if self.active: raise RuntimeError('guard already active')
        self.old_profile=sys.getprofile()
        if self.old_profile is not None: raise RuntimeError('existing profiler conflicts with guard')
        sys.addaudithook(self._audit); sys.meta_path.insert(0,self)
        self.internal_change=True; self.active=True
        try: sys.setprofile(self._profile)
        finally: self.internal_change=False
        ACTIVE_GUARD=self
        return self
    def close(self):
        global ACTIVE_GUARD
        self.active=False
        if self in sys.meta_path: sys.meta_path.remove(self)
        sys.setprofile(self.old_profile)
        if ACTIVE_GUARD is self: ACTIVE_GUARD=None
