"""Strong half-resolution baseline and cold sparse-LU fine-grid comparators."""
import time
import sys
from runtime import ROOT,np,torch
sys.path.insert(0,str(ROOT))
from physics.core import group_matrices
from scipy.sparse import linalg as sla
from torch.nn.functional import interpolate
from iteration import iterate,uniform,acceptance

MID=(slice(1,-1),)*3

class Direct:
    gpu=False
    def __init__(self,x):
        self.x=np.asarray(x,dtype=np.float64)
        self.matrices=group_matrices(self.x)
        tf=time.perf_counter()
        self.solve=[sla.factorized(a.tocsc()) for a in self.matrices]
        self.factor_ms=1000*(time.perf_counter()-tf)
        self.solve_ms=0.
        self.calls=[0,0]

    def compact(self,g,b):
        t=time.perf_counter()
        v=self.solve[g](b)
        self.solve_ms+=1000*(time.perf_counter()-t)
        self.calls[g]+=1
        return v

    def interior(self,g,b,solve):
        values=np.ascontiguousarray(b[MID]).ravel()
        block=self.compact(g,values) if solve else self.matrices[g]@values
        out=np.zeros_like(b)
        out[MID]=block.reshape(out[MID].shape)
        return out

    def inner(self,g,b,x):
        return self.interior(g,b,True),1

    def apply(self,g,x):
        return self.interior(g,x,False)

    def arnoldi(self,tol=1e-9):
        s12,f1,f2=(np.ascontiguousarray(self.x[i][MID]).ravel() for i in (4,5,6))
        def response(src):
            a=self.compact(0,src)
            return a,self.compact(1,s12*a)
        def action(src):
            a,b=response(src)
            return f1*a+f2*b
        n=len(s12)
        # A generic fixed initial vector avoids projecting odd/asymmetric modes out.
        v0=np.random.default_rng(781603).uniform(.1,1.,n)
        vals,vects=sla.eigs(sla.LinearOperator((n,n),matvec=action,dtype=np.float64),
                             k=1,which="LM",ncv=24,tol=tol,v0=v0,maxiter=1500)
        if abs(vals[0].imag)>1e-9:
            raise ArithmeticError("complex fundamental mode")
        q=vects[:,0].real
        a,b=response(q if q.sum()>0 else -q)
        flux=np.zeros((2,*self.x.shape[1:]))
        interior_shape=tuple(n-2 for n in self.x.shape[1:])
        flux[(slice(None),*MID)]=np.stack([a,b]).reshape(2,*interior_shape)
        return flux/flux.max(),float(vals[0].real)

def half_initial(x):
    coeff=interpolate(torch.from_numpy(x).double()[None],size=(12,24,24),
                      mode="trilinear",align_corners=True)[0].numpy()
    coarse,k=Direct(coeff).arnoldi(1e-9)
    fine=interpolate(torch.from_numpy(coarse)[None],size=x.shape[1:],mode="trilinear",align_corners=True)[0].numpy()
    return fine/fine.max()

def lu_request(x,method):
    from iteration import residual
    import psutil
    proc=psutil.Process()
    # Fresh process for each timed factorization; Windows high-water includes
    # SuperLU temporary workspaces which a final resident-memory snapshot misses.
    start_rss=proc.memory_info().rss
    start_peak=getattr(proc.memory_info(),"peak_wset",start_rss)
    t=time.perf_counter()
    engine=Direct(x)
    setup=time.perf_counter()-t
    if method=="PI/LU":
        field,k,r,stats=iterate(engine,uniform(x))
        nstop=stats["nstop"]
    else:
        field,k=engine.arnoldi()
        r=float(residual(engine,field,k))
        nstop=""
    elapsed=time.perf_counter()-t
    mem=proc.memory_info()
    peak=getattr(mem,"peak_wset",mem.rss)
    metrics=dict(total_ms=1000*elapsed,prepare_ms=1000*setup,factor_ms=engine.factor_ms,
                 refine_ms=1000*(elapsed-setup),backsolve_ms=engine.solve_ms,
                 calls1=engine.calls[0],calls2=engine.calls[1],nstop=nstop,
                 baseline_rss_mib=start_rss/2**20,baseline_peak_mib=start_peak/2**20,
                 process_peak_mib=peak/2**20,increment_peak_mib=max(0,peak-start_peak)/2**20,
                 final_rss_mib=mem.rss/2**20)
    return field,k,r,metrics
