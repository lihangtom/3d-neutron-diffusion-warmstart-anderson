"""Strict normalized fission-source power iteration. No truth-dependent decisions in deployment."""
from runtime import np, torch

SOURCE_TOL=1e-6
STOP_TOL=1e-8
MAX_OUTER=12000


def array(a,gpu):
    if gpu:
        return torch.as_tensor(a,device="cuda",dtype=torch.float64).contiguous()
    if torch.is_tensor(a):
        a=a.detach().cpu().numpy()
    return np.ascontiguousarray(a,dtype=np.float64)

def host(a):
    return a.cpu().numpy() if torch.is_tensor(a) else np.asarray(a)

def norm(a):
    return torch.linalg.vector_norm(a) if torch.is_tensor(a) else np.linalg.norm(a)

def pairnorm(a,b):
    if torch.is_tensor(a):
        return (torch.sum(a*a)+torch.sum(b*b)).sqrt()
    return np.sqrt(np.vdot(a,a)+np.vdot(b,b))

def source(fields,f):
    return fields[5]*f[0]+fields[6]*f[1]

def rel(a,b):
    return norm(a-b)/norm(b)

def normalized(q):
    return q/q.sum()

def residual(engine,f,k):
    b1=source(engine.x,f)/k
    b2=engine.x[4]*f[0]
    r1=engine.apply(0,f[0])-b1
    r2=engine.apply(1,f[1])-b2
    return pairnorm(r1,r2)/pairnorm(b1,b2)

def acceptance(f,k,x,ref,kref,r):
    ferr=float(rel(f,ref))
    kerr=abs(float(k)/float(kref)-1.)
    return dict(final_flux_l2=ferr,final_k_rel=kerr,final_residual=float(r),
                accepted=int(np.isfinite([ferr,kerr,r]).all() and ferr<=1e-5 and kerr<=1e-6 and r<=STOP_TOL))

def iterate(engine,initial,ref=None, *, track=False):
    gpu=engine.gpu
    f=array(initial,gpu)
    f=f/f.max()
    q=source(engine.x,f)
    mass=q.sum()
    k=1.
    nstar=None
    if track:
        truth=array(ref,gpu)
        qref=normalized(source(engine.x,truth))
        stats=dict(flux_l2=float(rel(f,truth)),source_l2=float(rel(q/mass,qref)))
        if stats["source_l2"]<=SOURCE_TOL:
            nstar=0
    else:
        stats={}
    calls=[0,0]
    stop=None
    p2=None
    for i in range(1,MAX_OUTER+1):
        f1,c1=engine.inner(0,q/k,f[0])
        f2,c2=engine.inner(1,engine.x[4]*f1,f[1])
        calls[0]+=c1
        calls[1]+=c2
        if gpu:
            peak=torch.maximum(f1.max(),f2.max())
            fn=torch.stack((f1,f2))
        else:
            peak=max(f1.max(),f2.max())
            fn=np.stack((f1,f2))
        fn/=peak
        qn=source(engine.x,fn)
        next_mass=qn.sum()
        kn=k*(peak*next_mass/mass)
        if track and i<=3:
            pn=qn/next_mass
            if i==2:
                p2=pn
            if i==3:
                stats.update(d3=float(norm(pn-p2)/norm(pn)),source_e3=float(rel(pn,qref)))
        if track and nstar is None and float(rel(qn/next_mass,qref))<=SOURCE_TOL:
            nstar=i
        # The residual can only make an already qualifying state fail. Evaluating
        # it lazily preserves the joint stopping rule and its exact stopping step.
        if stop is None and float(rel(fn,f))<=STOP_TOL and float(abs(kn-k)/abs(kn))<=STOP_TOL:
            r=float(residual(engine,fn,kn))
            if r<=STOP_TOL:
                stop=(fn,float(kn),r)
                stats.update(nstop=i,pcg1_calls=calls[0],pcg2_calls=calls[1])
        if stop is not None and (not track or (nstar is not None and i>=3)):
            if track:
                stats["nstar"]=nstar
            return (*stop,stats)
        f,q,mass,k=fn,qn,next_mass,kn
    raise RuntimeError(f"outer iteration cap {MAX_OUTER}, nstar={nstar}, nstop={stats.get('nstop')}")

def uniform(x):
    f=np.zeros((2,*x.shape[1:]),np.float64)
    f[:,1:-1,1:-1,1:-1]=1.
    return f
