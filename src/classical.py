"""Online Chebyshev and safeguarded Wielandt on the inherited two-group interface."""
from dataclasses import dataclass
import math

from environment import np,torch
from iteration import array,rel,source,norm,residual,STOP_TOL,MAX_OUTER
from subspace_iteration import linear_response,to_numpy

@dataclass(frozen=True)
class Cheb:
    start:int=8
    cycle:int=8
    cap:float=.985
    guard:float=1.5
    pure:int=4
    damping:float=1.015

@dataclass(frozen=True)
class Wielandt:
    start:int=8
    period:int=3
    margin:float=.13
    restart:int=14
    sweeps:int=3
    inner_tol:float=1e-10
    guard:float=1.5

class Counted:
    """Count every group stencil, including residual safeguards and certification."""
    def __init__(self,engine):
        self.engine=engine
        self.inner_counts=[0,0]
        self.explicit=0
        self.gpu=engine.gpu
        self.x=engine.x

    def inner(self,g,rhs,guess):
        f,n=self.engine.inner(g,rhs,guess)
        self.inner_counts[g]+=int(n)
        return f,n

    def apply(self,g,field):
        self.explicit+=1
        return self.engine.apply(g,field)

    def work(self):
        q=sum(self.inner_counts)
        return dict(pcg1_calls=self.inner_counts[0],pcg2_calls=self.inner_counts[1],pcg_total=q,
                    explicit_group_matvecs=self.explicit,total_group_matvecs=q+self.explicit)

def physical(engine,f,k,q):
    mass=q.sum()
    fields,_,_=linear_response(engine,q/k,f)
    peak=fields.max()
    phi=fields/peak
    q1=source(engine.x,phi)
    k1=float(k*peak*q1.sum()/mass)
    return phi,q1,k1

def done(engine,fn,kn,f,k):
    if float(rel(fn,f))>STOP_TOL or abs(kn-k)>STOP_TOL*abs(kn):
        return None
    r=float(residual(engine,fn,kn))
    return r if r<=STOP_TOL else None

def candidate(engine,trial,ordinary,k,guard,reference_k=None):
    if not math.isfinite(k) or k<=0.:
        return None
    peak=float(trial.max())
    if not math.isfinite(peak) or peak<=0.:
        return None
    neg=trial.clamp_max(0) if engine.gpu else np.minimum(trial,0)
    if float(norm(neg)/norm(trial))>1e-10:
        return None
    f=trial/peak
    r=float(residual(engine,f,k))
    ref=float(residual(engine,ordinary,k if reference_k is None else reference_k))
    return f if math.isfinite(r) and r<=max(guard*ref,2e-10) else None

def logged_result(engine,i,fn,kn,r,attempted,passed,estimate,shifted_evals=0,
                  inner_failures=0,estimate_count=0):
    extra=engine.work()
    extra.update(outer_steps=i,projection_attempts=attempted,projection_accepted=passed,
                 projection_rejected=attempted-passed,aa_fallbacks=attempted-passed,
                 last_online_estimate=estimate,shift_source_applications=shifted_evals,
                 shifted_inner_failures=inner_failures,online_estimates=estimate_count)
    return fn,kn,r,extra

@torch.inference_mode()
def chebyshev(engine,initial,cfg):
    f=array(initial,engine.gpu)
    f=f/f.max()
    q=source(engine.x,f)
    k=1.
    residuals=[]
    active=0
    prev_field=None
    ratio=None
    sigma=None
    tried=accepted=estimated=0
    for i in range(1,MAX_OUTER+1):
        old_mass=q.sum()
        fn,qn,kn=physical(engine,f,k,q)
        r=done(engine,fn,kn,f,k)
        if r is not None:
            return logged_result(engine,i,fn,kn,r,tried,accepted,sigma,estimate_count=estimated)
        pure_src=float(norm(qn/qn.sum()-q/old_mass))
        if i>=cfg.start and active==0 and len(residuals)>=cfg.pure:
            ratios=[v/max(u,1e-32) for u,v in zip(residuals,residuals[1:])]
            est=float(np.median(ratios))
            if math.isfinite(est) and .15<est<1.045:
                sigma=float(np.clip(cfg.damping*est,.2,cfg.cap))
                active=1
                estimated+=1
        if active:
            tried+=1
            old=f/old_mass
            mapped=fn/qn.sum()
            radius=.5*sigma
            center=radius
            t=(1.-center)/radius
            if active==1:
                newratio=1./t
                trial=(mapped-center*old)/(1.-center)
            else:
                newratio=1./(2.*t-ratio)
                trial=(2.*newratio/radius)*(mapped-center*old)-(ratio*newratio)*prev_field
            update=candidate(engine,trial,fn,kn,cfg.guard)
            if update is not None:
                accepted+=1
                active=active+1 if active<cfg.cycle else 0
                prev_field,ratio=old,newratio
                f,q,k=update,source(engine.x,update),kn
            else:
                active=0
                f,q,k=fn,qn,kn
            residuals.clear()
        else:
            residuals.append(pure_src)
            residuals=residuals[-cfg.pure:]
            f,q,k=fn,qn,kn
    raise RuntimeError("Chebyshev outer cap reached")

def gmres(apply,b,settings):
    """Restarted GMRES with two orthogonalization passes and small host least squares."""
    matrix=torch.empty if torch.is_tensor(b) else np.empty
    v=matrix((b.shape[0],settings.restart+1),dtype=b.dtype,**({"device":b.device} if torch.is_tensor(b) else {}))
    h=np.zeros((settings.restart+1,settings.restart))
    x=b*0.
    resid=b
    bnorm=float(norm(b))
    iterations=0
    for repeat in range(settings.sweeps):
        beta=float(norm(resid))
        if beta<=settings.inner_tol*bnorm:
            return x,iterations,True
        v[:,0]=resid/beta
        h.fill(0)
        target=np.zeros(settings.restart+1)
        target[0]=beta
        for j in range(settings.restart):
            t=apply(v[:,j])
            iterations+=1
            leading=v[:,:j+1]
            a=leading.T@t
            t=t-leading@a
            s=leading.T@t
            t=t-leading@s
            h[:j+1,j]=to_numpy(a+s)
            h[j+1,j]=float(norm(t))
            h_j=h[:j+2,:j+1]
            coeff=np.linalg.lstsq(h_j,target[:j+2],rcond=1e-14)[0]
            if np.linalg.norm(target[:j+2]-h_j@coeff)<=settings.inner_tol*bnorm or h[j+1,j]<=1e-14:
                break
            if j<settings.restart-1:
                v[:,j+1]=t/h[j+1,j]
        coeff=torch.as_tensor(coeff,dtype=b.dtype,device=b.device) if torch.is_tensor(b) else coeff
        x=x+v[:,:j+1]@coeff
        resid=b-apply(x)
    return x,iterations,float(norm(resid))<=settings.inner_tol*bnorm

@torch.inference_mode()
def wielandt(engine,initial,cfg):
    f=array(initial,engine.gpu)
    f=f/f.max()
    q=source(engine.x,f)
    support=(engine.x[5]+engine.x[6])>0
    zero=f*0.
    k=1.
    tried=accepted=failures=evals=0
    last_shift=None
    next_shift=cfg.start
    for i in range(1,MAX_OUTER+1):
        fn,qn,kn=physical(engine,f,k,q)
        r=done(engine,fn,kn,f,k)
        if r is not None:
            return logged_result(engine,i,fn,kn,r,tried,accepted,last_shift,evals,failures,tried)
        update=False
        if i>=next_shift:
            next_shift=i+cfg.period
            # Kp/p upper bounds Perron k on the active production support.
            p=(q/q.sum())[support]
            g=(qn/qn.sum())[support]
            if float(p.min())>0.:
                upper=float((kn*g/p).max())
                if math.isfinite(upper) and upper<1.7*kn:
                    tried+=1
                    shift=max(upper*(1.+1e-6),kn*(1.+cfg.margin))
                    last_shift=shift
                    def response(u):
                        nonlocal evals
                        b=q*0.
                        b[support]=u
                        y,_,_=linear_response(engine,b,zero)
                        evals+=1
                        return y,source(engine.x,y)[support]
                    def apply(u):
                        return u-response(u)[1]/shift
                    u,_,ok=gmres(apply,p,cfg)
                    if ok:
                        trial,src=response(u)
                        mu=float(src.sum())
                        newk=mu/(1.+mu/shift)
                        updatef=candidate(engine,trial,fn,newk,cfg.guard,kn)
                        if updatef is not None:
                            f,q,k=updatef,source(engine.x,updatef),newk
                            accepted+=1
                            update=True
                    else:
                        failures+=1
        if not update:
            f,q,k=fn,qn,kn
    raise RuntimeError("Wielandt outer cap reached")

