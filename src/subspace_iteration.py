"""Fine-grid Petrov–Galerkin, residual least squares and trajectory Anderson."""
from dataclasses import dataclass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

from runtime import np, torch
from iteration import array, norm, rel, residual, source, STOP_TOL, MAX_OUTER
from scipy.linalg import eig

INNER = (slice(1,-1),)*3
TOLS = tuple(10.**-j for j in range(3,9))


@dataclass(frozen=True)
class Config:
    rank: int = 7
    period: int = 4
    history: int = 0


def compact(volume):
    return volume[INNER].reshape(-1)


def vector_matrix(columns,gpu):
    return torch.stack(columns,dim=1) if gpu else np.column_stack(columns)


def to_numpy(a):
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def qr_columns(value):
    return torch.linalg.qr(value,mode="reduced") if torch.is_tensor(value) else np.linalg.qr(value,mode="reduced")


def field_stack(first,second,gpu):
    return torch.stack((first,second)) if gpu else np.stack((first,second))


def linear_response(engine,rhs,guess):
    first,count1=engine.inner(0,rhs,guess[0])
    second,count2=engine.inner(1,engine.x[4]*first,guess[1])
    return field_stack(first,second,engine.gpu),count1,count2


class Calibrated:
    """The calibrated right basis and its exact numerical linear responses."""
    def __init__(self,engine,p,right,left,rank):
        self.gpu=engine.gpu
        u=array(right[:,:rank],engine.gpu)
        unit=p/norm(p)
        u=u-unit[:,None]*(unit@u)[None,:]
        self.u,r=qr_columns(u)
        d=np.abs(np.diag(to_numpy(r)))
        if np.any(d<=1e-10*np.max(d)):
            raise ArithmeticError("Rank-deficient starting right space")
        self.w=None
        if left is not None:
            self.w,rw=qr_columns(array(left[:,:rank+1],engine.gpu))
            dw=np.abs(np.diag(to_numpy(rw)))
            if np.any(dw<=1e-10*np.max(dw)):
                raise ArithmeticError("Rank-deficient starting test space")
        zero=engine.x[5]*0.
        guesses=field_stack(zero,zero,engine.gpu)
        columns=[]; images=[]
        self.calls=[0,0]
        for i in range(rank):
            rhs=zero.clone() if engine.gpu else zero.copy()
            rhs[INNER]=self.u[:,i].reshape(rhs[INNER].shape)
            flux,c1,c2=linear_response(engine,rhs,guesses)
            columns.append(flux.reshape(-1))
            images.append(compact(source(engine.x,flux)))
            self.calls[0]+=c1
            self.calls[1]+=c2
        self.flux=vector_matrix(columns,engine.gpu)
        self.ku=vector_matrix(images,engine.gpu)
        if self.w is not None:
            self.gram=self.w.T@self.u
            self.projected=self.w.T@self.ku
        self.rank=rank

    def trial(self,current,history):
        """Thin QR by two-pass orthogonalization, with image alignment."""
        p,kp,flux=current
        u,ku,fields=self.u,self.ku,self.flux
        pnorm=norm(p)
        v=p/pnorm
        for _ in range(2):
            v=v-u@(u.T@v)
        if float(norm(v))<1e-5:
            return None
        transform=[None]+list(history)
        for item in transform:
            vec,img,flx=(p,kp,flux) if item is None else item
            s=norm(vec)
            vec,img,flx=vec/s,img/s,flx/s
            # Every QR operation is applied to all three columns.
            for _ in range(2):
                a=u.T@vec
                vec=vec-u@a
                img=img-ku@a
                flx=flx-fields@a
            d=norm(vec)
            if float(d)<1e-5:
                continue
            u=self.append(u,vec/d)
            ku=self.append(ku,img/d)
            fields=self.append(fields,flx/d)
        return u,ku,fields

    def append(self,u,v):
        return torch.cat((u,v[:,None]),dim=1) if self.gpu else np.column_stack((u,v))


def petrov(cal,current,history,k):
    if not history:
        p,kp,flux=current
        scale=norm(p)
        v=p/scale
        a=cal.u.T@v
        v=v-cal.u@a
        b=cal.u.T@v
        v=v-cal.u@b
        a=a+b
        size=norm(v)
        if float(size)<1e-5:
            return None
        v=v/size
        y=(kp/scale-cal.ku@a)/size
        proj=to_numpy(cal.append(cal.gram,cal.w.T@v))
        image=to_numpy(cal.append(cal.projected,cal.w.T@y))
        selected=ritz_vector(proj,image,k)
        if selected is None:
            return None
        z=array(selected,cal.gpu)
        coefficient=z[-1]/size
        weights=z[:-1]-a*coefficient
        coefficient=coefficient/scale
        return (cal.u@weights+p*coefficient,cal.ku@weights+kp*coefficient,cal.flux@weights+flux*coefficient)
    trial=cal.trial(current,history)
    if trial is None:
        return None
    q,kq,fields=trial
    w=cal.w
    # Give each surviving history direction a Galerkin test in addition
    # to the physically predicted test space.
    for i in range(cal.rank+1,q.shape[1]):
        t=q[:,i]
        for _ in range(2):
            t=t-w@(w.T@t)
        if float(norm(t))>=1e-5:
            w=cal.append(w,t/norm(t))
    proj=to_numpy((w.T@q))
    image=to_numpy(w.T@kq)
    selected=ritz_vector(proj,image,k)
    if selected is None:
        return None
    z=array(selected,cal.gpu)
    return q@z,kq@z,fields@z


def ritz_vector(proj,image,k):
    singular=np.linalg.svd(proj,compute_uv=False)
    if proj.shape[0]<proj.shape[1] or singular[-1]<.04 or singular[-1]/singular[0]<.04:
        return None
    if proj.shape[0]==proj.shape[1]:
        vals,vecs=eig(image,proj)
    else:
        vals,vecs=eig(np.linalg.lstsq(proj,image,rcond=1e-7)[0])
    ok=np.flatnonzero((np.abs(vals.imag)<1e-6)&(vals.real>0)&np.isfinite(vals))
    if not len(ok):
        return None
    # Of the admissible positive real values, the Perron candidate has largest value.
    j=ok[np.argmax(vals[ok].real)]
    if abs(vals[j].real/k-1)>.20:
        return None
    return vecs[:,j].real


def regression_coefficients(gram,target,gpu):
    # Solve the tall least-squares problem through its small Gram spectrum.
    # The squared cutoff corresponds to a relative singular-value floor of 1e-5.
    s,v=np.linalg.eigh(to_numpy(gram))
    good=s>max(float(s[-1])*1e-10,1e-26)
    if not good.any():
        return None
    c=v[:,good]@((v[:,good].T@to_numpy(target))/s[good])
    return array(c,gpu)


def least_squares(cal,current,history,k):
    p,kp,f=current
    u,ku,fields=cal.u,cal.ku,cal.flux
    for ph,kh,fh in history:
        z,im,v=ph-p,kh-kp,fh-f
        a=u.T@z
        z,im,v=z-u@a,im-ku@a,v-fields@a
        length=norm(z)
        if float(length)>=1e-5*float(norm(p)):
            u,ku,fields=cal.append(u,z/length),cal.append(ku,im/length),cal.append(fields,v/length)
    d=ku-k*u
    b=regression_coefficients(d.T@d,-d.T@(kp-k*p),cal.gpu)
    if b is None:
        return None
    return p+u@b,kp+ku@b,f+fields@b


def anderson(current,history,k,gpu):
    p,kp,f=current
    pmat=vector_matrix([g[0]-p for g in history],gpu)
    kmat=vector_matrix([g[1]-kp for g in history],gpu)
    d=kmat-k*pmat
    weights=regression_coefficients(d.T@d,-d.T@(kp-k*p),gpu)
    if weights is None or float(norm(weights))>2000.:
        return None
    fields=vector_matrix([g[2]-f for g in history],gpu)
    return p+pmat@weights,kp+kmat@weights,f+fields@weights


def safeguard(candidate,current,shape,ordinary_k):
    if candidate is None:
        return None
    v,kv,flux=candidate
    mass=float(v.sum())
    if abs(mass)<1e-10*float(norm(v)):
        return None
    theta=float(kv.sum())/mass
    if not np.isfinite(theta) or theta<=0 or abs(theta/ordinary_k-1)>.20:
        return None
    j=flux.reshape(shape)/mass
    peak=float(j.max())
    if not np.isfinite(peak) or peak<=0:
        return None
    negative=j.clamp_max(0) if torch.is_tensor(j) else np.minimum(j,0)
    if float(norm(negative)/norm(j))>1e-8:
        return None
    p,kp,_=current
    new_def=float(norm(kv-theta*v)/abs(mass))
    old_def=float(norm(kp-ordinary_k*p))
    if not np.isfinite(new_def) or new_def>max(2*old_def,2e-11):
        return None
    return j/peak,theta


def solve(engine,initial,method="plain",config=Config(),right=None,left=None,diagnostic=False,truth=None):
    f=array(initial,engine.gpu)
    f=f/f.max()
    initial_shape=f.shape
    q=source(engine.x,f)
    mass=q.sum()
    k=1.
    cal=Calibrated(engine,compact(q/mass),right,left if method=="PG" else None,config.rank) if method in ("PG","LS") else None
    setup=config.rank if cal is not None else 0
    calls=list(cal.calls) if cal is not None else [0,0]
    setup_calls=tuple(calls)
    tried=accepted=0
    hist=[]
    trace=[]; ladder={}
    target=compact(source(engine.x,array(truth,engine.gpu))) if diagnostic and truth is not None else None
    if target is not None:
        target=target/target.sum()
    cool=False
    for i in range(1,MAX_OUTER+1):
        response,c1,c2=linear_response(engine,q/k,f)
        calls[0]+=c1; calls[1]+=c2
        peak=response.max()
        fn=response/peak
        qn=source(engine.x,fn)
        next_mass=qn.sum()
        kn_value=k*(peak*next_mass/mass)
        kn=float(kn_value)
        change=float(rel(fn,f))
        dk=abs(kn-k)/abs(kn)
        r=float(residual(engine,fn,kn)) if diagnostic or max(change,dk)<=STOP_TOL else float("inf")
        joint=max(change,dk,r)
        # This is a pure physical step and has not been projected.
        finished=joint<=STOP_TOL
        jump=False
        if not finished and method!="plain":
            p=compact(q/mass)
            cur=(p,compact(qn*peak*(k/mass)),response.reshape(-1)*(k/mass))
            periodic=(i%config.period==0 and not cool)
            if periodic and (method!="AA" or len(hist)>=2):
                tried+=1
                if method=="PG":
                    candidate=petrov(cal,cur,hist,kn)
                elif method=="LS":
                    candidate=least_squares(cal,cur,hist,kn)
                else:
                    candidate=anderson(cur,hist,kn,engine.gpu)
                update=safeguard(candidate,cur,initial_shape,kn)
                if update is not None:
                    fn,kn=update
                    qn=source(engine.x,fn)
                    next_mass=qn.sum()
                    accepted+=1
                    jump=True
            keep=7 if method=="AA" else config.history
            if keep:
                hist=(hist+[cur])[-keep:]
        if diagnostic:
            eq=setup+i
            row=dict(equiv=eq,outer=i,pcg_total=sum(calls),pure_residual=r,joint=joint,projection=int(jump),
                     output_residual=float(residual(engine,fn,kn)) if jump else r)
            if target is not None:
                row["source_error"]=float(rel(compact(qn/next_mass),target))
            trace.append(row)
            if not jump:
                for tol in TOLS:
                    if joint<=tol and tol not in ladder:
                        ladder[tol]=(eq,sum(calls))
        if finished:
            return fn,kn,r,dict(setup_steps=setup,outer_steps=i,nstop_equiv=setup+i,
                setup_pcg1=setup_calls[0],setup_pcg2=setup_calls[1],pcg1_calls=calls[0],pcg2_calls=calls[1],
                pcg_total=sum(calls),projection_attempts=tried,projection_accepted=accepted),ladder,trace
        f,q,mass,k=fn,qn,next_mass,kn
        cool=jump
    raise RuntimeError("Outer cap reached")
