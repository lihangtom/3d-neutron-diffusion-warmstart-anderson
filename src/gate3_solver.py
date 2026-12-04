"""Validation-only source acceleration using the archived physical operator."""
from dataclasses import dataclass
import numpy as np
from subspace_iteration import (
    STOP_TOL, MAX_OUTER, TOLS, array, compact, linear_response, norm,
    rel, residual, safeguard, source, to_numpy, torch, solve as archived_solve,
)
from gate3_smallspace import Calibration, History, affine_trial, gpu_qr2, pg_trial

# Restart a pathological guided/augmented path as ordinary Anderson.
GUIDANCE_STEP_LIMIT = 80


@dataclass(frozen=True)
class Settings:
    algorithm: str = "plain"
    period: int = 4
    keep: int = 7
    rank: int = 0
    left_rank: int = 0
    gamma: float = 1.
    schedule: str = "fixed"
    form: str = "weighted"


def fast_safeguard(candidate, current, shape, ordinary_k, gpu):
    if candidate is None or not gpu:
        return safeguard(candidate,current,shape,ordinary_k)
    v,kv,flux = candidate
    p,kp,_ = current
    mass = v.sum()
    theta = kv.sum()/mass
    field = flux.reshape(shape)/mass
    peak = field.max()
    negative = norm(field.clamp_max(0))/norm(field)
    defect = norm(kv-theta*v)/mass.abs()
    old_defect = norm(kp-ordinary_k*p)
    mass_h, basis_size, theta_h, peak_h, neg_h, defect_h, old_h = to_numpy(torch.stack(
        (mass, norm(v), theta, peak, negative, defect, old_defect)))
    if abs(mass_h)<1e-10*basis_size or not np.isfinite(theta_h) or theta_h<=0:
        return None
    if abs(theta_h/ordinary_k-1)>.20 or not np.isfinite(peak_h) or peak_h<=0 or neg_h>1e-8:
        return None
    if not np.isfinite(defect_h) or defect_h>max(2*old_h,2e-11):
        return None
    return field/peak,float(theta_h)


@torch.inference_mode()
def solve(engine, initial, cfg=Settings(), right=None, left=None, diagnostic=False, truth=None):
    if cfg.algorithm in ("plain","archive_aa","archive_ls","archive_pg"):
        from subspace_iteration import Config
        methods = {"plain":"plain","archive_aa":"AA","archive_ls":"LS","archive_pg":"PG"}
        return archived_solve(engine,initial,methods[cfg.algorithm],
                              Config(cfg.rank,cfg.period,cfg.keep),right,left,diagnostic,truth)
    f = array(initial,engine.gpu)
    f = f/f.max()
    q = source(engine.x,f)
    mass = q.sum()
    k = 1.
    cal = None
    if cfg.rank:
        cal = Calibration(engine,compact(q/mass),right,left if cfg.algorithm=="fast_pg" else None,cfg.rank,cfg.keep)
    w = None
    if cfg.left_rank:
        w,_ = gpu_qr2(array(left[:,:cfg.left_rank],engine.gpu))
    setup_calls = tuple(cal.calls) if cal else (0,0)
    calls = list(setup_calls)
    tried = accepted = fallback = 0
    p0 = compact(q/mass)
    history = History(p0,p0,f.reshape(-1),cfg.keep,cfg.rank)
    trace, ladder = [], {}
    target = compact(source(engine.x,array(truth,engine.gpu))) if diagnostic and truth is not None else None
    if target is not None:
        target = target/target.sum()
    cool = False
    for i in range(1,MAX_OUTER+1):
        response,c1,c2 = linear_response(engine,q/k,f)
        calls[0] += c1
        calls[1] += c2
        peak = response.max()
        fn = response/peak
        qn = source(engine.x,fn)
        next_mass = qn.sum()
        kn = float(k*(peak*next_mass/mass))
        change = float(rel(fn,f))
        dk = abs(kn-k)/abs(kn)
        r = float(residual(engine,fn,kn)) if diagnostic or max(change,dk)<=STOP_TOL else float("inf")
        joint = max(change,dk,r)
        finished = joint<=STOP_TOL
        jump = False
        if not finished:
            if w is not None and i==GUIDANCE_STEP_LIMIT+1 and cfg.schedule=="fixed":
                history.clear()
            cur = (compact(q/mass),compact(qn*peak*(k/mass)),response.reshape(-1)*(k/mass))
            enough = cfg.algorithm=="fast_pg" or history.count>=2
            if enough and i%cfg.period==0 and not cool:
                tried += 1
                use_left = w is not None and i<=(GUIDANCE_STEP_LIMIT if cfg.schedule=="fixed" else 18)
                use_static = cfg.algorithm=="hybrid" and i<=GUIDANCE_STEP_LIMIT
                if cfg.algorithm=="fast_pg":
                    cand = pg_trial(cal,cur,history,kn)
                elif use_left or use_static:
                    gamma = cfg.gamma if use_left else 1.
                    cand = affine_trial(cur,history,kn,engine.gpu,w,gamma,cfg.form,cal if use_static else None)
                else:
                    cand = affine_trial(cur,history,kn,engine.gpu)
                update = fast_safeguard(cand,cur,f.shape,kn,engine.gpu)
                if update is None and (use_left or use_static):
                    update = fast_safeguard(affine_trial(cur,history,kn,engine.gpu),cur,f.shape,kn,engine.gpu)
                    fallback += int(update is not None)
                if update is not None:
                    fn,kn = update
                    qn = source(engine.x,fn)
                    next_mass = qn.sum()
                    accepted += 1
                    jump = True
            history.append(cur)
        if diagnostic:
            eq = cfg.rank+i
            point = dict(equiv=eq,outer=i,pcg_total=sum(calls),pure_residual=r,joint=joint,
                         projection=int(jump),output_residual=float(residual(engine,fn,kn)) if jump else r)
            if target is not None:
                point["source_error"] = float(rel(compact(qn/next_mass),target))
            trace.append(point)
            if not jump:
                for tol in TOLS:
                    if joint<=tol and tol not in ladder:
                        ladder[tol] = (eq,sum(calls))
        if finished and not jump:
            work = dict(setup_steps=cfg.rank,outer_steps=i,nstop_equiv=cfg.rank+i,
                        setup_pcg1=setup_calls[0],setup_pcg2=setup_calls[1],
                        pcg1_calls=calls[0],pcg2_calls=calls[1],pcg_total=sum(calls),
                        projection_attempts=tried,projection_accepted=accepted,aa_fallbacks=fallback)
            return fn,kn,r,work,ladder,trace
        f,q,mass,k = fn,qn,next_mass,kn
        cool = jump
    raise RuntimeError("Outer cap reached")

