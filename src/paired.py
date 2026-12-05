"""Layout-level estimands used in the archived retiming panel."""
import numpy as np
def layout_means(rows, metric="deployable_ms"):
    from collections import defaultdict
    by_seed=defaultdict(list)
    for r in rows:
        by_seed[(r["family"],r["case_id"],r["seed"])].append(r)
    layouts=defaultdict(list)
    for (family,case,_),parts in by_seed.items():
        valid=all(int(r["accepted"])==1 for r in parts)
        layouts[(family,case)].append(np.mean([float(r[metric]) for r in parts]) if valid else np.nan)
    return {key:float(np.mean(x)) for key,x in layouts.items()}
def compare(method,baseline,draws=10000,seed=614221):
    keys=[k for k in sorted(method.keys()&baseline.keys()) if np.isfinite(method[k]) and np.isfinite(baseline[k])]
    a=np.array([method[k] for k in keys]); b=np.array([baseline[k] for k in keys])
    if not len(a):raise ValueError("No accepted paired layouts")
    rng=np.random.default_rng(seed)
    lo=hi=None
    if len(a)>1:
        strata=[np.array([i for i,k in enumerate(keys) if k[0]==f]) for f in sorted({k[0] for k in keys})]
        j=np.concatenate([rng.choice(pool,(draws,len(pool)),replace=True) for pool in strata],axis=1)
        lo,hi=map(float,np.quantile(b[j].mean(1)/a[j].mean(1),[.025,.975]))
    return dict(n=len(a),method_ms=float(a.mean()),baseline_ms=float(b.mean()),ratio=float(b.mean()/a.mean()),
        lo=lo,hi=hi,faster=int((a<b).sum()),tied=int((a==b).sum()),slower=int((a>b).sum()))
