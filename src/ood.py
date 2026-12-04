import numpy as np
from physics import materials, core

GROUPS=("unseen_5x5_layout","deep_rod_asymmetry","xs_shift_5pct","xs_shift_10pct")
MASTER=2026120601
SHAPE=materials.SHAPE
LIMITS=(0.72,1.42)
COUNT=16

def plan(candidate,kind):
    rng=np.random.default_rng(np.random.SeedSequence([MASTER,kind,candidate]))
    macro=rng.integers(1,4,(5,5),dtype=np.uint8)
    bands=np.minimum(4,(np.arange(36)*5)//36)
    arr=np.zeros(SHAPE,dtype=np.uint8)
    arr[2:22,6:42,6:42]=macro[bands[:,None],bands[None,:]]
    n=int(rng.integers(2,6))
    sites=rng.choice(25,n,replace=False)
    rods=[]
    for site in sites:
        iy,ix=divmod(int(site),5)
        y=np.where(bands==iy)[0]
        x=np.where(bands==ix)[0]
        depth=int(rng.integers(18,21) if kind==1 else rng.integers(4,17))
        bottom=22-depth
        if kind==1 and iy<2:
            bottom=2
        sl=(int(y[len(y)//2])+5,int(x[len(x)//2])+5)
        arr[bottom:bottom+depth,sl[0]:sl[0]+2,sl[1]:sl[1]+2]=4
        rods.append(dict(site=int(site),bottom=bottom,depth=depth))
    x=np.empty((9,*SHAPE),np.float32)
    x[:7]=materials.MATERIALS[arr].transpose(3,0,1,2)
    x[7]=1
    x[8]=0
    # Pre-declared signed systematic coefficients across all materials.
    cases=([0,1,3,4,6], .05 if kind==2 else .10)
    multipliers={}
    if kind>=2:
        for channel in cases[0]:
            rate=float(rng.uniform(.65,1)*rng.choice((-1.,1.))*cases[1])
            x[channel]*=1+rate
            multipliers[materials.CHANNELS[channel]]=1+rate
    assert np.min(x[:5])>0
    return x,dict(candidate=candidate,family=GROUPS[kind],macro=macro.tolist(),rods=rods,
                  channel_multipliers=multipliers,parent_id=materials.canonical_hash(arr),
                  macro_id=materials.canonical_hash(macro[None]))


def from_registered_case(case):
    """Recreate materials for a row in data/ood_design.json."""
    return plan(case["candidate"],GROUPS.index(case["family"]))[0]
