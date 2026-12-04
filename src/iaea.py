"""Cell-centered 3D IAEA ID.11-A1 quarter core with non-return boundaries."""
import csv
from concurrent.futures import ProcessPoolExecutor
import itertools
import sys
import time
import warnings

from runtime import np,torch

from operators import Solver, apply_cpu
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg, eigs


MID=(slice(1,-1),)*3
ROBIN=.4692
PUBLISHED=1.02903
ROD_SITES=((0,0),(0,4),(4,0),(4,4),(2,2))
STANDARD=(360,360,360,360,100)  # penetration below top 380 cm, bottom active at z=20
XS=np.array([[1.5,.4,.01,.08,.02,0.,.135,1.,0.],
             [1.5,.4,.01,.085,.02,0.,.135,1.,0.],
             [1.5,.4,.01,.13,.02,0.,.135,1.,0.],
             [2.,.3,0.,.01,.04,0.,0.,1.,0.],
             [2.,.3,0.,.055,.04,0.,0.,1.,0.]],dtype=np.float64)
def assembly(x):
    return np.floor((x+10)/20).astype(int)

def geometry(depths,h):
    if 170%h or 380%h or any(d%h for d in depths):
        raise ValueError("IAEA material boundaries must lie on cell faces")
    z,y,x=np.meshgrid(np.arange(h/2,380,h),np.arange(h/2,170,h),np.arange(h/2,170,h),indexing="ij")
    lo,hi=np.minimum(x,y),np.maximum(x,y)
    active=((lo<70)&(hi<170))|((lo<110)&(hi<150))|((lo<130)&(hi<130))
    fuel=((lo<50)&(hi<150))|((lo<90)&(hi<130))|((lo<110)&(hi<110))
    fuel&=(z>=20)&(z<360)
    inner=((lo<30)&(hi<130))|((lo<70)&(hi<110))|((lo<90)&(hi<90))
    region=np.where(fuel,np.where(inner,1,0),3)
    iy,ix=assembly(y),assembly(x)
    for (aj,ai),d in zip(ROD_SITES,depths):
        if d:
            across=(iy==aj)&(ix==ai)
            # The axial reflector below the active fuel is always unrodded.
            rods=across&(z>=max(20,380-d))
            region=np.where(rods,np.where(fuel,2,4),region)
    data=XS[region].transpose(3,0,1,2).copy()
    data[:7,~active]=XS[3,:7][:,None]
    f=np.pad(data,[(0,0),(1,1),(1,1),(1,1)],mode="edge")
    return f, np.pad(active,1,constant_values=False), region

def active_pairs(active,axis):
    left=[slice(None)]*3
    right=left.copy()
    left[axis]=slice(0,-1)
    right[axis]=slice(1,None)
    return tuple(left),tuple(right),active[tuple(left)],active[tuple(right)]

def stencils(x,active,h):
    out=[]
    for diff,absorp in ((x[0],x[2]+x[4]),(x[1],x[3])):
        diag=np.where(active,absorp,1.)
        faces=[]
        for a in (2,1,0):
            left,right,hasl,hasr=active_pairs(active,a)
            d0,d1=diff[left],diff[right]
            g=2*d0*d1/(d0+d1)/h**2
            face=np.zeros_like(diag)
            face[left]=np.where(hasl&hasr,g,0.)
            diag[left]+=face[left]
            diag[right]+=face[left]
            vl=hasl&~hasr
            vr=hasr&~hasl
            if a!=0:  # left x/y face lies on the mirror, side steps do not
                index=[slice(None)]*3
                index[a]=0
                vr[tuple(index)]=False
            diag[left]+=vl*ROBIN*d0/(d0+ROBIN*h/2)/h
            diag[right]+=vr*ROBIN*d1/(d1+ROBIN*h/2)/h
            faces.append(face)
        out.append(np.stack((diag,*faces)))
    return out

class IAEASolver(Solver):
    def __init__(self,x,active,h,backend):
        self.gpu=backend=="gpu"
        self.device=backend
        self.active=active
        coeff=stencils(x,active,h)
        x=x.copy()
        x[4:7,~active]=0.
        if self.gpu:
            import gpu
            self.kernel=gpu.kernel()
            self.x=torch.as_tensor(x,device="cuda").contiguous()
            self.w=[torch.as_tensor(v,device="cuda").contiguous() for v in coeff]
        else:
            self.x=x
            self.w=coeff

def csr(x,active,h):
    # Independent cell-face enumeration on the active mesh. There is no padded
    # rectangular approximation to the stepped physical boundary.
    n=active.sum()
    rank=np.full(active.shape,-1,dtype=int)
    rank[active]=np.arange(n)
    coords=np.argwhere(active)
    result=[]
    for d,loss in ((x[0],x[2]+x[4]),(x[1],x[3])):
        diag=loss[active].copy()
        rows=[np.arange(n)]
        cols=[rows[0]]
        vals=[diag]
        for axis,normal in itertools.product(range(3),(-1,1)):
            shift=coords.copy()
            shift[:,axis]+=normal
            idx=tuple(shift.T)
            ids=rank[idx]
            inside=ids>=0
            di=d[active]
            dj=d[idx]
            g=2*di*dj/(di+dj)/h**2
            diag[inside]+=g[inside]
            rows.append(np.flatnonzero(inside))
            cols.append(ids[inside])
            vals.append(-g[inside])
            vacuum=~inside
            if axis!=0 and normal==-1:
                vacuum&=coords[:,axis]!=1
            diag[vacuum]+=ROBIN/(h*(1+ROBIN*h/(2*di[vacuum])))
        result.append(coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr())
    return result

def eigen_reference(x,active,h):
    a,b=csr(x,active,h)
    s,f1,f2=x[4:7,active]
    def solve(matrix):
        m=1/matrix.diagonal()
        preconditioner=LinearOperator(matrix.shape,matvec=lambda b:b*m,dtype=np.float64)
        def fn(rhs):
            u,status=cg(matrix,rhs,M=preconditioner,atol=0.,rtol=2e-13,maxiter=800)
            if status:
                raise ArithmeticError(f"reference CG status {status}")
            return u
        return fn
    ia,ib=solve(a),solve(b)
    def flux(src):
        u=ia(src)
        return u,ib(s*u)
    def action(src):
        u,v=flux(src)
        return f1*u+f2*v
    vz=np.random.default_rng(711).uniform(.25,1.25,len(s))
    k,q=eigs(LinearOperator(a.shape,matvec=action,dtype=np.float64),k=1,which="LM",ncv=18,
             tol=3e-12,maxiter=2000,v0=vz)
    assert abs(k[0].imag)<1e-9
    k=float(k[0].real)
    q=q[:,0].real
    if q.sum()<0:
        q=-q
    u,v=flux(q)
    peak=max(u.max(),v.max())
    u,v=u/peak,v/peak
    assert min(u.min(),v.min())>=-1e-11
    rhs=np.stack(((f1*u+f2*v)/k,s*u))
    residual=np.linalg.norm(np.stack((a@u,b@v))-rhs)/np.linalg.norm(rhs)
    out=np.zeros((2,*active.shape))
    out[:,active]=np.stack((u,v))
    # Check separately implemented online stencil on the converged solution.
    engine=IAEASolver(x,active,h,"cpu")
    applied=np.stack([engine.apply(g,out[g])[active] for g in (0,1)])
    np.testing.assert_allclose(applied,np.stack((a@u,b@v)),rtol=1e-11,atol=1e-13)
    assert residual<1e-10
    return out,k,float(residual)

def assembly_powers(x,f,active,h):
    yy,xx=np.meshgrid(np.arange(h/2,170,h),np.arange(h/2,170,h),indexing="ij")
    ay,ax=assembly(yy),assembly(xx)
    fiss=(np.sum(x[6]*f[1],axis=0))[1:-1,1:-1]
    power=np.zeros((9,9))
    np.add.at(power,(ay,ax),fiss)
    # Multiply axis-half and center-quarter assemblies to full-assembly equivalent.
    volume=power.copy()
    power[0,:]*=2
    power[:,0]*=2
    power*=44.25/volume.sum()
    return power

