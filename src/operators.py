"""FP64 matrix-free diffusion stencils and diagonally preconditioned conjugate gradient."""
from runtime import np, njit, torch


def make_stencils(x):
    """coefficients per group [diagonal, positive x face, positive y face, positive z face]."""
    z, y, n = x.shape[-3:]
    empty = torch.zeros_like if torch.is_tensor(x) else np.zeros_like
    stack = torch.stack if torch.is_tensor(x) else np.stack
    out = []
    for d, removal in ((x[0], x[2] + x[4]), (x[1], x[3])):
        dia = removal.clone() if torch.is_tensor(x) else removal.copy()
        faces = []
        for axis, invh in ((2, (n-1)/240.), (1,(y-1)/240.), (0,(z-1)/300.)):
            left, right = [slice(None)]*3, [slice(None)]*3
            left[axis], right[axis] = slice(0,-1), slice(1,None)
            left, right = tuple(left), tuple(right)
            face = empty(d)
            face[left] = 2*d[left]*d[right]/(d[left]+d[right])*(invh*invh)
            dia[left] += face[left]
            dia[right] += face[left]
            faces.append(face)
        out.append(stack([dia, *faces]))
    return out


@njit(cache=True, nogil=True)
def apply_cpu(w,x,y):
    nz,ny,nx = x.shape
    for k in range(1,nz-1):
        for j in range(1,ny-1):
            for i in range(1,nx-1):
                y[k,j,i] = (w[0,k,j,i]*x[k,j,i] - w[1,k,j,i]*x[k,j,i+1]
                            - w[1,k,j,i-1]*x[k,j,i-1] - w[2,k,j,i]*x[k,j+1,i]
                            - w[2,k,j-1,i]*x[k,j-1,i] - w[3,k,j,i]*x[k+1,j,i]
                            - w[3,k-1,j,i]*x[k-1,j,i])


@njit(cache=True, nogil=True)
def solve_cpu(w,b,x,rtol):
    N = b.size
    x = x.copy()
    v = np.zeros_like(b)
    r = np.empty_like(b)
    p = np.empty_like(b)
    apply_cpu(w, x, v)
    rf, pf, vf, bf, xf = r.ravel(),p.ravel(),v.ravel(),b.ravel(),x.ravel()
    diag = w[0].ravel()
    rho, rr, bb = 0.,0.,0.
    for i in range(N):
        rf[i] = bf[i]-vf[i]
        pf[i] = rf[i]/diag[i]
        rho += pf[i]*rf[i]
        rr += rf[i]*rf[i]
        bb += bf[i]*bf[i]
    cap = rtol*rtol*bb
    if rr <= cap:
        return x, 1
    for step in range(1, 501):
        apply_cpu(w,p,v)
        pap = 0.
        for i in range(N):
            pap += pf[i]*vf[i]
        alpha = rho/pap
        rho1, rr = 0.,0.
        for i in range(N):
            xf[i] += alpha*pf[i]
            rf[i] -= alpha*vf[i]
            rr += rf[i]*rf[i]
            vf[i] = rf[i]/diag[i]
            rho1 += rf[i]*vf[i]
        if rr <= cap:
            return x, step+1
        beta = rho1/rho
        for i in range(N):
            pf[i] = vf[i]+beta*pf[i]
        rho = rho1
    raise RuntimeError("PCG did not converge")


class Solver:
    def __init__(self, x, device="cpu"):
        self.device = device
        self.gpu = device == "gpu"
        if self.gpu:
            import gpu
            self.kernel = gpu.kernel()
            self.x = torch.as_tensor(x, dtype=torch.float64,device="cuda").contiguous()
        else:
            self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.w = make_stencils(self.x)

    def inner(self,g,b,x):
        if self.gpu:
            return self.kernel.solve(self.w[g],b.contiguous(),x.contiguous(),1e-11)
        return solve_cpu(self.w[g],np.ascontiguousarray(b),np.ascontiguousarray(x),1e-11)

    def apply(self,g,x):
        if self.gpu:
            return self.kernel.apply(self.w[g],x.contiguous())
        out = np.zeros_like(x)
        apply_cpu(self.w[g],np.ascontiguousarray(x),out)
        return out
