"""FP64 projection using small Gram matrices and fixed-size history storage."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from subspace_iteration import (
    array, compact, field_stack, linear_response, norm, qr_columns,
    ritz_vector, source, torch, to_numpy, vector_matrix,
)


def small_pack(gpu, *matrices):
    if not gpu:
        return matrices
    sizes = [item.numel() for item in matrices]
    host = to_numpy(torch.cat([item.reshape(-1) for item in matrices]))
    return tuple(block.reshape(item.shape) for block, item in
                 zip(np.split(host, np.cumsum(sizes)[:-1]), matrices))


def empty_columns(example, count):
    shape = (count, example.size if isinstance(example, np.ndarray) else example.numel())
    if torch.is_tensor(example):
        return torch.empty(shape, dtype=example.dtype, device=example.device).T
    return np.empty(shape, dtype=example.dtype).T


def put_columns(destination, value):
    if torch.is_tensor(destination):
        destination.copy_(value)
    else:
        destination[...] = value


class History:
    def __init__(self, p, g, f, keep, extra):
        self.keep = keep
        self.p = empty_columns(p, keep)
        self.g = empty_columns(g, keep)
        self.f = empty_columns(f, keep)
        self.d = empty_columns(p, keep + extra)
        self.tmp = empty_columns(p, keep + extra)
        self.clear()

    def clear(self):
        self.count = self.next = 0

    def append(self, point):
        if self.keep:
            for buffer, value in zip((self.p,self.g,self.f), point):
                put_columns(buffer[:,self.next], value)
            self.next = (self.next + 1) % self.keep
            self.count = min(self.count + 1, self.keep)

    def order(self):
        start = self.next if self.count == self.keep else 0
        return (np.arange(self.count) + start) % self.count


def gpu_qr2(mat):
    """Cholesky-QR2 with a stable streamed MGS recovery for ill-conditioned inputs."""
    if not torch.is_tensor(mat):
        return qr_columns(mat)
    q = mat
    factors = []
    for _ in range(2):
        gram = to_numpy(q.T @ q)
        try:
            upper = cholesky((gram + gram.T)*.5, lower=False, check_finite=False)
            if np.min(np.diag(upper)) < np.max(np.diag(upper))*1e-6:
                raise np.linalg.LinAlgError("Ill-conditioned Gram factor")
        except np.linalg.LinAlgError:
            return streamed_qr(mat)
        inv = solve_triangular(upper,np.eye(len(upper)),check_finite=False)
        q = q @ array(inv,True)
        factors.append(upper)
    return q,factors[1] @ factors[0]


def streamed_qr(mat):
    q = empty_columns(mat[:,0],mat.shape[1])
    upper = np.zeros((mat.shape[1],mat.shape[1]))
    for j in range(mat.shape[1]):
        col = mat[:,j]
        for _ in range(2):
            coeff = q[:,:j].T @ col
            upper[:j,j] += to_numpy(coeff)
            col = col - q[:,:j] @ coeff
        upper[j,j] = float(norm(col))
        if upper[j,j] <= 1e-15:
            raise ArithmeticError("Rank-deficient starting space")
        put_columns(q[:,j], col/upper[j,j])
    return q,upper


class Calibration:
    def __init__(self, engine, p, right, left, rank, keep):
        self.rank,self.gpu = rank,engine.gpu
        unit = p/norm(p)
        u = array(right[:,:rank],self.gpu)
        self.u, r = gpu_qr2(u-unit[:,None]*(unit@u)[None,:])
        self.check_rank(r,"right")
        self.w = None
        if left is not None:
            self.w,r = gpu_qr2(array(left[:,:rank+1],self.gpu))
            self.check_rank(r,"test")
        zero = engine.x[5]*0.
        guesses = field_stack(zero,zero,self.gpu)
        self.flux = empty_columns(guesses.reshape(-1),rank)
        self.ku = empty_columns(p,rank)
        self.calls = [0,0]
        for j in range(rank):
            rhs = zero.clone() if self.gpu else zero.copy()
            rhs[1:-1,1:-1,1:-1] = self.u[:,j].reshape(rhs[1:-1,1:-1,1:-1].shape)
            image,c1,c2 = linear_response(engine,rhs,guesses)
            put_columns(self.flux[:,j],image.reshape(-1))
            put_columns(self.ku[:,j],compact(source(engine.x,image)))
            self.calls[0] += c1
            self.calls[1] += c2
        if self.w is not None:
            self.v = empty_columns(p,rank+1+keep)
            self.kv = empty_columns(p,rank+1+keep)
            put_columns(self.v[:,:rank],self.u)
            put_columns(self.kv[:,:rank],self.ku)

    @staticmethod
    def check_rank(r, label):
        diagonal = np.abs(np.diag(to_numpy(r)))
        if diagonal.min() <= 1e-10*diagonal.max():
            raise ArithmeticError("Rank-deficient starting "+label+" space")


def metric_orthogonalize(vector, basis, metric):
    for _ in range(2):
        vector = vector - basis @ (basis.T @ (metric @ vector))
    return vector


def metric_length(vector,metric):
    return np.sqrt(max(0.,float(vector @ metric @ vector)))


def reduced_trial(gram, wv, wk, vk, scales, rank, k):
    """The normalized QR and augmented left tests, in Gram coordinates."""
    n = gram.shape[0]
    unit = np.eye(n)
    basis = unit[:,:rank]
    for j in range(rank,n):
        z = metric_orthogonalize(unit[:,j]/scales[j-rank],basis,gram)
        length = metric_length(z,gram)
        if length >= 1e-5:
            basis = np.column_stack((basis,z/length))
        elif j == rank:
            return None
    wq = wv @ basis
    w_image = wk @ basis
    nleft = wv.shape[0]
    if basis.shape[1] > rank+1:
        # Remove W before constructing the Gram of the extra test directions.
        # Building this Schur complement while the history directions are small
        # avoids cancellation from large coefficients of nearly repeated sources.
        remainder = gram - wv.T @ wv
        extra = np.zeros((n,0))
        for z in basis[:,rank+1:].T:
            t = metric_orthogonalize(z,extra,remainder)
            length = metric_length(t,remainder)
            if length >= 1e-5:
                extra = np.column_stack((extra,t/length))
        if extra.shape[1]:
            wq = np.vstack((wq,extra.T @ remainder @ basis))
            w_image = np.vstack((w_image,extra.T @ (vk-wv.T@wk) @ basis))
    z = ritz_vector(wq,w_image,k)
    return None if z is None else basis @ z


def pg_trial(cal,current,history,k):
    p,kp,f = current
    rank = cal.rank
    size = rank+1+history.count
    v,kv = cal.v[:,:size],cal.kv[:,:size]
    put_columns(v[:,rank],p)
    put_columns(kv[:,rank],kp)
    order = history.order() if history.count else ()
    # Center each history image against the current source before forming Gram.
    # The current column is retained, so the span and rank test are unchanged.
    scales = [norm(p)]
    for j,h in enumerate(order,rank+1):
        ph,kh = history.p[:,h],history.g[:,h]
        put_columns(v[:,j],ph-p)
        put_columns(kv[:,j],kh-kp)
        scales.append(norm(ph))
    scales = torch.stack(scales) if cal.gpu else np.asarray(scales)
    gram,wv,wk,vk,scales = small_pack(cal.gpu,v.T@v,cal.w.T@v,cal.w.T@kv,v.T@kv,scales)
    coeff = reduced_trial(gram,wv,wk,vk,scales,rank,k)
    if coeff is None:
        return None
    raw_coeff = np.zeros(history.count)
    raw_coeff[order] = coeff[rank+1:]
    c = array(coeff,cal.gpu)
    flux = cal.flux @ c[:rank] + f*(c[rank]-c[rank+1:].sum())
    if history.count:
        flux = flux + history.f[:,:history.count] @ array(raw_coeff,cal.gpu)
    return v @ c,kv @ c,flux


def affine_trial(current, history, k, gpu, w=None, gamma=1., form="weighted", cal=None):
    p,kp,f = current
    count = history.count
    columns = count + (cal.rank if cal is not None else 0)
    derivative = history.d[:,:columns]
    tmp = history.tmp[:,:columns]
    # Retain the stable order of operations in the residual differences. Only
    # source-side scratch storage is used, and all matrices are preallocated.
    if gpu:
        torch.sub(history.g[:,:count],kp[:,None],out=derivative[:,:count])
        torch.sub(history.p[:,:count],p[:,None],out=tmp[:,:count])
        tmp[:,:count].mul_(k)
        derivative[:,:count].sub_(tmp[:,:count])
    else:
        np.subtract(history.g[:,:count],kp[:,None],out=derivative[:,:count])
        np.subtract(history.p[:,:count],p[:,None],out=tmp[:,:count])
        tmp[:,:count] *= k
        derivative[:,:count] -= tmp[:,:count]
    if cal is not None:
        mag = norm(p)
        mass = cal.u.sum(0)
        put_columns(derivative[:,count:], (cal.ku-kp[:,None]*mass)*mag -
                    k*((cal.u-p[:,None]*mass)*mag))
    residual = kp-k*p
    gram = derivative.T @ derivative
    rhs = -(derivative.T @ residual)
    if w is None:
        gram,rhs = small_pack(gpu,gram,rhs)
    else:
        moments = w.T @ derivative
        start = w.T @ residual
        gram,rhs,moments,start = small_pack(gpu,gram,rhs,moments,start)
        if form=="augmented":
            diag = np.sqrt(np.maximum(np.diag(gram),1e-28))
            tested = gram/diag[:,None]
            gram = tested.T @ tested/columns + .05*gram
            rhs = tested.T @ (rhs/diag)/columns + .05*rhs
        weight = gamma**2-1
        gram = gram + weight*(moments.T @ moments)
        rhs = rhs - weight*(moments.T @ start)
    order = np.r_[history.order(),np.arange(count,columns)]
    s,v = np.linalg.eigh(gram[np.ix_(order,order)])
    valid = s > max(s[-1]*1e-10,1e-26)
    if not valid.any():
        return None
    weights = v[:,valid] @ ((v[:,valid].T @ rhs[order])/s[valid])
    if np.linalg.norm(weights)>2000.:
        return None
    physical = np.empty(columns)
    physical[order] = weights
    c = array(physical,gpu)
    hist_c = c[:count]
    coeff = 1.-hist_c.sum()
    if cal is None:
        return tuple(coeff*point + hist[:,:count] @ hist_c
                     for point,hist in zip(current,(history.p,history.g,history.f)))
    modes = mag*c[count:]
    coeff = coeff - mass@modes
    return tuple(coeff*point + hist[:,:count] @ hist_c + static@modes
                 for point,hist,static in zip(current,(history.p,history.g,history.f),(cal.u,cal.ku,cal.flux)))

