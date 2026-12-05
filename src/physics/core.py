"""Independent interior-CSR reference for the full nodal FP64 problem."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from .materials import LENGTHS

MID = (slice(1, -1),) * 3


def group_matrices(inputs, lengths=LENGTHS):
    fields = np.asarray(inputs, dtype=np.float64)
    shape = fields.shape[1:]
    sizes = np.array(shape) - 2
    n = int(np.prod(sizes))
    strides = [int(sizes[1] * sizes[2]), int(sizes[2]), 1]
    result = []
    for diff, reaction in [(fields[0], fields[2] + fields[4]), (fields[1], fields[3])]:
        center = diff[MID]
        diagonal = reaction[MID].copy()
        diagonals, offsets = [], []
        for axis, (length, stride) in enumerate(zip(lengths, strides)):
            h_inv2 = ((shape[axis] - 1) / length)**2
            for direction in [-1, 1]:
                adjacent = list(MID)
                adjacent[axis] = slice(None, -2) if direction < 0 else slice(2, None)
                neighbor = diff[tuple(adjacent)]
                face = 2.0 * h_inv2 * center * neighbor / (center + neighbor)
                diagonal += face
                if direction > 0:
                    last = [slice(None)] * 3
                    last[axis] = -1
                    face[tuple(last)] = 0.
                    values = -face.ravel()[:n-stride]
                    diagonals.extend([values, values])
                    offsets.extend([-stride, stride])
        result.append(sp.diags([diagonal.ravel(), *diagonals], [0, *offsets],
                               shape=(n, n), format='csr'))
    return tuple(result)


def reference(inputs, compute_second=False, lengths=LENGTHS):
    """ARPACK on F A^-1 with independent, tightly converged PCG group solves."""
    fields = np.asarray(inputs, dtype=np.float64)
    a1, a2 = group_matrices(fields, lengths)
    s12, f1, f2 = (fields[i][MID].flatten() for i in (4, 5, 6))
    n = len(s12)
    def make_solver(a):
        inv_diag = 1.0 / a.diagonal()
        precond = sla.LinearOperator(a.shape, lambda x: inv_diag * x, dtype=np.float64)
        def solve(b):
            x, info = sla.cg(a, b, M=precond, atol=0., rtol=2e-13, maxiter=800)
            if info:
                raise RuntimeError(f"Inner reference CG status {info}")
            return x
        return solve
    solve1, solve2 = make_solver(a1), make_solver(a2)
    def transport(q):
        p1 = solve1(q)
        return p1, solve2(s12 * p1)
    def action(q):
        p1, p2 = transport(q)
        return f1 * p1 + f2 * p2
    operator = sla.LinearOperator((n, n), matvec=action, dtype=np.float64)
    vals, vectors = sla.eigs(operator, k=2 if compute_second else 1, which='LM',
                              tol=3e-12, ncv=24, maxiter=1500,
                              v0=np.random.default_rng(12039).uniform(.1, 1., n))
    order = np.argsort(-np.abs(vals))
    val = vals[order[0]]
    if abs(val.imag) > 1.e-11 or val.real <= 0.:
        raise RuntimeError(f"Invalid fundamental eigenvalue {val}")
    k = float(val.real)
    q = np.real(vectors[:,order[0]])
    if q.sum() < 0.: q = -q
    p1, p2 = transport(q)
    scale = max(p1.max(), p2.max())
    p1, p2 = p1 / scale, p2 / scale
    q = f1 * p1 + f2 * p2
    rhs = np.stack([q / k, s12 * p1])
    residual = np.linalg.norm(np.stack([a1 @ p1, a2 @ p2]) - rhs) / np.linalg.norm(rhs)
    if residual > 1e-10 or not np.isfinite(residual) or min(p1.min(), p2.min()) < -1e-11:
        raise RuntimeError(f"Uncertified label k={k} residual={residual}")
    shape = fields.shape[1:]
    flux = np.zeros((2, *shape))
    flux[(slice(None), *MID)] = np.stack([p1, p2]).reshape(2, *(s-2 for s in shape))
    # Relative best rank-one error of axial-versus-radial matricization.
    unfolded = flux[0].reshape(shape[0], -1)
    sing = np.linalg.svd(unfolded, compute_uv=False)
    rank1_tail = np.linalg.norm(sing[1:]) / np.linalg.norm(sing)
    return dict(flux=flux, keff=k, residual=float(residual),
                rho=float(abs(vals[order[1]]/val)) if compute_second else np.nan,
                rank1_tail=float(rank1_tail))
