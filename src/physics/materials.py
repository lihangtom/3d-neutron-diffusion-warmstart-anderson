"""Deterministic synthetic reflected two-group cores, with no critical rescaling."""
from __future__ import annotations

import hashlib
import numpy as np


SHAPE = (24, 48, 48)
LENGTHS = (300.0, 240.0, 240.0)
CHANNELS = ("D1", "D2", "Sa1", "Sa2", "S12", "Nf1", "Nf2", "chi1", "chi2")
SPLITS = {"train": 128, "val": 16, "blind": 64}

# Coarse material categories. D in cm and macroscopic cross sections in cm^-1.
# Rows: radial/axial reflector, low/medium/high producing fuel, rodded homogenate.
MATERIALS = np.array([
    [1.55, .49, .0035, .0190, .0280, 0., 0.],
    [1.34, .42, .0086, .0790, .0205, .0044, .094],
    [1.30, .40, .0082, .0800, .0210, .0047, .100],
    [1.27, .39, .0080, .0810, .0213, .0050, .106],
    [1.13, .31, .0125, .1200, .0175, .0026, .070],
], dtype=np.float32)


def canonical_hash(array):
    """Full voxel array (or macro map), quotienting all xy-D4 and z-reflection."""
    hashes = []
    for flip_z in (array, array[::-1]):
        for image in (flip_z, flip_z[..., ::-1]):
            for r in range(4):
                view = np.rot90(image, r, axes=(-2, -1))
                hashes.append(hashlib.sha256(view.tobytes(order="C")).hexdigest())
    return min(hashes)


def layout(split, index):
    rng = np.random.default_rng(np.random.SeedSequence([20261128, list(SPLITS).index(split), index]))
    family = 4 if index % 2 == 0 else 6
    fuel_map = rng.integers(1, 4, size=(family, family), dtype=np.uint8)
    # The central 36 x 36 nodes aligned symmetrically accommodate both families.
    interior = np.repeat(np.repeat(fuel_map, 36 // family, axis=0), 36 // family, axis=1)
    categories = np.zeros(SHAPE, dtype=np.uint8)
    categories[2:-2, 6:-6, 6:-6] = interior[None]
    n_rods = int(rng.integers(1, 4 if family == 4 else 6))
    rod_sites = rng.choice(family**2, n_rods, replace=False)
    for site in rod_sites:
        y, x = divmod(int(site), family)
        side = 36 // family
        width = 3 if side == 9 else 2
        start = (side - width) // 2
        row, col = 6 + y * side + start, 6 + x * side + start
        depth = int(rng.integers(4, 17))
        categories[22-depth:22, row:row+width, col:col+width] = 4
    # Geometry equivalence keys do not depend on floating-point coefficients.
    parent = canonical_hash(categories)
    macro = canonical_hash(fuel_map[None])
    fields = np.empty((9, *SHAPE), np.float32)
    fields[:7] = MATERIALS[categories].transpose(3, 0, 1, 2)
    fields[7] = 1.
    fields[8] = 0.
    return fields, family, parent, macro, n_rods
