"""Portable imports for the archived numerical kernels."""
import os
from pathlib import Path
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from numba import njit
import torch
from threadpoolctl import threadpool_limits
_limit=threadpool_limits(limits=1)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT=Path(__file__).resolve().parent
