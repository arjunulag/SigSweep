import os
import sys
from pathlib import Path

# Single-threaded BLAS before NumPy loads (see sigsweep/nmf.py).
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
