"""Copies of the paper inputs with B = 0 (3D hydrostatic test): make_b0.py SRC DST, both IO/tau252-like directories.

Every input_*.nc (and perturbed/input_*.nc) is copied with B_x, B_y, B_z set to zero; T and the τ (or m) axis unchanged.
"""
import glob
import os
import shutil
import sys

import h5py
import numpy as np

SRC, DST = sys.argv[1:3]
for src in sorted(glob.glob(f"{SRC}/input_*.nc") + glob.glob(f"{SRC}/perturbed/input_*.nc")):
    dst = os.path.join(DST, os.path.relpath(src, SRC))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        for c in ("B_x", "B_y", "B_z"):
            f[c][...] = 0.0
        bmax = max(float(np.abs(f[c][...]).max()) for c in ("B_x", "B_y", "B_z"))
    print(dst, "max|B| =", bmax)
