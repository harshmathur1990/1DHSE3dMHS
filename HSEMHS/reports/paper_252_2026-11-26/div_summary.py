"""∇·B and force imbalance of the μ = 1 states (review round 2, experiments 1 and 2), from scripts/ltaucut/force_diag.jl
outputs: medians over log τ500 ∈ [−3, 0] (as Fig. 5 and Sect. 4.4) of |f_h|, |f_z| (net force / ρg),
ε_div = |B||∇·B|/(μ₀ρg) and |∇·B|/Σ|∂_iB_i|, over all columns and over the strong-field columns (|B| > 500 G at log τ = 0);
also the 90th and 99th percentiles of ε_div. Every state carries the same B on the same τ levels, so ∇·B differs only
through the heights.

usage: python div_summary.py OUT.txt LABEL:DIAG.h5 ...   (IODIR ../IO/tau252 for the mask)
"""
import sys

import h5py
import numpy as np

out = open(sys.argv[1], "w")
with h5py.File("../IO/tau252/input_eos_mu1.0.nc") as f:
    lt = f["log10tau500"][:]; k0 = int(np.argmin(abs(lt)))
    strong = (np.sqrt(sum(f[c][:, :, k0] ** 2 for c in ("B_x", "B_y", "B_z"))).T > 0.05)


def p(*a):
    print(*a); print(*a, file=out)


p("medians over log τ500 ∈ [−3, 0]; ε_div = |B||∇·B|/(μ₀ρg); rel = |∇·B|/Σ|∂_iB_i|; strong: |B| > 500 G at log τ = 0")
p(f"{'state':16s} | {'|f_h|':>6s} {'|f_z|':>6s} {'ε_div':>7s} {'p90':>6s} {'p99':>6s} {'rel':>5s} | strong: {'|f_h|':>6s} {'|f_z|':>6s} {'ε_div':>7s} {'rel':>5s}")
for a in sys.argv[2:]:
    lab, fn = a.split(":", 1)
    with h5py.File(fn) as g:
        l = g["logtau500"][:]; ph = (l >= -3) & (l <= 0)
        fh = g["fh"][ph]; fz = np.abs(g["fz"][ph]); dv = g["div"][ph]; dr = g["divrel"][ph]
    s = np.broadcast_to(strong, fh.shape)
    med = lambda v, m=None: np.nanmedian(v if m is None else v[m])
    p(f"{lab:16s} | {med(fh):6.3f} {med(fz):6.3f} {med(dv):7.4f} {np.nanpercentile(dv, 90):6.3f} {np.nanpercentile(dv, 99):6.3f} "
      f"{med(dr):5.3f} | strong: {med(fh, s):6.3f} {med(fz, s):6.3f} {med(dv, s):7.4f} {med(dr, s):5.3f}")
out.close()
