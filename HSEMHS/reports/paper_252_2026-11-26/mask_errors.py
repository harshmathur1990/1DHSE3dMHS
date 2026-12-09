"""Errors of the Table 1 runs split by field strength (review round 2, experiment 3): strong (|B| > 500 G), quiet
(|B| < 100 G) and intermediate columns, masks and gauge as metrics.py (|B| at log τ = 0 of the case's input; every state,
the truth included, shifted to mean z(τ500 = 1) = 0). Per mask: bias (mean), rms and scatter (standard deviation) of
the z(τ500 = 1) error, and the bias and rms of Δln P over the solved band (log τ ≥ −4, log10 m ≥ −0.5).

usage: python mask_errors.py RUNDIR IODIR [EXTRA_RUN:CASE:LABEL ...]   (writes RUNDIR/mask_errors.txt)
EXTRA_RUN is a τ-grid output path without .h5 (relative to RUNDIR or absolute), CASE its input case (e.g. eos_mu1.0).
"""
import os
import sys

import h5py
import numpy as np

RD, IO = sys.argv[1:3]
out = open(f"{RD}/mask_errors.txt", "w")

CASES = [  # (label, run, input case, grid)
    ("μ=1 own τ: column HSE", "colhse_eos_mu1.0", "eos_mu1.0", "tau"),
    ("μ=1 own τ: MHS -4", "mhs_eos_mu1.0", "eos_mu1.0", "tau"),
    ("μ=1 M3D τ: column HSE", "colhse_m3d_mu1.0", "m3d_mu1.0", "tau"),
    ("μ=1 M3D τ: MHS -4", "mhs_m3d_mu1.0", "m3d_mu1.0", "tau"),
    ("μ=0.707 inc: column HSE", "colhse_eos_mu0.707_az0", "eos_mu0.707_az0", "tau"),
    ("μ=0.707 inc: MHS -4", "mhs_eos_mu0.707_az0", "eos_mu0.707_az0", "tau"),
    ("μ=0.5 inc: column HSE", "colhse_eos_mu0.5_az0", "eos_mu0.5_az0", "tau"),
    ("μ=0.5 inc: MHS -4", "mhs_eos_mu0.5_az0", "eos_mu0.5_az0", "tau"),
    ("μ=0.5 pp: MHS -4", "mhspp_eos_mu0.5_az0", "eos_mu0.5_az0", "tau"),
    ("m: column HSE", "colhse_logm_mu1.0", "logm_mu1.0", "m"),
    ("m: MHS -0.5", "mhs_logm_mu1.0", "logm_mu1.0", "m"),
]
for a in sys.argv[3:]:
    run, case, label = a.split(":", 2)
    CASES.append((label, run, case, "tau"))


def p(*a):
    print(*a); print(*a, file=out)


def masks(case):
    with h5py.File(f"{IO}/input_{case}.nc") as f:
        lt = f["log10tau500"][:]; k0 = int(np.argmin(abs(lt)))
        B = np.sqrt(sum(f[c][:, :, k0] ** 2 for c in ("B_x", "B_y", "B_z"))).T      # (y, x)
    return {"strong": B > 0.05, "quiet": B < 0.01, "interm.": (B >= 0.01) & (B <= 0.05)}


def tau_truth(case):
    with h5py.File(f"{IO}/truth_{case}.h5") as f:
        z1 = f["truth/z_tau1_m"][:]
        return dict(lt=f["logtau500"][:], u=f["truth/lnP"][:], z1=z1 - z1.mean())


p("z(τ500=1) error (km) and Δln P over the solved band, by mask: bias / rms / scatter (std); n = columns")
p(f"{'case':28s} {'mask':8s} {'n':>6s} | {'z1 bias':>8s} {'rms':>6s} {'std':>6s} | {'ΔlnP bias':>9s} {'rms':>6s}")
truths = {}
for label, run, case, grid in CASES:
    path = run if os.path.isabs(run) else f"{RD}/{run}"
    try:
        f = h5py.File(f"{path}.h5")
    except OSError:
        p(f"({path}.h5 missing)"); continue
    M = masks("eos_mu1.0" if grid == "m" else case)
    if grid == "tau":
        T = truths.setdefault(case, tau_truth(case)); g = f["tau_grid"]; band = T["lt"] >= -4.0; Tu = T["u"]
    else:
        T = truths.setdefault("eos_mu1.0", tau_truth("eos_mu1.0")); g = f["mass_grid"]
        with h5py.File(f"{IO}/truth_{case}.h5") as t:
            lt = t["log10m"][:]; Tu = np.log(t["Pgas"][:]).transpose(2, 1, 0)
        band = lt >= -0.5
    z1 = g["z_tau1_m"][:]; z1 = z1 - z1.mean()
    dz1 = (z1 - T["z1"]) / 1e3
    dP = (np.log(g["Pgas"][:]) - Tu)[band]
    f.close()
    for name, m in M.items():
        e = dz1[m]; d = dP[:, m]
        p(f"{label:28s} {name:8s} {m.sum():6d} | {e.mean():+8.1f} {np.sqrt(np.mean(e ** 2)):6.1f} {e.std():6.1f} | "
          f"{d.mean():+9.3f} {np.sqrt(np.mean(d ** 2)):6.3f}")
out.close()
