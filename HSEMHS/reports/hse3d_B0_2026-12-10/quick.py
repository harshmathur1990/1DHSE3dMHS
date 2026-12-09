"""Quick z(τ=1) metrics of the finished B = 0 runs next to the paper's runs with B (masks from the real field)."""
import os

import h5py
import numpy as np

D = "out/hse3d_B0_2026-12-10"; IO = "../IO/tau252"
REF = {"cutp": "out/review2_exp45_2026-11-27", "mhs_w": "out/weights_2026-11-27", "": "out/paper_252_timing_2026-11-26"}
CASES = {"mhs_eos_mu1.0": "eos_mu1.0", "mhs_m3d_mu1.0": "m3d_mu1.0", "mhs_eos_mu0.707_az0": "eos_mu0.707_az0",
         "mhs_eos_mu0.5_az0": "eos_mu0.5_az0", "mhspp_eos_mu0.5_az0": "eos_mu0.5_az0", "mhs_w0.1": "eos_mu1.0",
         "mhs_w10": "eos_mu1.0", "cutp_m0.3": "eos_mu1.0", "cutp_p0.3": "eos_mu1.0", "cutp_m0.69": "eos_mu1.0",
         "cutp_p0.69": "eos_mu1.0"}


def masks(case):
    with h5py.File(f"{IO}/input_{case}.nc") as f:
        lt = f["log10tau500"][:]; k0 = int(np.argmin(abs(lt)))
        B = np.sqrt(sum(f[c][:, :, k0] ** 2 for c in ("B_x", "B_y", "B_z"))).T
    return B > 0.05, B < 0.01


def z1(fn, key="tau_grid/z_tau1_m"):
    with h5py.File(fn) as f:
        a = f[key][:]; A = dict(f.attrs)
    st = A.get("status", b"-"); st = st.decode() if isinstance(st, bytes) else st
    return a - a.mean(), st, int(A.get("steps", 0))


def line(tag, fn, case):
    s, q = masks(case); zt = z1(f"{IO}/truth_{case}.h5", "truth/z_tau1_m")[0]; z, st, n = z1(fn)
    dt = zt[s].mean() - zt[q].mean(); d = z[s].mean() - z[q].mean(); e = z - zt
    rms = lambda a: np.sqrt(np.mean(a ** 2)) / 1e3
    print(f"  {tag:5s} {st:10s} {n:3d} | rms {rms(e):5.1f} corr {np.corrcoef(z.ravel(), zt.ravel())[0, 1]:.2f} | "
          f"dep {d / 1e3:+6.1f} ({100 * d / dt:4.0f}%) of {dt / 1e3:+.1f} | strong rms {rms(e[s]):5.1f} quiet rms {rms(e[q]):5.1f}")


for run, case in CASES.items():
    fn = f"{D}/{run}.h5"
    if not os.path.exists(fn):
        continue
    print(run)
    line("B=0", fn, case)
    ref = next(v for k, v in REF.items() if run.startswith(k))
    line("B", f"{ref}/{run}.h5", case)
    if run.startswith("mhs_eos_mu") or run.startswith("mhs_m3d"):
        line("colHSE", f"out/paper_252_timing_2026-11-26/{run.replace('mhs_', 'colhse_')}.h5", case)
