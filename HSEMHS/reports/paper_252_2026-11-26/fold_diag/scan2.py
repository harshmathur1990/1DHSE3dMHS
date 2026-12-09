# Columns whose ln P above log tau = 0 exceeds the deepest ln P anywhere in the cut -4 solution (pressure higher than at the bottom)
import sys, h5py, numpy as np
ref = h5py.File('mhs_eos_mu1.0.h5')['tau_grid']; lpmax = np.log(ref['Pgas'][:]).max()
zr = ref['z_tau1_m'][:]
for path in sys.argv[1:]:
    g = h5py.File(path)['tau_grid']; lt = g['logtau500'][:]; lp = np.log(g['Pgas'][:]); z1 = g['z_tau1_m'][:]
    up = lt <= 0
    bad = np.any(lp[up] > lpmax, axis=0)
    print(f'== {path}: {bad.sum()} columns with ln P above log tau 0 > {lpmax:.2f} (cut -4 max); ', end='')
    for j, i in zip(*np.nonzero(bad)):
        k = np.argmax(lp[:, j, i])
        print(f'\n   (j,i)=({j},{i}) max ln P {lp[k,j,i]:.2f} at log tau {lt[k]:.1f}; levels above table-edge-1: {(lp[:,j,i] > 33.5).sum()}; z(tau=1) {z1[j,i]/1e3:.1f} km (cut -4: {zr[j,i]/1e3:.1f}; median {np.median(z1)/1e3:.1f})', end='')
    d = z1 - zr
    print(f'\n   rms z(tau=1) - cut -4 solution: all {d.std()/1e3:.1f} km, without these {d[~bad].std()/1e3:.1f} km')
