# Layer-collapse scan of tau-grid outputs: thinnest layers, extreme ln P below the cut, pressure jump across the cut
import sys, h5py, numpy as np
Ymax = 34.53877639491069
for path, cut in [a.split(':') for a in sys.argv[1:]]:
    f = h5py.File(path); cut = float(cut)
    print('==', path)
    g = f['tau_grid']; z = g['z_m'][:]; lp = np.log(g['Pgas'][:]); lt = g['logtau500'][:]
    if lt is None:
        lt1 = f['log_tau'][:] if 'log_tau' in f else None
    else:
        lt1 = lt[:, 0, 0] if lt.ndim == 3 else lt
    kc = int(np.argmin(np.abs(lt1 - cut)))
    dz = z[1:] - z[:-1]                      # top first: should be < 0
    rel = -dz / np.maximum(np.abs(z[1:]), 1.0)
    print(f'  cut level {kc} (log tau {lt1[kc]:.2f}); max dz {dz.max():.3e} m; min -dz {(-dz).min():.3e} m; min -dz/|z| {rel.min():.3e}')
    print(f'  layers with -dz < 1 mm: {(-dz < 1e-3).sum()} in {np.any(-dz < 1e-3, axis=0).sum()} columns; < 1 m: {(-dz < 1).sum()} in {np.any(-dz < 1, axis=0).sum()} columns')
    s = lp[kc + 1:]
    print(f'  ln P below the cut: max {s.max():.2f} (table edge {Ymax:.2f}), p99.99 {np.percentile(s, 99.99):.2f}; columns with ln P > 25: {np.any(s > 25, axis=0).sum()}')
    jump = lp[kc + 1] - lp[kc]
    print(f'  ln P jump cut -> first solved level: median {np.median(jump):.3f}, max {jump.max():.2f}, min {jump.min():.2f}')
    k, j, i = np.unravel_index(np.argmin(-dz), dz.shape)
    print(f'  thinnest layer at k {k} (log tau {lt1[k]:.2f}), column (j,i)=({j},{i}): dz {dz[k,j,i]:.3e} m, ln P {lp[k,j,i]:.2f} -> {lp[k+1,j,i]:.2f}, z {z[k,j,i]/1e3:.1f} km')
