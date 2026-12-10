# Reading output in Python

The outputs are plain HDF5; `h5py` and `numpy` are all you need.

## Load a τ-grid result

```python
import h5py
import numpy as np

def load_tau(path):
    """Fields of a column-hse-ltau / mhs-poisson-ltau output, transposed to (x, y, tau) like the input."""
    out = {}
    with h5py.File(path) as f:
        out["attrs"] = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        g = f["tau_grid"]
        out["logtau"] = g["logtau500"][:]
        for k in ("z_m", "Pgas", "rho", "T", "Bx", "By", "Bz"):
            out[k] = g[k][:].transpose(2, 1, 0)          # (tau, y, x) -> (x, y, tau)
        out["z_tau1"] = g["z_tau1_m"][:].T               # (y, x) -> (x, y)
        out["x"], out["y"] = f["coords/x_m"][:], f["coords/y_m"][:]
    return out

mhs = load_tau("out/my_map_mhs.h5")
col = load_tau("out/my_map_colhse.h5")
print(mhs["attrs"]["status"], mhs["attrs"]["stop_reason"], mhs["attrs"]["steps"])
```

For a column-mass output use the group `mass_grid` and the axis `log10m`, and read `logtau500` as a field.

## The depression of τ₅₀₀ = 1

```python
B0 = np.sqrt(mhs["Bx"]**2 + mhs["By"]**2 + mhs["Bz"]**2)[:, :, np.argmin(abs(mhs["logtau"]))]
strong, quiet = B0 > 0.05, B0 < 0.01                    # 500 G and 100 G at log tau = 0
for name, r in (("column HSE", col), ("MHS", mhs)):
    d = r["z_tau1"][strong].mean() - r["z_tau1"][quiet].mean()
    print(f"{name}: strong minus quiet z(tau=1) = {d / 1e3:.1f} km")
```

## Interpolate to a height grid

The levels are at different heights in different pixels. To put a quantity on a common height grid, interpolate each
column in z, which decreases with the level index:

```python
z_new = np.linspace(-500e3, 1000e3, 151)                 # m
lnP = np.log(mhs["Pgas"])
lnP_z = np.full(mhs["Pgas"].shape[:2] + z_new.shape, np.nan)
for i in range(lnP.shape[0]):
    for j in range(lnP.shape[1]):
        z = mhs["z_m"][i, j, ::-1]                       # increasing
        lnP_z[i, j] = np.interp(z_new, z, lnP[i, j, ::-1], left=np.nan, right=np.nan)
```

## Plot a vertical cut

```python
import matplotlib.pyplot as plt

j = 120                                                 # a row of pixels
x = np.broadcast_to(mhs["x"][:, None], mhs["z_m"][:, j].shape) / 1e3
plt.pcolormesh(x, mhs["z_m"][:, j] / 1e3, np.log10(mhs["Pgas"][:, j]), shading="gouraud")
plt.plot(mhs["x"] / 1e3, mhs["z_tau1"][:, j] / 1e3, "k-", label="τ₅₀₀ = 1")
plt.xlabel("x [km]"); plt.ylabel("z [km]"); plt.colorbar(label="log₁₀ P [Pa]"); plt.legend()
plt.show()
```
