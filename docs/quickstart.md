# Quick start

This walks through the main use case: an inversion has given you T and B on log τ₅₀₀ for every pixel of a map at disk
centre, and you want the gas pressure and the height of every level, with the horizontal force balance. Work in
`HSEMHS/` throughout, with the [EOS table built](installation.md#the-equation-of-state-table).

## 1. Write the input file

The τ-grid input is an HDF5 (or netCDF4) file with the arrays below; full details in [Input files](input.md#optical-depth-grid).

```python
import h5py
import numpy as np

# From your inversion (local solar frame, B already disambiguated):
#   logtau : (ntau,)          log10 tau500, increasing: the TOP level first
#   x, y   : (nx,), (ny,)     pixel positions in metres, uniform, increasing
#   T      : (nx, ny, ntau)   temperature in K
#   Bx, By, Bz : (nx, ny, ntau) field in TESLA (1 G = 1e-4 T)
with h5py.File("../IO/my_map.nc", "w") as f:
    f["log10tau500"] = logtau
    f["x"] = x
    f["x"].attrs["units"] = "m"
    f["y"] = y
    f["y"].attrs["units"] = "m"
    f["temperature"] = T
    f["B_x"] = Bx
    f["B_y"] = By
    f["B_z"] = Bz
    f.attrs["gravity_m_s2"] = 274.0
```

!!! warning "Units of T and B"
    On the τ and column-mass grids T is read in K and B in tesla, **without conversion**: a field in gauss would be taken
    as 10⁴ times too strong.

## 2. Write the configuration

Copy `config/modes/mhs-poisson-ltau.toml` and change the input and output:

```toml
[run]
mode = "mhs-poisson-ltau"
output = "out/my_map_mhs.h5"
overwrite = true

[input]
file = "../IO/my_map.nc"

[physics]
g = 274.0

[eos]
table_file = "cache/eos_table_fullz.h5"

[tau_grid]
align = "ptot"

[poisson]
logtau_cut = -4.0
```

Every key not given takes its default ([Configuration](configuration.md)). The force balance is solved from the bottom of
the input up to `logtau_cut`; above it the layers stay hydrostatic.

## 3. Run

```sh
~/.julia/bin/mpiexecjl --project=. -n 8 julia --project=. -t 8 scripts/run.jl my_map_mhs.toml
echo "exit code $?"
```

Here 8 MPI ranks with 8 threads each, one rank per memory domain of a 64-core node; on a laptop use `-n 1` and `-t` the
number of cores. A 252 × 252 map with 95 levels takes 1.5–3.6 min on one such node (column HSE alone about 1 min). See
[Running](running.md).

## 4. Check that it converged

The last lines of the log say how the solve ended:

```text
[   56.8s] mhs-poisson-ltau: stop check (step 7): qualified, regularised decrement in [8.65e-10, 1.74e-07] (tol 1e-03) ...
[   56.8s] mhs-poisson-ltau: converged: decrement < 1e-03 qualified (last max|δc| 348.9 m)
[   64.1s] mhs-poisson-ltau: z(τ=1) p1/p50/p99 -18.8 / -1.5 / 26.4 km; wrote out/my_map_mhs.h5
```

Exit code 0 means converged; 2 means a valid atmosphere that did not meet the stopping rule; 3 and 4 mean failure, with no
output written ([Exit codes](running.md#exit-codes)). The output also records the outcome in its attributes `status` and
`stop_reason`.

## 5. Read the result

```python
import h5py
import matplotlib.pyplot as plt

with h5py.File("out/my_map_mhs.h5") as f:
    print(f.attrs["status"], f.attrs["stop_reason"], f.attrs["steps"])
    logtau = f["tau_grid/logtau500"][:]      # (ntau,)
    z = f["tau_grid/z_m"][:]                 # (ntau, ny, nx)  note the order
    P = f["tau_grid/Pgas"][:]                # Pa
    z1 = f["tau_grid/z_tau1_m"][:]           # (ny, nx) height of tau500 = 1

plt.imshow(z1 / 1e3, origin="lower", cmap="RdBu_r")
plt.colorbar(label="z(τ₅₀₀ = 1) [km]")
plt.show()
```

The input was (x, y, τ); the output is (τ, y, x) in h5py. Strong-field regions should appear as depressions of the
τ₅₀₀ = 1 surface. For comparison, run the same input with `mode = "column-hse-ltau"`, which balances each column alone and
gives a smaller depression. More in [Output files](output.md) and [Reading output in Python](python.md).
