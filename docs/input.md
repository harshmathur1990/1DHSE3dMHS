# Input files

A run reads one input file, HDF5 or netCDF4 (a netCDF4 file is an HDF5 file), named by `input.file`. Its layout depends on
the grid. Array shapes below are as h5py and netCDF report them (C order); Julia sees them reversed.

## Optical-depth grid

For `column-hse-ltau` and `mhs-poisson-ltau`. One line of sight per pixel, all on a common log τ₅₀₀ axis.

| Name | Dimensions | Units | Notes |
|---|---|---|---|
| `log10tau500` | `(ntau,)` | — | log₁₀ τ₅₀₀ along the line of sight, **increasing** (top level first) |
| `x` | `(nx,)` | `units` attribute (m, km, cm, Mm); m if absent | uniform, increasing; footprint positions for μ < 1 |
| `y` | `(ny,)` | as `x` | uniform, increasing |
| `temperature` | `(nx, ny, ntau)` | K | read without conversion |
| field | `(nx, ny, ntau)` | | either frame, below |

| Global attribute | Used for |
|---|---|
| `gravity_m_s2` | g, when `physics.g = "from_input"`; otherwise give `physics.g` a number |

The field is given in **one** of two frames:

| Name | Units | Frame |
|---|---|---|
| `B_x`, `B_y`, `B_z` | T, read **without conversion** | local solar frame: x, y horizontal, z vertical |
| `B_los` | T, or G with `units = "G"` | observer's frame: the component along the line of sight, positive toward the observer |
| `B_perp` | T, or G with `units = "G"` | observer's frame: the strength of the transverse field, ≥ 0 |
| `B_azimuth` | `units` attribute `deg` or `rad`, **required** | observer's frame: direction of the transverse field on the sky, counterclockwise as the observer sees it from the image of the +x axis; disambiguated |

The observer's-frame field is what an inversion of off-centre profiles returns; HSEMHS rotates it to the local frame with
the run's `[view]` μ and azimuth (`los_to_local`, [Viewing angle](modes.md#viewing-angle)), so the solver works in the local frame and the
output has `Bx`, `By`, `Bz`; it then also writes the field back in the observer's frame (`B_los`, `B_perp`,
`B_azimuth_deg`), and its attribute `field_input` records which was given (`local` or `los`). The figure in
[Viewing angle](modes.md#viewing-angle) shows the two sets of axes. A file with both sets, or an incomplete set, is refused.

The names of the x and y datasets can be changed with `input.x` and `input.y`; the other names are fixed. The spacing dx,
dy is taken from the first interval, and x, y are periodic. The vertical axis need not be uniform.

!!! warning
    T must be in K, and `B_x`, `B_y`, `B_z` in tesla: a field in gauss is read as 10⁴ times too strong, and nothing detects
    this. `B_los` and `B_perp` honour a `units` attribute.

Example: `IO/tau252/input_eos_mu1.0.nc`, 252 × 252 pixels × 95 levels from log τ = −8 to 1.4, built from a Bifrost
snapshot by `scripts/inputs/make_tau_input.jl`.

## Column-mass grid

For `column-hse-logm` and `mhs-poisson-logm`. As the optical-depth grid, with `log10m` in place of `log10tau500`:

| Name | Dimensions | Units | Notes |
|---|---|---|---|
| `log10m` | `(nm,)` | kg m⁻², or `g cm-2` given as a `units` attribute | increasing (top level first); m along the line of sight for μ < 1 |

!!! warning
    A cgs axis without `units = "g cm-2"` multiplies every pressure by 10 (1 g cm⁻² = 10 kg m⁻²), and this cannot be
    detected.

## Height grid

For `column-hse-z`, `mhs-poisson-z` and `full-mhs-z`. A cube on a common height grid, netCDF4 style.

| Name | Dimensions | Units (`units` attribute, required) | Notes |
|---|---|---|---|
| `x`, `y` | `(nx,)`, `(ny,)` | m, km, cm or Mm | strictly increasing |
| `z` | `(nz,)` | m, km, cm or Mm | strictly **decreasing** (top level first) |
| `temperature` | `(nx, ny, nz)`, any order of named dimensions | K | |
| `B_x`, `B_y`, `B_z` | as `temperature` | T, G or gauss | converted to tesla |

The dimensions of the 3-D arrays are identified from their `DIMENSION_LIST` (netCDF dimension scales named `x`, `y`,
`z` or `depth`), so their order does not matter, and an extra dimension of length one (time) is allowed. The dataset
names can be changed with `input.temperature`, `input.bx`, `input.by`, `input.bz`, `input.x`, `input.y`, `input.z`.

| Global attribute | Used for |
|---|---|
| `periodic_x`, `periodic_y` (1 or 0) | lateral periodicity; **required** (or the FITS cards `PERIOD_X`, `PERIOD_Y` in a `fits_header` attribute of the temperature) |
| `period_x_m`, `period_y_m` | the periods, if not the grid length |
| `P_ref_Pa` | the anchor pressure, when `column_hse.P_ref = "from_input"` |
| `gravity_m_s2` | g, when `physics.g = "from_input"` |
| `vertical_order` | if present, must be `top_first` |

`input.crop_z_m = [zmin, zmax]` keeps only the levels in that range. `full-mhs-z` also needs `P_ref_Pa`, `period_x_m`,
`period_y_m` and `gravity_m_s2`.

Example: `scripts/inputs/make_hse_input.py` writes such a file from a Bifrost snapshot.

## Checking an input

The run stops with exit code 4 and a message before any computation if the input does not match, for example:

```text
input file has no dataset "temperature"
z is not strictly decreasing (top-first storage required)
dataset B_x: unit "kG" is not an accepted field unit (…)
log10 τ500 must increase (top level first) in ../IO/my_map.nc
```
