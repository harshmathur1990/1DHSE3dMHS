# Output files

Every mode writes one HDF5 file (`run.output`), except `full-mhs-z`, which writes a directory. All quantities are SI.
Shapes are as h5py reports them; **the vertical axis is first, top level first** in the τ, mass and Poisson outputs.

## Optical-depth grid

`column-hse-ltau` and `mhs-poisson-ltau`.

| Name | Dimensions | Units | Description |
|---|---|---|---|
| `tau_grid/logtau500` | `(ntau,)` | — | log₁₀ τ₅₀₀ along the line of sight (the input axis) |
| `tau_grid/z_m` | `(ntau, ny, nx)` | m | Height of every level; mean z(τ₅₀₀ = 1) = 0 |
| `tau_grid/Pgas` | `(ntau, ny, nx)` | Pa | Gas pressure |
| `tau_grid/rho` | `(ntau, ny, nx)` | kg m⁻³ | Mass density, from the EOS |
| `tau_grid/T` | `(ntau, ny, nx)` | K | Temperature (the input) |
| `tau_grid/Bx`, `By`, `Bz` | `(ntau, ny, nx)` | T | Field in the local frame (the input, or rotated from the observer's frame) |
| `tau_grid/z_tau1_m` | `(ny, nx)` | m | Height of τ₅₀₀ = 1 |
| `tau_grid/B_los`, `B_perp`, `B_azimuth_deg` | `(ntau, ny, nx)` | T, T, degrees | Only when the input gave the field in the observer's frame: the same field in that frame, as in the input |
| `coords/x_m`, `coords/y_m` | `(nx,)`, `(ny,)` | m | Pixel positions (footprints for μ < 1) |

## Column-mass grid

`column-hse-logm` and `mhs-poisson-logm`: as above in a group `mass_grid/`, with

| Name | Dimensions | Units | Description |
|---|---|---|---|
| `mass_grid/log10m` | `(nm,)` | log₁₀(kg m⁻²) | The axis, in SI even for a cgs input |
| `mass_grid/logtau500` | `(nm, ny, nx)` | — | log₁₀ τ₅₀₀, computed |

and `z_m`, `Pgas`, `rho`, `T`, `Bx`, `By`, `Bz`, `z_tau1_m` as on the τ grid.

## Attributes of the τ and mass outputs

| Attribute | Description |
|---|---|
| `mode`, `input`, `eos_table`, `eos_model`, `g` | What was run, on what |
| `field_input` | `local` (the input gave `B_x`, `B_y`, `B_z`) or `los` (`B_los`, `B_perp`, `B_azimuth`) |
| `align` | `tau_grid.align` |
| `view_mu`, `view_azimuth_deg`, `view_geometry`, `view_tx`, `view_ty` | Line of sight; (t_x, t_y) = tan θ (cos φ, sin φ) |
| `mpi_ranks`, `threads`, `hdf5_io` | Layout of the run |
| `units` | Units and array order, as text |

`mhs-poisson-ltau` and `-logm` add the outcome of the solve:

| Attribute | Description |
|---|---|
| `status` | `converged`, `max_iter`, … |
| `stop_reason` | See [How a solve stops](running.md#how-a-solve-stops) |
| `steps` | Gauss–Newton steps taken |
| `logtau_cut`, `logtau_cut_frame` | The cut |
| `phi_start`, `phi_end` | The objective at the start and the end |
| `qual_outcome`, `qual_lower`, `qual_upper` | Result and bounds of the stop check |
| `gn_decrement`, `gn_decrement_source` | Estimate of the final decrement and where it comes from |
| `solve_seconds`, `work_*` | Timing and work counters |

## Height grid

`column-hse-z`:

| Group | Contents |
|---|---|
| `input/` | Copies of the input fields |
| `output/` | `Pgas` [Pa], `rho` [kg m⁻³], `ne` [m⁻³], `Pe` [Pa], `nH_total` [m⁻³], `mu_bar`, `colmass`, `colmass_trap` [kg m⁻²], `chi500` [m⁻¹], `tau500`, `logtau500` |
| `diagnostics/` | Force residuals `R_x`, `R_y`, `R_z` [N m⁻³] of the result with B = 0, EOS and column status flags, `z_tau500_1` [m], per-layer tables |
| `meta/` | Configuration and provenance |

These arrays have the input's (x, y, z) order, z top first.

`mhs-poisson-z`: `atmosphere/{Pgas, rho, T, tau500, Bx_centre, By_centre, Bz_centre, Pgas_column_hse, z_tau1_m}` and
`coords/{x_m, y_m, z_m}`, in (z, y, x) order.

## `full-mhs-z`

The run directory holds `history.csv` (one row per accepted step: Φ and its terms, the change of z(τ = 1), residual
statistics), `candidates.csv` (every trial step), `init.h5`, alternating checkpoints `atmosphere_A.h5` and
`atmosphere_B.h5`, and `atmosphere_final.h5`. The atmosphere files contain
`atmosphere/{Pgas, T, rho, Bx_xface, By_yface, Bz_zface, Bx_centre, By_centre, Bz_centre, tau500, z_tau1_m, z_tau1_flag}`
and the restart state `solver/`, in (z, y, x) order.

## Failed runs

A run that ends with an invalid result writes no output, but a text file `<output>.failed.txt` with the status, the
reason, the messages and the configuration. A later valid run at the same path removes it.
