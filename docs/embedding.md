# Calling HSEMHS from Julia

Besides the configuration files, the fixed-field modes can be called from Julia code, for example inside an inversion
loop. The calls are collective over an MPI communicator; each rank passes its own slab of columns.

```julia
using HSEMHS, MPI
MPI.Init()

ws = prepare_embedded(MPI.COMM_WORLD, :mhs_poisson_ltau;
                      axis = logtau,                  # log10 τ500, increasing (top first)
                      x = x, y = y,                   # global, uniform, increasing [m]
                      eos = "cache/eos_table_fullz.h5",
                      g = 274.0,
                      column = ColumnTauOptions(align = "ptot"),
                      poisson = PoissonTauOptions(logtau_cut = -4.0),
                      view = ViewOptions(mu = 1.0))

res = solve_embedded!(ws, lnT, Bx, By, Bz)             # ln(T/K) and B [T] on this rank's slab, (vertical, y, x)
res.status.status, res.status.reason                  # converged, :converged
z, P, z1 = res.z, res.Pgas, res.z_tau1                 # [m], [Pa], (y, x) [m]

keep = snapshot(res)                                  # res is overwritten by the next solve
free_embedded!(ws)
```

## Modes

`:column_hse_z`, `:mhs_poisson_z`, `:column_hse_ltau`, `:mhs_poisson_ltau`, `:column_hse_logm`, `:mhs_poisson_logm`.
The column options are a `ColumnZOptions` (height modes: `anchor`, `P_ref`, …) or a `ColumnTauOptions` (τ and mass
modes); the solver options a `PoissonZOptions`, `PoissonTauOptions` or `PoissonMassOptions`, whose fields are the keys of
[`[poisson]`](configuration.md#poisson).

## The slab of a rank

Ranks own contiguous ranges of x columns, and every rank holds all y. The arrays passed to `solve_embedded!` and returned
in `res` have the shape `(vertical, ny, nx_rank)`.

## The result

`res` (an `EquilibriumResult`) has `lnP`, `Pgas` [Pa], `rho` [kg m⁻³], `ne` [m⁻³], `chi500` [m⁻¹], `tau500`,
`logtau500`, `z` [m], `z_tau1` (y, x) [m], `eos_flags`, `Pgas_start` (the column-HSE start of the Poisson modes) and
`status`, with the outcome, the number of steps and timing in `status.stats`.

## Options of `solve_embedded!`

| Keyword | Description |
|---|---|
| `start = :previous` | `mhs-poisson-ltau`, `-logm`: start from the last solution of this workspace, corrected for the change of the column HSE (a warm start for inversion loops). Default `:column_hse`. |
| `lnne` | Column modes on the height and τ grids: take the electron density as given; P and ρ follow from (T, nₑ) through the EOS with no hydrostatic integration. |

## A field in the observer's frame

`solve_embedded!` takes the field in the local frame. For a field as an inversion returns it,

```julia
Bx, By, Bz = los_to_local(Blos, Bperp, azimuth, mu, azimuth_deg)    # azimuth in radians; local_to_los is the inverse
```

with the conventions of [Input files](input.md#optical-depth-grid) and the workspace's view.

Derivatives of the result with respect to T and B (adjoints and tangents) are also available; see the implementation
documents in [Documents](documents.md).
