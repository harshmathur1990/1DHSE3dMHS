# The modes

Every mode solves, or approximates, the static force balance

$$
-\nabla P + \mathbf J\times\mathbf B - \rho g\,\hat{\mathbf z} = 0,\qquad
\mathbf J = \nabla\times\mathbf B/\mu_0,\qquad \rho = \rho(T, P)\ \text{from the equation of state}.
$$

The modes differ in the grid of the input and in what is solved. `run.mode` selects one.

| `run.mode` | Grid | Fixed | Solved | MPI layout |
|---|---|---|---|---|
| `column-hse-ltau` | log τ₅₀₀ | T, B | P and heights per column | x slabs |
| `mhs-poisson-ltau` | log τ₅₀₀ | T, B | P and heights, coupled, below the cut | x slabs |
| `column-hse-logm` | log₁₀ m | T, B | P = g m, heights and τ₅₀₀ per column | x slabs |
| `mhs-poisson-logm` | log₁₀ m | T, B | as `mhs-poisson-ltau`, on the mass axis | x slabs |
| `column-hse-z` | height z | T | P per column, anchored at one level | 2-D blocks |
| `mhs-poisson-z` | height z | T, B | P below `z_cut_m` | x slabs |
| `full-mhs-z` | height z | T | P and a divergence-free B together | 2-D blocks |

The `mhs-poisson` modes keep **B fixed**. A fixed field cannot in general hold up every horizontal density contrast, so
they minimise the force imbalance rather than remove it. Only `full-mhs-z` adjusts B.

Derivations and implementation notes for each mode are in the [PDF documents](documents.md).

## Optical-depth grid

### `column-hse-ltau`

Hydrostatic equilibrium along each line of sight, independently:

$$
\frac{\mathrm d\ln P}{\mathrm d\ln\tau} = \frac{g\,\tau\,\rho}{\chi\,P},\qquad \frac{\mathrm dz}{\mathrm d\ln\tau} = -\frac{\tau}{\chi},
$$

integrated downward with Heun substeps from a top closure `P_top = g τ_top / κ_top` (κ = χ/ρ constant above the top level).
The columns are then aligned by requiring P + B²/2μ₀ to be equal at one height (`tau_grid.align = "ptot"`), and a gauge
sets the mean height of τ₅₀₀ = 1 to zero. No reference pressure is needed. About a minute for a 504² × 95 cube on one node.

Use it as the baseline and as the start of `mhs-poisson-ltau`.

### `mhs-poisson-ltau`

Starts from `column-hse-ltau` and solves for ln P on every level below `poisson.logtau_cut` and one height per column,
minimising a weighted sum of squares of the residuals of all three components of the force balance. The horizontal
residual on a level is the pressure gradient at constant height,

$$
R_x = -\partial_x\ln P\big|_\tau - W\,\partial_x z\big|_\tau + L_x/P,\qquad W = (\rho g - L_z)/P,
$$

so the tilt of a τ surface couples the pressures and heights of neighbouring pixels. Above the cut the layers stay
hydrostatic and move with their pixel. The solver is a matrix-free Gauss–Newton (Levenberg–Marquardt) method with
preconditioned conjugate gradients; it stops when the predicted decrease of the objective is below `gn_tol`, confirmed by a
check at the returned state (see [Stopping](running.md#how-a-solve-stops)).

Key settings: `poisson.logtau_cut` (default −4, about the temperature minimum), `poisson.max_steps` (25),
`poisson.precond` ([Configuration](configuration.md#poisson)).

!!! note "The cut"
    In the layers where the field dominates (plasma β < 1) a fixed field is far from force-free, and the solver can only
    balance its Lorentz force with extreme pressures. On the test snapshot a cut above log τ = −4 failed. Keep the cut at or
    below the temperature minimum unless you have tested otherwise.

## Column-mass grid

### `column-hse-logm`

The same as `column-hse-ltau` with column mass m in place of τ and ρ in place of χ: P = g m with no opacity, heights from
dz = −dm/ρ, and τ₅₀₀ computed as an output. m is in kg m⁻² (or `g cm-2` with a `units` attribute on `log10m`).

### `mhs-poisson-logm`

The solver of `mhs-poisson-ltau` on the mass axis, with `poisson.logm_cut` (default −0.5, the median column mass at
log τ = −4 in the test snapshot) in place of `logtau_cut`.

## Height grid

### `column-hse-z`

d ln P/dz = −1/H(T, P) in each column, with an adaptive RK4 integration (`column_hse.rk_tol`). One pressure `P_ref` is
prescribed at the anchor level (`column_hse.anchor`, the bottom by default) of **every** column; `P_ref = "from_input"`
reads the attribute `P_ref_Pa` of the input. τ₅₀₀ is integrated from the top.

### `mhs-poisson-z`

Starts from `column-hse-z` and minimises the relative force residual F/P for ln P below `poisson.z_cut_m` (B fixed,
column HSE above). Converges slowly on large residuals; low-β layers inflate the pressure, hence the cut.

### `full-mhs-z`

Experimental. Solves for P and the magnetic field together on a staggered grid, with B = curl A so that ∇·B = 0 to
round-off. The objective combines the force balance, the distance of B from the input field and smoothness terms. A run on
a 504² cube takes more than a day on four nodes, and no production run has met its stopping rule. `run.output` is a
directory (checkpoints, `history.csv`, `atmosphere_final.h5`); the settings are in `[full_mhs]`.

## Viewing angle

`[view]` sets the line of sight: `mu` = cos θ (0 < μ ≤ 1), `azimuth_deg` = φ from +x toward +y, and `geometry`.
Every mode except `full-mhs-z` accepts it.

| `geometry` | Meaning |
|---|---|
| `plane_parallel` (default) | every column vertical; τ_LOS = τ_vertical / μ (the RH 1.5-D convention) |
| `inclined` | the levels of a pixel lie along its slanted ray: x = ξ + t_x z, y = η + t_y z, with t = tan θ (cos φ, sin φ) |

**τ and mass grids.** The input axis is τ (or m) **along the line of sight**, one ray per pixel, as an inversion of
off-centre profiles returns it. The pixels must be on a regular, deprojected footprint grid in the local solar frame (a
sky pixel p becomes p perpendicular to the tilt and p/μ along it), and B must be in the local frame (z vertical). Resampling
the sky pixels and transforming the field are up to you. `column-hse-ltau` balances each ray on its own, so `inclined`
gives the plane-parallel result; `mhs-poisson-ltau` uses the slanted geometry in the force balance. The cut is at the
vertical depth `logtau_cut` by default (`poisson.cut_frame = "vertical"`), that is at log τ_LOS = `logtau_cut` − log₁₀ μ.

**Height grids.** The atmosphere is already in the solar frame, so the angle changes **only the optical depth** (τ₅₀₀ and
z(τ = 1)); P and ρ are the same. With `inclined` τ is integrated along slanted rays through the cube.

μ = 1 gives exactly the vertical result in every geometry.
