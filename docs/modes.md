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

<figure class="view-figure">
<svg viewBox="0 0 640 400" role="img" aria-label="One pixel's ray through the optical-depth surfaces, with the local axes and the observer's axes" style="width:100%;max-width:640px;height:auto;color:var(--md-default-fg-color)">
  <defs>
    <marker id="vf-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker>
    <marker id="vf-o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d9730d"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-opacity="0.4" stroke-dasharray="5 4">
    <line x1="60" y1="330" x2="600" y2="330"/><line x1="60" y1="260" x2="600" y2="260"/>
    <line x1="60" y1="190" x2="600" y2="190"/><line x1="60" y1="120" x2="600" y2="120"/>
  </g>
  <g font-size="12" fill="currentColor" fill-opacity="0.7" font-family="sans-serif">
    <text x="62" y="325">log τ = 0.5</text><text x="62" y="255">log τ = −0.5</text>
    <text x="62" y="185">log τ = −1.5</text><text x="62" y="115">log τ = −2.5</text>
  </g>
  <line x1="164" y1="348" x2="398" y2="36" stroke="currentColor" stroke-width="2"/>
  <g fill="currentColor"><circle cx="177.5" cy="330" r="4"/><circle cx="230" cy="260" r="4"/><circle cx="282.5" cy="190" r="4"/><circle cx="335" cy="120" r="4"/></g>
  <g font-size="13" fill="currentColor" font-family="sans-serif"><text x="404" y="40">ray of one pixel,</text><text x="404" y="56">toward the observer</text></g>
  <line x1="230" y1="260" x2="269.6" y2="207.2" stroke="#d9730d" stroke-width="3.2"/>
  <line x1="269.6" y1="207.2" x2="300" y2="230" stroke="#d9730d" stroke-width="1.6" stroke-dasharray="3 3"/>
  <line x1="230" y1="260" x2="298" y2="231" stroke="currentColor" stroke-width="2.4" marker-end="url(#vf-a)"/>
  <text x="304" y="228" font-size="15" font-weight="bold" fill="currentColor" font-family="sans-serif">B</text>
  <g stroke="currentColor" stroke-width="1.4" stroke-dasharray="3 3"><line x1="230" y1="260" x2="300" y2="260"/><line x1="300" y1="260" x2="300" y2="231"/></g>
  <g font-size="12" fill="currentColor" font-family="sans-serif"><text x="252" y="276">B_x</text><text x="306" y="250">B_z</text></g>
  <g font-size="12" fill="#d9730d" font-family="sans-serif"><text x="203" y="226">B_LOS</text><text x="284" y="210">B_⊥</text></g>
  <g stroke="#d9730d" stroke-width="1.8"><line x1="530" y1="150" x2="566" y2="102" marker-end="url(#vf-o)"/><line x1="530" y1="150" x2="578" y2="186" marker-end="url(#vf-o)"/></g>
  <circle cx="508" cy="166" r="6" fill="none" stroke="#d9730d" stroke-width="1.5"/><circle cx="508" cy="166" r="1.8" fill="#d9730d"/>
  <g font-size="14" fill="#d9730d" font-family="sans-serif"><text x="570" y="100">n</text><text x="582" y="193">e₁</text><text x="490" y="190">e₂</text></g>
  <g font-size="12" fill="#d9730d" font-family="sans-serif"><text x="404" y="214">observer's axes: n along the rays,</text><text x="404" y="228">e₁, e₂ on the sky (e₂ out of the page);</text><text x="404" y="242">the same for every pixel and node</text></g>
  <g font-size="12" fill="currentColor" font-family="sans-serif"><text x="404" y="286">• nodes: on the ray, one per τ level,</text><text x="404" y="300">  at heights HSEMHS solves for</text></g>
  <g stroke="currentColor" stroke-width="1.6"><line x1="560" y1="375" x2="608" y2="375" marker-end="url(#vf-a)"/><line x1="560" y1="375" x2="560" y2="327" marker-end="url(#vf-a)"/></g>
  <g font-size="14" fill="currentColor" font-family="sans-serif"><text x="612" y="380">x̂</text><text x="566" y="334">ẑ</text></g>
  <text x="548" y="394" font-size="12" text-anchor="end" fill="currentColor" font-family="sans-serif">local axes: the same at every node</text>
</svg>
<figcaption>One pixel at μ = 0.8, azimuth 0, seen from the side. Its nodes (dots) lie on the slanted ray, one per τ level. At
every node B is one vector: as an inversion gives it, along the line of sight and across it on the sky (B_LOS, B_⊥ and
the azimuth χ of B_⊥ from e₁, orange), or along the fixed local axes (B_x, B_y, B_z). The two are the same arrow in two
fixed sets of axes, so converting between them is one rotation that depends only on μ and the azimuth of the view.</figcaption>
</figure>


**τ and mass grids.** The input is what an inversion of off-centre profiles returns: one ray per pixel, with T and B on
the inversion's τ (or m) nodes **along the line of sight**. Nothing is interpolated in depth.

* **Pixel positions.** `x`, `y` are the footprints of the rays in the local frame, on a regular grid. When the image axes
  are along and across the tilt and μ is nearly constant over the field of view, the image grid is already such a grid:
  take dx = p/μ along the tilt (`azimuth_deg = 0` for +x) and dy = p for sky pixels of size p, and keep the inversion's
  values as they are. A field of view rotated relative to the tilt, or so large that μ varies, must first be interpolated
  onto a regular footprint grid.
* **The field** can be given as the inversion returns it, `B_los`, `B_perp` and `B_azimuth` (disambiguated), and HSEMHS
  rotates it to the local frame of the view:
  B = B_los n + B_perp (cos χ e₁ + sin χ e₂), with n = (sin θ cos φ, sin θ sin φ, cos θ) toward the observer, e₁ the image
  of the +x axis on the sky and e₂ = n × e₁. Or give `B_x`, `B_y`, `B_z` in the local frame. See [Input files](input.md#optical-depth-grid).

```toml
[view]
mu = 0.8
azimuth_deg = 0.0          # the rays lean toward +x: +x points toward disk centre
geometry = "inclined"
```

`column-hse-ltau` balances each ray on its own, so `inclined`
gives the plane-parallel result; `mhs-poisson-ltau` uses the slanted geometry in the force balance. The cut is at the
vertical depth `logtau_cut` by default (`poisson.cut_frame = "vertical"`), that is at log τ_LOS = `logtau_cut` − log₁₀ μ.

**Height grids.** The atmosphere is already in the solar frame, so the angle changes **only the optical depth** (τ₅₀₀ and
z(τ = 1)); P and ρ are the same. With `inclined` τ is integrated along slanted rays through the cube.

μ = 1 gives exactly the vertical result in every geometry.
