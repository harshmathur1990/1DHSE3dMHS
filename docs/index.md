# HSEMHS

HSEMHS builds the thermodynamic atmosphere that goes with a given **temperature** and **magnetic field**: gas pressure,
density, optical depth at 500 nm and, on optical-depth or column-mass grids, the geometric height of every level. The
input can be the output of a Stokes inversion (T and B on log τ₅₀₀ or column mass, one line of sight per pixel) or a
simulation cube on a height grid.

The simplest answer is hydrostatic equilibrium in each column (**column HSE**). The magnetohydrostatic (**MHS**) modes add
the horizontal force balance, including the Lorentz force, which couples neighbouring pixels: on a tilted τ surface part
of the weight of the gas acts sideways, so pressure differences between pixels are balanced by differences in the heights
of their levels. This is what produces, for example, the Wilson depression of strong-field regions.

The code is written in Julia, runs with MPI and threads, and reads and writes HDF5 (netCDF4) files.

## Which mode do I need?

| Your input | You want | Mode |
|---|---|---|
| Inversion output: T, B on log τ₅₀₀ | heights and pressure, columns independent | [`column-hse-ltau`](modes.md#column-hse-ltau) |
| Inversion output: T, B on log τ₅₀₀ | heights and pressure with the horizontal force balance (Wilson depression) | [`mhs-poisson-ltau`](modes.md#mhs-poisson-ltau) |
| T, B on log₁₀ column mass | as above, on a mass axis | [`column-hse-logm`](modes.md#column-hse-logm), [`mhs-poisson-logm`](modes.md#mhs-poisson-logm) |
| Simulation cube: T, B on a height grid | pressure and τ, columns independent | [`column-hse-z`](modes.md#column-hse-z) |
| Simulation cube: T, B on a height grid | pressure with the force balance, B fixed | [`mhs-poisson-z`](modes.md#mhs-poisson-z) |
| Simulation cube on a height grid | pressure **and** a divergence-free field adjusted together | [`full-mhs-z`](modes.md#full-mhs-z) (experimental) |

Off disk centre (μ < 1) every mode except `full-mhs-z` takes a viewing angle: see [Viewing angle](modes.md#viewing-angle).

## Where to start

1. [Installation](installation.md): Julia, the dependencies and the equation-of-state table.
2. [Quick start](quickstart.md): from an inversion's T and B to a reconstructed atmosphere, in five steps.
3. [Input files](input.md) and [Configuration](configuration.md): what goes into a run.
4. [Running](running.md): command lines, MPI and threads, the log, exit codes.
5. [Output files](output.md) and [Reading output in Python](python.md).

Before trusting a result, read [Known limitations](limitations.md).

## Conventions

* SI units in all outputs: Pa, kg m⁻³, K, T (tesla), m. Gravity points along −z; `g = 274 m s⁻²` for the Sun.
* `z` grows upward, but **vertical arrays are stored top level first** (z decreasing, τ increasing).
* Periodic boundaries in x and y.
* τ₅₀₀ is the continuum extinction (absorption and scattering) at 500 nm integrated downward from the top. Heights on τ and
  mass grids are relative: a gauge sets the mean height of τ₅₀₀ = 1 to zero.

## Citing

If you use HSEMHS, please cite H. Mathur et al., *Recovering solar atmospheric geometry with magnetohydrostatic constraints
on optical-depth and column-mass grids* (A&A, in preparation). The equation of state is that of Wittmann (1974).
