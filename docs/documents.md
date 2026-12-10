# Derivations and implementation

Each mode has two documents: the physics, derived step by step, and the implementation (discretisation, solver,
configuration, verification and timings).

| Mode | Physics | Implementation |
|---|---|---|
| `column-hse-ltau` | [PDF](physics/column-hse-ltau.pdf) | [PDF](technical/column-hse-ltau.pdf) |
| `mhs-poisson-ltau` | [PDF](physics/mhs-poisson-ltau.pdf) | [PDF](technical/mhs-poisson-ltau.pdf) |
| `column-hse-logm` | [PDF](physics/column-hse-logm.pdf) | [PDF](technical/column-hse-logm.pdf) |
| `mhs-poisson-logm` | [PDF](physics/mhs-poisson-logm.pdf) | [PDF](technical/mhs-poisson-logm.pdf) |
| `column-hse-z` | [PDF](physics/column-hse-z.pdf) | [PDF](technical/column-hse-z.pdf) |
| `mhs-poisson-z` | [PDF](physics/mhs-poisson-z.pdf) | [PDF](technical/mhs-poisson-z.pdf) |
| `full-mhs-z` | [PDF](physics/full-mhs-z.pdf) | [PDF](technical/full-mhs-z.pdf) |

The column-mass documents describe what differs from the optical-depth ones. The equation of state, the adjoint, the MPI
layer and threading are in shared sections included in each. The LaTeX sources are in `docs/physics/` and
`docs/technical/` of the repository; rebuild them with `bash docs/build.sh`.
