# Installation

## Requirements

| Requirement | Notes |
|---|---|
| Julia ≥ 1.11 | The recorded environment (`HSEMHS/Manifest.toml`) is Julia 1.12.3; 1.13.1 has also been used. |
| C++17 compiler | Builds the Wittmann equation-of-state library. |
| MPI | Any MPI that MPI.jl supports. The bundled MPICH (MPICH_jll) works on one node. |
| Python 3 with `numpy`, `h5py` | Only for the tests (Python oracles), for preparing inputs and for post-processing. |

## Getting the code

```sh
git clone https://github.com/harshmathur1990/HSEMHS.git
cd HSEMHS/HSEMHS
```

The repository root holds the documentation and the Wittmann EOS source (`wittman-eos/`). The Julia package is in
`HSEMHS/`: **run everything from that directory**. Relative paths in the configuration files resolve from the working
directory, and `--project=.` must point at `HSEMHS/`.

## Julia dependencies

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'             # Julia packages
julia --project=. -e 'using Pkg; Pkg.build("WittBifrostEOS")'   # compiles the EOS library for this platform
julia --project=. -e 'using MPI; MPI.install_mpiexecjl()'       # installs ~/.julia/bin/mpiexecjl
julia --project=. -e 'using HSEMHS'                             # precompiles; must finish without error
```

The equation of state, the opacity and their tables live in the package
[WittBifrostEOS](https://github.com/harshmathur1990/WittBifrostEOS), which `Project.toml` pins by Git revision.
`mpiexecjl` launches with the MPI library that MPI.jl was built with. A system `mpiexec` works only if MPI.jl is
configured for that same MPI (`MPIPreferences`).

## The equation-of-state table

Every mode interpolates ρ, nₑ and the 500 nm extinction χ₅₀₀ from a table in (ln T, ln P). The table is not in Git (about
250 MB); build it once:

```sh
julia --project=. -t 32 scripts/run.jl config/eos_table_bifrost385_fullz.toml   # writes cache/eos_table_fullz.h5
```

The table covers T from 2172 K to 1.78 MK and log₁₀(P/Pa) from −13 to 15. The temperature range comes from
`reports/gate0_bifrost385_fullz.h5` (in Git), an audit of a Bifrost snapshot; the pressure range is set in the config
(`eos.logP_range`). A column that leaves the table fails with a message naming the table envelope. The table records a
checksum of its arrays, which is checked whenever it is loaded. All mode configs point to it with
`eos.table_file = "cache/eos_table_fullz.h5"`.

!!! note "Directories not in Git"
    `IO/` (input cubes), `HSEMHS/cache/` (EOS tables) and `HSEMHS/out/` (run outputs) are in `.gitignore`. After a fresh
    clone you supply your own inputs and build the table as above.

## Checking the installation

```sh
HSEMHS_PYTHON=$(which python3) julia --project=. -t 16 test/runtests.jl
```

The suite also runs the multi-rank tests on 2, 4 and 6 ranks; `HSEMHS_SKIP_MPI=1` skips them. A single quick check is
to run the [quick start](quickstart.md) on a small crop.
