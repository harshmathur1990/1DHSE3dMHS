# Paper runs with the parallel Poisson modes (26 Nov 2026)

Source of Tables 1–2, Figs. 3–7 and Appendix A of the A&A method paper (`HSEMHS-Paper`, `hsemhs.tex`) from 26 Nov 2026 on. The cases,
inputs (`IO/tau252`) and settings are those of `../paper_252_2026-11-10` (see its README for the inputs, the masks and the
metrics); only the code and the layout changed. Runs on `main` at 6482ce2 (after `reports/poisson_parallel.md`), outputs in
`/mn/stornext/d9/data/harshm/HSEMHS/HSEMHS/out/paper_252_timing_2026-11-26/`.

## Runs (`configs/`)

One hyades node (hyades14, Zen 3, 8 NUMA domains of 8 cores), 8 MPI ranks × 8 threads, one rank per NUMA domain
(`test/scripts/numa_bind.sh`), MPI.jl's MPICH, Julia 1.12.3. `launch.sh 8 8 $(cat cases.txt)`: the 14 cases of Table 1;
`rest.sh`: the 12 perturbed runs, the per-step history (`scripts/viewing/measure_steps.jl` → `history_eos_mu1.0.csv`) and
the force diagnostics (`scripts/ltaucut/force_diag.jl`, 64 threads). The scripts of `../paper_252_2026-11-10` then give
`metrics.txt`, `depression_sensitivity.txt`, `alignment_depth.txt`, `perturbed_metrics.txt`, `perturbation_response.txt`
and the figures (`make_figures.py RUNDIR IODIR OUTDIR`).

`mhs_pert_large_s1` stopped unresolved with the default 400 CG iterations of the stop qualification (decrement in
[9.09e-4, 1.19e-3], tol 1e-3; kept as `mhs_pert_large_s1_qual400` in the output directory); its config has
`poisson.qual_maxit = 20000`, as `mhs_eos_mu0.5_az0`, and qualifies at step 32 with the same trajectory.

## Against the 10 Nov runs (6e0a52b, 3 ranks × 32 threads)

The solver trajectories differ from step 2 (other rank count and code), so step counts and the stalled runs change; the
converged states agree to the precision of the paper except where listed.

| case | wall 10 Nov → 26 Nov | steps | changed in the paper |
|---|---|---|---|
| μ = 1 own τ, column HSE | 39 → 59 s | – | – |
| μ = 1 own τ, MHS −4 | 197 → 123 s | 16 → 15 | – |
| cut −5 | 336 → 566 s | invalid in both (reported "folded"; a collapsed layer, see below) | wording only |
| cut −6 | 556 → 157 s | 45 → 37, stalled | z1 rms 267 → 260 km, corr 0.17 → 0.18, dep −434 → −418 km, Δlnρ 0.085 → 0.084 |
| no cut | 369 → 164 s | 35 → 34, stalled | dep −132 → −131 km |
| μ = 1 MULTI3D τ, column HSE / MHS | 41 / 145 → 53 / 101 s | 8 → 8 | – |
| μ = 0.707, column HSE / MHS | 40 / 440 → 53 / 165 s | 33 → 37 | dep −53.5 → −53.4 km (table −54 → −53) |
| μ = 0.5, column HSE / MHS | 39 / 1057 → 53 / 214 s | 34 → 33 | dep −50.4 → −50.6 km, 102 → 103 %, bootstrap 89–115 → 90–115 % |
| μ = 0.5 plane-parallel | 366 → 140 s | 25 → 24 | – |
| column mass, column HSE / MHS | 49 / 106 → 53 / 92 s | 6 → 6 | – |
| perturbed MHS | | 16–37 → 14–32 | small dep ±0.3 → ±0.4 km, large z1 rms ±0.5 → ±0.4 km |

Column HSE is slower: its solve is ~10 s; the rest is launch, input and output, more with 8 ranks than with 3. Unchanged:
force imbalances (0.018 / 0.014, 0.072 / 0.001, 0.058, 0.64, 2.24 ρg), the response rms (5.2, 14.0, 11.4, 29.4 km), the
Borrero et al. (2021) rule (step 1: mean 3.0 km, max 421 km, depression −65 km; −77 km at step 2), β at the cuts, the
alignment depths, the alternating components of the cut heights (≤ 0.042 km at μ = 1, ≤ 0.88 km at μ = 0.5).

## The cut −5 "fold" (`fold_diag/`, run in `out/fold_diag_2026-11-26/`)

The rerun with the field check instrumented (`diag.jl`, hyades6, 8 ranks × 6 threads, the same trajectory to step 100)
dumps the one rejected column (`fold_rank3_j163_i3.txt`): its heights do not rise. At the first solved level below the
cut (log τ −4.9) ln P = 33.7 (4×10¹⁴ Pa, table edge 34.5) against −2.36 at the cut, so χ = 1.5×10⁸ m⁻¹, ρ = 1.5×10⁷
kg m⁻³, and μτΔln τ/χ ≈ 10⁻¹⁴ m is below the round-off of z ≈ 994 km (1.2×10⁻¹⁰ m): z repeats exactly there and
over the next levels (Δz 0, −2×10⁻¹⁰, −5×10⁻⁹ m …). Eq. (1) is integrated with positive steps everywhere (`evaluate!`),
so z cannot rise; the check (strict decrease) rejected the equal heights and called them folded. `check_fields!` now
reports equal adjacent heights as `:collapsed` and keeps `:folded` for rising heights or τ.

The returned cut −6 and no-cut states (`scan.py`, `scan2.py`) have the same pathology without a collapse: 5 and 7
columns where ln P above log τ = 0 exceeds the deepest ln P of the cut −4 solution (10.74), the maximum at the first
solved levels below the cut (log τ −5.9 and −6.5), one column in each at the table edge (34.54, held there by the
feasibility bound). Thinnest layers 4×10⁻⁸ m and 4 mm; their z(τ=1) is off by 0.2–1.6 Mm, but without them the rms
displacement is 259.6 instead of 259.9 km and 836.2 km unchanged. Cut −4: thinnest layer 195 m, max ln P 10.74.

## Second-round review: experiments 1–3 (`review2/`, runs in `out/weights_2026-11-27/`)

1. ∇·B (`scripts/ltaucut/force_diag.jl` now also writes `div` = ε_div = |B||∇·B|/(μ₀ρg) and `divrel` =
   |∇·B|/Σ|∂_iB_i|, the same centred differences as the force; `div_summary.py` → `div_summary.txt`). Over log τ −3…0:
   ε_div median 3×10⁻⁵ for every state; strong-field columns 0.131 (Bifrost heights), 0.126 (column HSE), 0.131 (MHS),
   against |f_h|, |f_z| 0.203 / 0.110 (Bifrost), 0.140 / 0.092 (MHS) and |L|/ρg ≈ 0.6 there; divrel ≈ 0.15 everywhere.
   The discrete divergence comes from the field on the τ levels, not from the solve, but in strong-field columns it is
   of the order of the imbalance.
2. Horizontal weights ×0.1 and ×10 (`poisson.horiz_weight`, new; multiplies wc of Φ after `tp_weights!`, ereg unchanged;
   hyades6, 8 ranks × 6 threads, 465 / 403 s): both qualify (steps 32, 22). Depression −84.4 / −71.2 / −63.0 km (110 / 93 /
   82 %) for ×0.1 / 1 / 10, rms 22.8 / 22.6 / 23.5 km, corr 0.667 / 0.687 / 0.675, strong-field rms 34.2 / 28.1 / 28.1 km;
   median |f_h| / |f_z| over log τ −3…0: 0.024 / 0.004, 0.018 / 0.014, 0.008 / 0.030.
3. Errors by mask (`mask_errors.py` → `mask_errors_table1.txt` for the Table 1 runs, `mask_errors.txt` with the weighted
   runs): z(τ=1) bias / rms / std in strong-field columns at μ = 1: column HSE +19.3 / 42.5 / 37.9 km, MHS +4.7 / 28.1 /
   27.7 km; quiet −0.6 / 19.9 / 19.9 and −0.8 / 22.0 / 22.0 km. μ = 0.707: strong rms 58.9 → 30.7, μ = 0.5: 59.2 → 47.3 km.

## Appendix A: known equilibria (`control/`)

The verification of Appendix A (design/tau/SOLVER_TIME_DESIGN.md §6.12, first run 29 Oct in `out/control/`) rerun on
6482ce2 in `out/control_2026-11-26/`: the 24 Grad–Shafranov, field-free and rotated equilibria regenerated
(`gen_jobs.txt`, `gen1.sh`: scripts/viewing/make_mhs_control.jl) and the 59 solves of the paper's tracks with their
original options (`run_jobs.txt`, `run1.sh`: measure_steps.jl, 1 rank × 16 threads, 6 at a time on hyades14; `all.sh`):
the refinement sweep (7 grids × μ 1, 0.3 × col / bt / prod), bt with production defaults (btprod), field-free (ff_*)
and rotated (rot_*, with btpert). `control_summary.txt` (scripts/viewing/control_summary.py) and `control_refine.txt`
(control_refine.py, generator dz 250 → 125 → 62.5 m).

Result: the generator audits (force balance, ∇·B, EOS inversion) are unchanged, and every solve ends in the same state as
on 29 Oct: Φ/Φ₀, the z(τ=1) error, the mean offset, the depression contrast and ΔlnP by band agree to the printed digits
(bt z1 2.68 → 0.13 km at μ 1, 0.79 → 0.03 km at μ 0.3; ΔlnP [0, 1.5) 0.019 → 0.0004, 0.022 → 0.001; col offset −51 /
−120 km, ΔlnP [−4, −2) 0.05–0.06). The step counts of the prod and btprod tracks are identical (prod 5 at μ 1, 6–11 at
μ 0.3 with 25 = max_steps on 256/0.1 and 256/0.05; btprod 4 and 8); those of the col/bt reference tracks (stop = phi,
quoted nowhere) differ by a few. Rotated: z1 0.7 / 0.1 km; the perturbed starts (≤ 27 / 32 km) end within 4 / 2 m of
the unperturbed solution. Field-free: the same trajectory (Φ/Φ₀ 9e-19 at step 2); the stop at the round-off floor is now
reported as converged (was no_descent). Appendix A needs no change.

## Inputs (`inputs/`)

The five inputs of `IO/tau252` rebuilt with the current builders (`build.sh` on hyades6, out/inputs_rebuild_2026-11-26/)
are bit-identical to those of the runs (the new truth files add `truth/lnne`); MULTI3D − own τ at μ 1: median −2.94 km,
rms 1.12 km, as quoted in Sect. 3.

## Allocation test and full rerun (27 Nov, `rerun_2026-11-27/`, outputs in `out/paper_rerun_2026-11-27/`)

The intermittent failures of "allocations per warmed-up solve" (test_embedded.jl) were not caused by the earlier testsets
(`out/alloc_bisect_2026-11-27/`): with 4 threads about half the sessions measured column_hse_z at 45 or column_hse_ltau at
149 volumes (budgets 2.5, 6.8), at 1 thread never (10 runs). Profile.Allocs puts the excess in `hse_tau!` (and
`hse_column!`): the `rhs` closure and its `(Float64, Float64)` results boxed on every call (~5.5×10⁵ allocations per solve).
`code_warntype` of the same signature is clean, so it is the code compiled when 4 threads call the kernel for the first time
together (`@threads :static`), kept for the session. `precompile` on the calling thread before the threaded loop
(`PoissonTau.hse_columns!`, `Embedded.column_z!`, `ColumnHSE.column_hse`) removed it in every run (10/10 at 4 threads, and
at 1, 8, 16). mhs_poisson_z varies by ~30 % between multi-threaded runs (scheduling; 648 at 1 thread every time): budget
refitted on the largest of repeated runs, (900 + 110 n) × 1.5.

Full suite (`test/runtests.jl`, hyades6, 4 threads, 57 min): exit 0, no failures (embedded 103/103, MPI ranks 11/11;
`tests_summary.txt`). Every experiment of the paper rerun with that code (`go_h14.sh`: hyades14, 8 ranks × 8 threads as on
26 Nov; `go_h6.sh`: inputs; `analyse.sh`, `compare.py` → `compare.txt`): the 13 Table 1 outputs, the 12 perturbed runs,
the 17 force diagnostics, the two weighted runs and the 5 ∇·B diagnostics are bitwise identical to the 26 Nov files with
the same step counts; cut −5 is rejected as `collapsed` (was `folded`); the 5 rebuilt inputs and truths are bitwise
identical to IO/tau252 (MULTI3D − own τ −2.94 / 1.12 km); the 59 Appendix A step tables are identical apart from the
timing columns. metrics.txt, perturbed_metrics, perturbation_response, depression_sensitivity, alignment_depth, the step
history, mask_errors and div_summary agree with 26 Nov except for wall times (Table 1: within 4 s, column HSE μ = 1
59 → 55 s); the weighted runs took 337 / 291 s at 8 threads (465 / 403 s at 6 on hyades6). The paper needs no change.

## Second-round review: experiments 4 and 5a (`review2_exp45/`, runs in `out/review2_exp45_2026-11-27/`)

New diagnostic options of the τ/mass Poisson solve (off by default, not in the config hash unless set):
`poisson.lnp_bound` = M projects every trial onto |ln P − ln P_start| ≤ M on the solved levels (the line search still
needs a decrease of Φ, so the stop check, which ignores the box, reports not_stationary at an active bound);
`poisson.cut_dlnp` adds a constant to the start ln P on the cut level and below (the fixed cut pressure × e^cut_dlnp).
hyades14, 8 ranks × 8 threads; `metrics_exp.py` (metrics.py with these cases) → `metrics.txt`.

4. Bounded pressure. Cut −4, M = 2: the bound is active in 15 columns (13 below 200 G), where the converged solution
   raises ln P by 2.1–4.8 at log τ −3.9 / −3.3 while the reference is within 1.15 of the start; bounded, z1 rms 22.6 km,
   dep −71.3 km, strong rms 28.1 km, z1 changes by 0.26 km rms (max 25 km). Cut −5: M = 2 valid (no collapse), z1 rms
   48.3 km, dep −135.9 km, strong rms 147 km; M = 5: 35.9 km, −82.2 km. Cut −6: M = 2 / 5: z1 rms 226.8 / 242.3 km
   (unbounded 260.2), dep −344.5 / −484.3 km; cut-height error ≈ 297 km rms and cut-to-τ=1 thickness error ≈ 317 km rms
   for M = 2 (unbounded 304 / 314 km; 2719 columns with |Δln P| > 2). No cut, M = 2: 834.2 km (unbounded 836.9). The
   extreme pressures are a symptom: the geometric failure persists with every ln P within a factor 7.4 of hydrostatic.
5a. Cut pressure (start ln P at the cut − truth: mean −0.044, rms 0.124, p1/p99 −0.45/+0.20). × e^−0.3 / e^+0.3:
   converged in 20 / 16 steps, z1 rms 23.0 / 22.5 km, dep −68.6 / −73.1 km (89 / 95 %), σ_lnP 0.106 / 0.087;
   × 1/2 / 2: 42 steps stalled (undecided) / 15 converged, 23.7 / 22.9 km, −66.3 / −73.5 km (86 / 96 %),
   σ_lnP 0.166 / 0.170; strong-field rms 27.7–28.7 km (28.1 at × 1).
5b (column mass from another alignment) not run: the start can only be aligned at the bottom of the axis.
