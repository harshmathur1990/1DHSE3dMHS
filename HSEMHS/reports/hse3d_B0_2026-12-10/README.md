# MHS with B = 0: three-dimensional hydrostatic equilibrium (10 Dec 2026)

With B = 0 the τ/mass Poisson solve keeps its horizontal coupling but has no Lorentz force: it is the three-dimensional
hydrostatic equilibrium of Meissner, Pastor Yabar & de la Cruz Rodríguez (2026, A&A 715, A241). No code change: the
inputs of `IO/tau252` copied with B_x = B_y = B_z = 0 (`make_b0.py` → `IO/tau252_B0`), and every MHS run of
`../paper_252_2026-11-26` repeated with its own options (cut log τ = −4, log10 m = −0.5; `configs/`, made from the
paper's by changing input and output only). hyades14, 8 ranks × 8 threads, Julia 1.12.3, branch paper-runs-2026-11-26
at d33e84b (`go.sh`, `go.log`); outputs in `out/hse3d_B0_2026-12-10/`. Column HSE, truths and masks are the paper's
(real field; `analyse.sh` → `metrics.txt`, `perturbed_metrics.txt`, `perturbation_response.txt`,
`depression_sensitivity.txt`, `mask_errors.txt`; `quick.py` puts each B = 0 run next to the paper's run with B).

Note that with B = 0 the start is aligned on the gas pressure instead of P + B²/2μ0.

## Result

Every run converged (qualified stop) in 4–13 steps. The depression of τ500 = 1 (strong − quiet, 500 G) is lost:

| case | B = 0 | MHS with B (paper) | column HSE | truth |
|---|---|---|---|---|
| μ = 1 own τ | −0.4 km (0 %) | −71.2 (93 %) | −56.8 (74 %) | −76.7 |
| μ = 1 MULTI3D τ | −0.1 (0 %) | −71 (92 %) | −60.1 (78 %) | −76.8 |
| μ = 0.707 inclined | −6.8 (12 %) | −53.4 (91 %) | −31.9 (54 %) | −58.7 |
| μ = 0.5 inclined | −7.7 (16 %) | −50.6 (103 %) | −15.4 (31 %) | −49.3 |
| μ = 0.5 plane-parallel | −2.7 (5 %) | +5 | | −49.3 |
| column mass | −5.4 (7 %) | −73 (95 %) | −64.6 (84 %) | −76.7 |
| μ = 1, horizontal weight × 0.1 / × 10 | strong rms 101.6 / 110.5 km | 110 / 82 % | | |
| μ = 1, cut pressure × e^∓0.3, × 1/2, 2 | −3, 3, −7, 5 % | 89, 95, 86, 96 % | | |
| μ = 1, small / large input errors | +0.2 ± 1.2 / −1.1 ± 1.4 km | 94 / 90 % | 74 / 77 % | |

Thresholds 300 / 500 / 1000 G at μ = 1: 9 / 0 / −11 % (bootstrap 16–84 % at 500 G: −1 to 2 %). z(τ = 1) at μ = 1:
rms 24.9 km, corr 0.62 (with B 22.6, 0.69; column HSE 20.7, 0.74); strong-field columns bias +74.6, rms 106.3 km (with
B +4.7, 28.1; column HSE +19.3, 42.5); quiet rms 21.9 km (22.0, 19.9). The surface of the magnetic columns is raised to
the quiet level: without the Lorentz force the horizontal balance drives the gas pressure at constant height towards
uniform, which removes the evacuation. The overall rms, dominated by the quiet columns, hides this (μ = 0.5: 20.6 km
against 28.2 km with B). Response to the input errors (rms z1 pert − unpert): 4.5 / 11.5 km (with B 5.2 / 14.0, column
HSE 11.4 / 29.4).

Cartesian force imbalance, median over log τ −3…0 (`diag_*`), all / strong-field columns, horizontal and vertical, in ρg:
B = 0 state with B = 0, 0.015 / 0.013 and 0.018 / 0.037 (it balances its own problem); the same state with the real
field, 0.017 / 0.014 and 0.93 / 0.12; MHS with B 0.018 / 0.014 and 0.14 / 0.09; column HSE 0.072 / 0.001 and 0.74 / 0.12;
Bifrost 0.058 / 0.058 and 0.20 / 0.11.

Paper (Sect. 4.1, one sentence): with B = 0, the three-dimensional hydrostatic equilibrium of Meissner et al. (2026),
the depression vanished (−0.4 km).
