# Known limitations

## Physics

* **A fixed field is not in equilibrium.** The `mhs-poisson` modes keep B as given. An inverted or simulated field does not
  in general admit a static equilibrium, so they return the atmosphere that minimises the force imbalance, not one with
  none. The result depends on the relative weight of the horizontal and vertical residuals.
* **The cut.** Above the cut (`logtau_cut`, `logm_cut`) the layers are only hydrostatic. Moving the cut into layers where
  the field dominates (β < 1) made the solve fail on the test snapshot: the unbalanced Lorentz force drove the pressure to
  extreme values. The default −4 is an empirical choice for that field.
* **Alignment of the columns.** `column-hse-ltau` and `-logm` align columns by P + B²/2μ₀, neglecting magnetic tension.
  Heights are relative: the mean of z(τ₅₀₀ = 1) is set to zero.
* **∇·B.** Moving the τ surfaces while keeping the B values on them does not keep a discrete ∇·B = 0. Only `full-mhs-z`
  does.
* **LTE equation of state.** The default EOS is LTE (Wittmann). The NLTE option (`eos.model = "nlte"`) is experimental.

## Inputs

* On the τ and mass grids T and B are read in K and tesla **without unit conversion**.
* A column-mass axis in g cm⁻² must carry `units = "g cm-2"`; otherwise every pressure is ten times too high.
* For μ < 1, the input must be one ray per pixel on a regular footprint grid; a field of view rotated relative to the tilt,
  or one over which μ varies, must be interpolated onto such a grid first. The field may be given in the observer's frame
  (`B_los`, `B_perp`, `B_azimuth`), already disambiguated.

## Solver

* `mhs-poisson-ltau` on a 504² Bifrost cube did not meet its stopping rule within 25 steps at any μ tested; on 252² maps
  it converged in 6–37 steps with `max_steps = 100`. A run that stops at the step limit returns a valid but unconverged
  atmosphere (exit code 2).
* `mhs-poisson-z` converges slowly.
* `full-mhs-z` has not met its stopping rule in any production run, and a run on a 504² cube takes more than a day on four
  nodes.
* Results depend on the rank count, the thread count and the CPU at the level of rounding; a run stopped by its step limit
  can amplify this to tens of metres in z.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Exit code 4, `unknown config key …` | A typo in the TOML; every key is listed in [Configuration](configuration.md). |
| Exit code 4, `physics.g = "from_input" but … has no gravity_m_s2` | Set `physics.g = 274.0`. |
| `output … exists` | Set `run.overwrite = true` or choose a new output path. |
| Exit code 3, an EOS failure (a state outside the table) | T or P outside the table: check the units of the input, or rebuild the table with a wider `eos.logP_range`. |
| A depression of τ = 1 that is far too large, or failed columns in strong fields | B in gauss instead of tesla. |
| `stop_reason = max_iter` | Raise `poisson.max_steps`, or try `precond = "switch"`, `lm = "gain"`, `forcing = "ew"`. |
| Slow with many threads on one rank | Use one rank per memory domain ([Running](running.md#ranks-threads-and-memory-domains)). |
