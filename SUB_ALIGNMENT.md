# Multi-position subwoofer alignment

Run from the repository root with uv.

```sh
uv run sub_optimizer.py sub-alignment.example.json --output results/sub-part1.html
```

The example runs on the Part 1 measurements and includes the saved Multi-Sub Optimizer (MSO) configuration as a benchmark. Each run writes a timestamped folder containing an HTML report with embedded before/after plots, a standalone PNG, JSON metrics and filter parameters, and miniDSP Flex output-PEQ files. Its `reproduce/` directory contains the original JSON, a portable copy of the JSON and all input files, the Git revision and source snapshot when needed, and the Python package versions. To replay, use the archived source or inspect the recorded Git revision, then pass `reproduce/config.json` to `sub_optimizer.py`. [Run replay instructions](README.md#reproduce-a-run)

## Measurement and scoring

Use one unsmoothed REW export in frequency, SPL and phase for each subwoofer at each seat. Keep the sweep level and relative timing intact. A common acoustic timing reference is required within each seat's set of sweeps. Each position is summed independently. There is no summation of measurements across different seats. The only level normalization in the optimizer is the explicitly modeled global gain trim. [MSO measurement procedure](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/measuring.html)

At frequency `f`, sub `s` at seat `p` contributes the measured complex pressure `M[p,s,f]` multiplied by the complete complex electrical transfer `H[s,f]`. That transfer includes the biquads, polarity, delay, and gain. Seat response is `20 log10(abs(sum_s(M[p,s,f] * H[s,f])))`. The logged SPL levels are interpolated against log frequency and the unwrapped phases are interpolated on that same grid before forming the complex pressures. The response and SPL-penalty scoring bands have independent log-spaced grids. Plot smoothing is optional and applies after coherent summation. [MSO error calculation details](https://www.andyc.diy-audio-engineering.org/mso/html/tech-topics/error-calculations.html)

- **Seat-to-seat variation (STSV)** is the seat-weighted RMS deviation around the weighted mean SPL curve over the response band. With `allow_seat_level_offsets`, subtract each seat's mean deviation before calculating RMS.
- **MLP target error** is the main listening position's RMS error against the requested flat SPL reference. The report also gives MLP shape error after removing the seat's mean level. Part 1 uses the saved 75 dB reference.
- **Combined score** is `sqrt(w * MLP_error² + (1 - w) * STSV²)`, with `w = 0.25` for Part 1. Reported seat spread also includes its 95th percentile and worst value, so narrow dips do not disappear in the average. [MSO performance metrics](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/metrics-dialog.html)

### SPL penalty

SPL penalty estimates the loss of usable output due to unequal electrical drive and acoustic cancellation for the measured subwoofer and seat locations. A common EQ or gain changes the predicted playback level but cancels out of this calculation. The target curve, crossover and absolute amplifier or excursion limits are outside this metric. [MSO penalty conditions](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/metrics-dialog.html) · [MSO natural response](https://www.andyc.diy-audio-engineering.org/mso/html/tech-topics/important-considerations-spl-opt.html)

```text
natural[p,f] = sum_s(abs(M[p,s,f]))
drive[f]     = max_s(abs(H[s,f]))
loss[p,f]    = 20 log10(natural[p,f] * drive[f] / abs(sum_s(M[p,s,f] * H[s,f])))
avg_loss[f]  = sum_p(normalized_seat_weight[p] * loss[p,f])
penalty     = sqrt(mean_f(avg_loss[f]^2))
```

The normalization compares each configuration at the same maximum drive on its strongest output at each frequency. A cut on just one sub can sacrifice usable output even if both subs are already in phase. Phase-only loss uses the sum of the filtered magnitudes in the numerator, which isolates cancellation. For example, two equally loud in-phase subs have zero penalty. A 6.02 dB cut to just one sub adds 2.50 dB of penalty and zero phase loss. A 90° phase difference at equal drive adds 3.01 dB of phase loss and total penalty. [MSO guidance for dissimilar subs](https://www.andyc.diy-audio-engineering.org/mso/html/tech-topics/important-considerations-spl-opt-2.html)

The order matters. Average the dB loss across seats at each frequency, then take RMS across the log-spaced frequency samples. Earlier runs took RMS over all seat-frequency pairs, giving isolated seat nulls more weight. The report identifies the aggregation in `spl_penalty_method`. MSO's manual leaves the full equation unpublished, so the report labels the result an estimate. Reconstructing MSO's four-sub, three-seat tutorial projects on the documented 10–200 Hz band at nominal 96 points per octave reproduced all four published SPL penalty values to the displayed precision.

| MSO tutorial | Published | Reconstructed | Previous aggregation |
| --- | ---: | ---: | ---: |
| Before optimization | 3.34 dB | 3.34 dB | 3.73 dB |
| After phase-only optimization | 1.84 dB | 1.84 dB | 2.16 dB |
| Traditional STSV optimization | 7.15 dB | 7.15 dB | 7.24 dB |
| Multi-stage optimization | 2.76 dB | 2.76 dB | 2.88 dB |

[MSO SPL example and sample projects](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/optimization-example-spl.html) · [Traditional example](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/optimization-example-trad.html) · [Multi-stage example](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/optimization-example-composite.html)

### Optimization order

1. **Minimize SPL penalty with relative delay and all-pass filters.** Keep branch magnitude at unity. A first-order all-pass filter has a configurable frequency and a second-order all-pass filter has a configurable frequency and Q. Fix one delay as the reference and allow negative relative delays. [MSO configuration wizard](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/configurations.html) · [Audio EQ Cookbook](https://www.w3.org/TR/audio-eq-cookbook/)
2. **Improve consistency under a hard SPL penalty limit.** Allow each sub's PEQs to vary, while keeping delays and all-pass settings within the configured neighborhood of the first solution. Reject configurations above the phase-stage penalty plus the allowed increase. Jointly minimize seat variation and MLP target error, with a shared gain fit analytically for each candidate. Keep shared PEQs flat in this stage. Enforce both individual PEQ gains and optional limits on each bank's combined response, so multiple filters cannot stack unchecked. [MSO multi-stage constraints and filter limits](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/optim_options.html)
3. **Flatten the main seat with shared PEQ.** Hold all per-sub settings fixed and fit the shared PEQ bank and gain. Both sub outputs receive the same shared transfer function, preserving STSV and SPL penalty. The shared target here is flat. Later mains/sub integration and music/movie voicing can add their own filters. [MSO optimization stages](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/index.html)

Each stage uses seeded differential evolution followed by bounded local refinement. The report logs iteration and evaluation counts. It scores the Flex settings with a common delay offset to make all delays nonnegative, 0.01 ms delay increments and 0.1 dB shared trim increments. The tool rechecks the SPL cap after converting to those settings. The search is numerical and can yield a different trade-off with a different seed, filter allotment, or penalty allowance. [MSO penalty trade-off example](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/multi-config-optimization.html) · [Flex channel controls](https://docs.minidsp.com/product-manuals/flex/signal-flow/output-channels.html)

## Configuration and export

Use the example JSON as a template. `subwoofers` maps names to physical Flex output numbers, relative delay bounds, fixed polarity, a list of all-pass orders, and an output PEQ count. A `[0, 0]` delay anchors the relative timing. An empty all-pass list or zero PEQ count disables that bank. Configure the `measurement_sets` by seat, with a positive weight for each seat and a `file` for every subwoofer. Paths are relative to the JSON, and inputs are copied into the run archive.

The `optimization` block specifies the MLP, flat reference SPL, independent frequency bands, scoring weights, stage budgets, frequency/Q/gain limits, and permitted stage-2 movements. Optional `combined_gain_db` bounds apply to the response of each cascaded PEQ bank over its configured center-frequency range. The `comparison` block supplies a saved shared bank and, for each sub, its bank file, gain, delay and polarity. The bank must use the design sample rate. `report.additional_range_hz` adds a separately scored band. `report.smoothing_octaves` only changes the plots.

The Flex export puts the shared filters and each sub's individual filters in that subwoofer's **output PEQ** bank, with identity entries through slot 10. Apply the report's gains, delays and invert settings to those same outputs. These values replace the Part 1 MSO sub settings for a comparison using the same raw measurements. To use either solution in the 2.1 crossover design, take a new sweep of both subs playing together with their chosen Part 1 setup engaged and apply the later common subwoofer gain and delay equally to both outputs. [Flex biquad import](https://docs.minidsp.com/product-manuals/flex/dsp-reference/peq.html) · [MSO gain and delay export](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/filter_report.html)

## Part 1 benchmark

- Sweeps came from `miniDSP/3.0/Part 1/MSO Input Measurments`. The headers identify a right-channel acoustic timing reference, −10 dBFS sweeps and no smoothing. Measured coverage is 20.141602–299.926758 Hz.
- The reference came from `MSO Output Coeff`. Its two merged output files match the shared four-section bank followed by each sub's five individual sections. Each individual bank contains four PEQs and a first-order all-pass filter. The saved screenshots show −5.77 dB common gain and 13.68 ms on Sub R. The saved MSO project gives 75 dB, P1 and a 20.15–200 Hz range. Evaluating the coefficients at 96 kHz gives first-order all-pass frequencies of 56.81 and 16.97 Hz, which match the saved project values.
- The example uses the same nine sections per output and both saved sweeps. It sets equal seat weights, an allowed proxy increase of 1 dB and stage-2 movement limits in JSON. The 25–120 Hz report band focuses the comparison on the subwoofer passband and crossover vicinity. The comparison uses the same coherent summing and metrics on both sets of filters. It predicts the two measured positions and leaves in-room validation to a separate sweep. REW windowing can affect the lowest frequencies, especially below 25 Hz. [MSO notes on verifying predictions](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/faq.html)
