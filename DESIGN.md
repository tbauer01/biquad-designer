# Measured 2.1 crossover design

Fit one acoustic crossover for the left main, right main, and previously corrected mono subwoofer system. The result is a set of electrical filters and level/delay adjustments for the Flex. The optimizer evaluates two playback cases at each seat, left + sub and right + sub. It fits the crossover and alignment first, makes small main-speaker PEQ cuts with the crossover in place, and fits the shared input house curve last.

The optimizer minimizes one numerical system-error score throughout the run. The numerical constants below are proposed starting defaults for this project. The published references supply the acoustic methods. The JSON supplies the available blocks and applicable limits.

## 1. Measurement and DSP model

Load Hz, dB SPL, and phase degrees from the three individual REW exports in each measurement set. Use their common timing reference and preserve the recorded level differences. Unwrap phase on each original grid before interpolating phase and dB SPL separately against log frequency. This handles the ±180° wrap without interpolating a false phase excursion. Validate strictly ascending frequency and finite values. Use only the common measured coverage of the three branches for a pair fit. Sample each scoring band from its lower edge at 48 points per octave, stopping at the last point within the band. Use the same grid for every candidate and every reported baseline in that band. [REW alignment tool](https://www.roomeqwizard.com/help/help_en-GB/html/graph_allspl.html#alignment-tool) · [MSO measurement guidance](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/measuring.html)

For each branch and frequency, compute the acoustic response with all trial DSP settings applied:

```text
M(f) = 10^(measured_SPL(f)/20) · exp(j·measured_phase_rad(f))
B(f) = M(f) · ∏ Hsection(f) · polarity · 10^(gain_dB/20) · exp(−j·2π·f·delay_s)
Zleft(f)  = Bleft(f)  + Bsub(f)
Zright(f) = Bright(f) + Bsub(f)
SPL(f) = 20·log10(|Z(f)|)
```

Use the measured mono sub at the swept level for each single-input case. Express trims as changes relative to the sweep setup. Apply the shared input house filter to each pair sum. This is equivalent to multiplying both branches before adding them. It changes pair magnitude and common phase, while the main-to-sub phase difference and cancellation loss are invariant. For several seats, form a separate sum within each measurement set and aggregate the resulting scores across seats. [MSO complex summation](https://www.andyc.diy-audio-engineering.org/mso/html/tech-topics/error-calculations.html) · [Flex signal flow](https://docs.minidsp.com/product-manuals/flex/signal-flow/)

Represent filters as real, normalized second-order sections evaluated at the configured DSP sample rate. Generate Linkwitz–Riley of order N by cascading two Butterworth filters of order N/2 at the same prewarped cutoff. LR4 uses two sections per path. Each complete HP or LP is −6.02 dB at cutoff, and the ideal electrical pair has unity summed magnitude. The measured speaker and sub responses also contribute roll-off and phase, so score the acoustic sum and find the actual acoustic handoff. Search only the family/order combinations and polarity choices explicitly made available in the config. Use standard peaking and shelf biquad formulas for EQ. [Linkwitz crossover derivations](https://www.linkwitzlab.com/crossovers.htm) · [SciPy Butterworth SOS design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html) · [Audio EQ Cookbook](https://www.w3.org/TR/audio-eq-cookbook/)

## 2. System-error objective and pass criteria

Freeze the acoustic level `L0` as the median of both measured main SPL traces pooled over the reference band. Use that level for both mains and all acoustic trials. P1 uses a 200–350 Hz reference band, 60–80 Hz crossover band, 55–105 Hz alignment guard, and 25–390 Hz measured integration band. The electrical voicing fit uses the house curve file across 10 Hz–20 kHz and starts at unity. The 55–125 Hz verification band reports cancellation beyond the crossover target.

For each pair, let `A` be the filtered main and `B` the filtered sub at a frequency. Define:

| Quantity | Definition |
| --- | --- |
| Crossover magnitude residual `e_x(f)` | `20 log10(abs(A + B)) − L0` with the house bank bypassed. Score on the crossover band. |
| Flat acoustic residual `e_flat(f)` | `20 log10(abs(A + B)) − L0` on the broader measured band with house EQ bypassed. |
| Electrical voicing residual `e_voice(f)` | `20 log10(abs(H_house)) − max(0, curve_offset(f))` on the electrical voicing band. |
| Branch difference `d(f)` | `20 log10(abs(A) / abs(B))`, in dB. Positive means the main is louder. |
| Relative phase `φ(f)` | Principal argument of `A · conjugate(B)`, in degrees, between −180° and +180°. |
| Cancellation loss `c(f)` | `20 log10((abs(A) + abs(B)) / abs(A + B))`, in dB. Zero means the branches sum as strongly as their individual magnitudes allow. |
| Cancellation RMS | RMS of `c(f)` across the full fixed crossover band. |

For each trial compute the following, using equal weights for points within each log grid:

```text
J_pair   = sqrt(RMS(e_flat)² + RMS(e_x)² + RMS(c)² + RMS(e_voice)²)
J_system = sqrt(max(J_pair)² + max(guard_cancellation_rms)²
                + guard_stereo_rms² + max(guard_trough)²) + 0.15 · max(balance_gap)
```

`J_system` is the minimized scalar. Over the guard band, cancellation RMS covers each main-plus-sub pair and the coherent sum of `L + R` with `2 × sub`. Stereo RMS compares the coherent sum with the flat stereo reference. The trough term uses the worst one-twelfth-octave average deficit of the three responses. On the narrow crossover band, the balance term uses the larger of the two pairs' closest main/sub level gaps. This gives the optimizer a continuous preference for level matching. The electrical voicing term is constant during acoustic design, and the acoustic terms are constant during voicing. Report acoustic error against `L0 + max(0, curve_offset(f))` separately. Clamp magnitudes only to a documented numerical floor and report exact nulls. [MSO RMS response error](https://www.andyc.diy-audio-engineering.org/mso/html/tech-topics/error-calculations.html) · [Linkwitz on acoustic summation](https://www.linkwitzlab.com/crossovers.htm)

Record `J_system`, all per-pair RMS components, the tested parameters, and any constraint failures for every trial. For an iterative update to an accepted design, require at least **0.01 dB** improvement in `J_system` and compliance with the applicable constraints and stage checks. Stop at the configured evaluation budget or when the stage's permitted changes yield no qualifying improvement. Keep the scored baseline and every accepted step in the result report.

**Acoustic handoff.** Find a crossing from `d ≤ 0` to `d > 0` within one-third octave of the nominal crossover. For staggered cutoffs, use the geometric mean of the main and sub electrical cutoffs for that pair. Interpolate the crossing on the log axis for reporting. Require at least one-sixth contiguous octave around the crossing in the fixed scoring band where `abs(d) ≤ 6 dB`. If several crossings qualify, use the one closest to nominal and report the others. Report phase statistics over the qualifying interval because phase is most informative where both paths contribute. Expose these bands and thresholds as optimizer settings.

**Suggested initial acceptance gates**, applied to every fitted pair independently after export rounding:

| Check | Starting pass threshold |
| --- | --- |
| Acoustic handoff | A qualifying crossing and balanced interval. |
| Summed magnitude through crossover, before house EQ | RMS error at most 3 dB. Also report the frequency and depth of the largest dip, and flag any one-twelfth-octave window averaging more than 6 dB below reference. |
| Cancellation through crossover | RMS at most 1 dB and 95th percentile at most 3 dB across the fixed band. Report peak loss and its frequency. |
| Phase through the balanced interval | Median absolute wrapped phase difference at most 60°. Report the 95th percentile and the phase at the crossing. |

Filter, slot, gain, delay, and headroom constraints are hard feasibility checks. Use the crossover gates to assess the selected fit. Report any failed handoff and its diagnostic scores. A missing handoff does not add a categorical penalty to `J_system`. During PEQ refinement preserve acoustic gates already met.

## 3. Fit in stages

### A. Crossover, gain, and delay

Start with house EQ and optional mains room-mode PEQ bypassed. Build each allowed HP/LP family and order within the per-output slot budgets. Begin with the configured crossover and zero or configured trims as the recorded baseline. For each topology evaluate the cutoff range, relative gain, and relative delay jointly. A gain estimate from the median main/sub level ratio near the nominal cutoff and a delay estimate from the relative phase slope are useful seeds. Use the allowed delay range as well because phase wrapping can produce several candidate delays. REW's estimated IR start delay is a diagnostic, while the frequency-dependent measured phase is the model input. [miniDSP 2.1 integration workflow](https://www.minidsp.com/applications/subwoofer-tuning/sub-integration-rew/#4-set-time-delay) · [REW alignment methods](https://www.roomeqwizard.com/help/help_en-GB/html/graph_allspl.html#alignment-tool)

Use bounded differential evolution for the starter Linkwitz–Riley fit. Search each distinct cutoff parameter in the JSON together with sub gain and relative delay. Separate main high-pass and sub low-pass parameters allow a staggered electrical crossover. A shared parameter links them. Use their geometric mean as the nominal frequency for evaluating the measured acoustic handoff. Rescore candidates at the Flex gain and delay steps. The house target is already scored with unity input EQ. [SciPy optimization methods](https://docs.scipy.org/doc/scipy/tutorial/optimize.html) · [Flex crossover controls](https://docs.minidsp.com/product-manuals/flex/dsp-reference/crossover.html#basic-mode)

With shared mains delay, search `delay_sub − delay_mains`. Choose the smallest feasible common added latency when converting that difference into hardware settings. Respect fixed values and individual bounds during conversion. Keep left and right delay linked whenever the corresponding block is shared. If the config exposes independent delays, report their difference for review because it affects stereo arrival time. [miniDSP guidance for checking the other channel](https://www.minidsp.com/applications/subwoofer-tuning/sub-integration-rew/#5-check-the-right-channel)

### B. Targeted main-speaker room-mode cuts

Use each main's **high-passed branch** from stage A. Smooth its magnitude in dB against log frequency with a one-twelfth-octave moving window. Estimate the local trend with a half-octave moving median of the smoothed trace. Start cuts at positive peaks at least 2 dB above that trend within the JSON's PEQ band and where the main is within 6 dB of the sub or louder. Prefer an identifiable peak over a narrow dip, edge, or roll-off. The FRD traces are finite-band steady-state data, so treat these peaks as correction candidates. Confirmation of modal decay or minimum-phase behavior requires the REW impulse or decay data. [REW EQ limits](https://www.roomeqwizard.com/help/help_en-GB/html/eqwindow.html) · [REW minimum-phase analysis](https://www.roomeqwizard.com/help/help_en-GB/html/minimumphase.html)

Fit cuts greedily up to the JSON budget, using each block's channel list for its fit. For a shared bank, use the same filter parameters on every assigned main and evaluate each affected pair. The optional `focus_range_hz` prioritizes a band for the first cut, such as P1's 85–105 Hz hump. Try bounded gains and Q values at detected peaks. For each acoustically relevant cut, seed a local sub gain and delay search from the cut's magnitude and phase at the current handoffs. Accept a cut only if it improves `J_system` by at least 0.01 dB, improves the worst assigned main's RMS positive peak excess by at least 0.25 dB within a one-third-octave window around the peak, and preserves or improves that local error for every assigned main. Preserve qualifying handoffs and acoustic gates already met. Limit each pair's cumulative regression in either crossover RMS term to 0.25 dB from stage A. A pair with an unresolved handoff can still benefit from a cut that meets these checks.

With the accepted crossover and main PEQ filters fixed, search the full configured trim and relative delay bounds once more. Keep the new trims if they preserve qualifying handoffs and gates and improve `J_system` by at least 0.01 dB. Record the scores before and after this search, then freeze the acoustic design for house EQ.

### C. Shared input house curve

Fit identical EQ on both stereo inputs, starting from a flat 0 dB electrical response. Interpolate the requested offsets against log frequency and treat zero and negative offsets as unity targets. Fit across the configured electrical band using the curve file. The measured P1 limits apply to the acoustic analysis. [REW house-curve format](https://www.roomeqwizard.com/help/help_en-GB/html/housecurve.html)

Allow positive-gain peaking filters and monotonic shelves only. Try adding one section at a time, then jointly refit the frequencies, shapes, and gains of all sections in the house bank with bounded SLSQP. Each accepted addition must reduce electrical RMS by at least 0.01 dB. Check the cascade floor and boost ceiling from DC through Nyquist. Apply `neutral_max_boost_db` where the target is unity. The P1 base curve allows up to 6 dB of total boost and 0.5 dB where the target is unity. Its low-frequency taper leaves room for separate music and movie voicing. [Audio EQ Cookbook](https://www.w3.org/TR/audio-eq-cookbook/) · [SciPy SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html) · [REW boost controls](https://www.roomeqwizard.com/help/help_en-GB/html/eqwindow.html)

Recalculate the final pair responses from all stages. Verify the predicted cancellation and relative phase are identical before and after the shared house EQ to numerical tolerance. Report final target error through the crossover and across the full fitted span. A targeted bass rise legitimately changes the final response relative to the flat reference used during the crossover search.

Check the flat acoustic response with the final crossover, trims, and main PEQ in place before adding house EQ. Flag each contiguous region whose one-twelfth-octave power average exceeds `crossover_fit.pre_voicing_peak_limit_db` above flat. Report the frequency and level of its largest peak for left + sub, right + sub, and coherent stereo from the low end of the fit through the alignment guard. The P1 example uses a 3 dB reporting threshold.

## 4. Verification and deliverables

Produce miniDSP-compatible input PEQ files and complete eight-section crossover blocks, plus a channel-by-channel record of levels and delays relative to the sweep. Make the report reproducible with the config, input file identifiers, frequency grids, fitted values, candidate counts, active bounds, and the score history. Save machine-readable frequency rows for each pair with branch SPL, summed SPL, target, relative phase, and cancellation loss. Include traces and tables for the baseline, after crossover alignment, after mains cuts, and after house EQ. For each state show the same `J_system`, its components, the score change from baseline, 95th-percentile absolute error, worst dip, and the handoff metrics. Recompute `J_system` from the exported settings with the same references and grids.

| Verification | Required check |
| --- | --- |
| Evaluation math | Ideal LR4 with equal flat branches sums flat. Equal in-phase branches add 6.02 dB over either branch. Quadrature loses 3.01 dB versus the ideal coherent sum. An inverted equal pair registers a null. A synthetic known delay and gain imbalance can be recovered inside the declared search bounds. |
| Config and regression | Shared blocks produce identical coefficients across their assigned channels and consume sections on each physical channel. Fixed and disabled blocks act as specified. Preserve P1 results as a regression fixture when the optimizer exists. |
| Export round trip | Deserialize the generated text, undo the miniDSP feedback sign convention, check pole radii inside unity, and recompute acoustic and electrical metrics. Apply the Device Console gain and delay entry steps of 0.1 dB and 0.01 ms when validating a standard Flex export, and report any bound or gate that changes after rounding. The serialized floating-point text response should agree with the design within 0.05 dB and 1° where both responses are above the numerical floor. Check quantized DSP response on-device where possible. |
| Headroom | Report peak electrical boost per input bank, cascade, and modeled output. Use the configured matrix gains if available for an in-phase stereo worst-case output bound. Report actual required attenuation only when the routing and input level assumptions are known. |
| In-room check | With the same reference and position, measure left + sub and right + sub independently using one input at a time. Overlay the exported-setting prediction with the measured pair response in REW. Flag more than 2 dB measured-versus-predicted RMS over the overlap band or more than 20° RMS wrapped phase error over its balanced interval. Compare against a repeat sweep to gauge measurement variability. If results diverge, sweep each filtered branch separately to check the timing reference, channel routing, trims, and loaded coefficients. |

[miniDSP coefficient convention](https://www.minidsp.com/applications/advanced-tools/advanced-biquad-programming/) · [Flex output controls](https://docs.minidsp.com/product-manuals/flex/signal-flow/output-channels.html) · [MSO verification workflow](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/verifying-predictions-by-meas.html)

### Before-and-after acoustic plot

Plot the left main, right main, and sub as three isolated before-and-after traces, followed by the coherent stereo sum. The stereo panel includes the raw sum, the final result, the crossover-only baseline, and the house target. The raw sum includes the uncrossed sub. The crossover-only baseline holds the final cutoffs, gains, and delays with input and main PEQ bypassed. For equal, in-phase inputs at sweep level, stereo is `Zleft + Zright`, with both sub contributions included. Its target is 6.02 dB above the single-input acoustic target, corresponding to two equal in-phase paths. The report compares each isolated main with its original sweep above 200 Hz and reports both main-plus-sub cancellation checks.

Report the electrical error floor from the boost ceiling as the RMS of the part of the requested boost above the ceiling. Also compare the final coherent trace against a hypothetical exact electrical house curve with the acoustic alignment held fixed. The remaining error in that comparison comes from the acoustic response entering the voicing stage.

Follow REW's `"None"` and fractional-octave display labels in `plot.smoothing`, defaulting to `"1/48"` in the starter JSON. On a dense logarithmic grid, smooth the linear magnitude of each already-summed response with a Gaussian whose half-maximum width is the chosen octave fraction. Take `20 log10` afterward. Use the same settings on both traces. The plot implementation uses direct Gaussian convolution, while REW uses recursive approximations. Keep summed phase, cancellation, and every system-score component unsmoothed. The separate electrical-filter JPEG shows the cascaded response and the individual active sections for each bank. [REW Gaussian smoothing](https://www.roomeqwizard.com/help/help_en-GB/html/graph.html) · [REW trace arithmetic](https://www.roomeqwizard.com/help/help_en-GB/html/graph_allspl.html)

The starter JSON permits sub gain from −24 to +12 dB and independent cutoff searches from 60 to 80 Hz, with a fixed 0 dB main gain reference. The standard Flex's output gain control permits −72 to +12 dB. The example allows up to 8 dB of cut per main correction section and up to 6 dB of total boost from the house bank. Evaluate the realized gain and boost against the sweep baseline and available headroom before applying settings. [Flex output gain](https://docs.minidsp.com/product-manuals/flex/signal-flow/output-channels.html#gain-adjustment) · [Flex Basic PEQ gain](https://docs.minidsp.com/product-manuals/flex/dsp-reference/peq.html#gain)

## 5. P1 system-score sanity check

This historical coarse check used the original cutoff band, sub trim bounds, and acoustic house-target scoring. The later 60–70 Hz and 60–80 Hz fits use the alignment guard and the boost-only electrical voicing score. Compare scores only under the same objective and bands.

An exploratory calculation on the bundled sweeps used 57 log-spaced points over the 55–125 Hz crossover band and 191 over the 25–390 Hz house band. Both references were 62.72 dB SPL because the supplied curve is flat over the 200–350 Hz reference band. The grid covered 65–100 Hz in 5 Hz steps, −6 to +6 dB sub trim in 1 dB steps, and −30 to +30 ms relative sub delay in 0.5 ms steps, with both PEQ stages bypassed. Of the 12,584 trials, 5,929 had a valid handoff on both pairs. The lowest system error among those trials used 95 Hz LR4, −6 dB sub gain, and 0.5 ms added to both mains with zero delay on the sub.

| Candidate | House RMS L / R | Crossover SPL RMS L / R | Cancellation RMS L / R | System error |
| --- | --- | --- | --- | --- |
| 80 Hz LR4, zero trims | 4.89 / 4.36 dB | 9.31 / 9.66 dB | 3.68 / 3.88 dB | **11.29 dB** |
| Lowest-scoring handoff-valid grid point | 5.32 / 4.57 dB | 6.73 / 6.83 dB | 3.44 / 3.59 dB | **9.25 dB** |

System error fell by 2.04 dB as crossover magnitude and cancellation improved, while the house error rose with the input EQ still bypassed. The candidate misses both crossover acoustic gates and reaches the allowed maximum sub cut. Peak cancellation reaches 11.57 dB on the right pair. Use P1 to regression-test the system score, active-bound reporting, and failed-gate reporting. These figures describe a coarse model prediction. Local refinement, PEQ fitting, and post-installation sweeps belong to the later evaluation stages.
