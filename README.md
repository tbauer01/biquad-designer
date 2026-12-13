# Biquad Designer

Design a measured 2.1 crossover and export miniDSP Flex biquads. Treat the already-corrected subwoofer system as one measured mono .1 channel. Use the stereo input PEQ for the house curve, a JSON-defined PEQ budget for minor main-speaker room modes, a high-pass crossover for each main, and a low-pass crossover for the sub. Fit the gain and delay allowed by the configuration to integrate each main with the sub.

The [design document](DESIGN.md) specifies the numerical system-error objective, how each optimization stage reduces it, acceptance gates, and the P1 grid check.

## Quickstart

From a checkout with Python and [uv](https://docs.astral.sh/uv/) available:

```sh
uv run --locked biquad-designer design-system system.example.json
```

Open the HTML path printed by the command. The demo uses the bundled REW sweeps and writes a timestamped run under `results/`. It includes the complete Flex kit, individual sub and stereo playback plots, an electrical filter plot, the intermediate sub-alignment report, and a replay folder. A fit can still fall below one or more crossover gates. The report shows which checks passed and explains the settings to enter.

| Command | Config | Use it for |
| --- | --- | --- |
| `align-subs` | [sub-alignment.example.json](sub-alignment.example.json) | Align the subs across listening positions and export their output PEQs, trims, and delays. |
| `design-crossover` | [config.example.json](config.example.json) | Integrate the mains with one measured, already-aligned mono sub system. |
| `design-system` | [system.example.json](system.example.json) | Compare sub alignments, crossover slopes and optional shared all-pass sections, and export one complete Flex kit. |

Each command accepts `--output results/my-run.html`. To install the CLI from this checkout, use `uv tool install .`. The optimizers are also callable from Python for internal use.

### Complete system inputs and outputs

- The system config combines a sub-alignment config and a crossover config. Give the sub optimizer at least two seats and one sweep per sub at each seat. Give the crossover stage one seat with both mains and both individual sub sweeps. The Flex layout for this workflow is two mains and two subs on four distinct outputs.
- Use `system.sweep_reference: "common"` when the mains and raw sub sweeps at the crossover seat share a timing and gain reference. The individual sweeps should be taken with the Flex PEQ and crossovers bypassed and its output trims, delays and polarity neutral. For separately measured stages, `"comparison"` uses a combined sub sweep taken on the same basis as the mains, plus the exact filters, gains, delays and polarities used for that combined sweep. The demo uses this mode to reconcile its archived measurements. The report shows the residual level and phase error of the comparison.
- `sub_candidates` can vary the seed and per-sub all-pass orders. `crossover_order_pairs` lists independent Linkwitz–Riley mains/high-pass and subs/low-pass orders. Use `sub_crossover_all_pass` to include optional fixed second-order all-pass candidates. Crossover gates are evaluated for left-only and right-only playback, with a centered response reported separately. A main PEQ must also improve the response of every affected channel at a fixed crossover alignment and preserve the channel's response above the crossover guard.
- `max_boost_decay_20db_ms` limits the estimated time for an individual positive sub PEQ's pole to decay by 20 dB. It defaults to 250 ms in the complete-system workflow. This estimates electrical decay, which can be checked acoustically with a verification sweep.
- For standalone runs, opt in with `optimization.max_boost_decay_20db_ms` for sub alignment or `crossover_fit.require_per_channel_peq_improvement` for the crossover. Existing standalone configs retain their scoring behavior.
- Load the system's input PEQs, output PEQs and crossover files into their named blocks. Enter its gain, delay and polarity as **absolute** settings. Both mains share the high-pass coefficients. Both subs get the same low-pass, with individual alignment in their output PEQs. The crossover-only workflow instead reports changes relative to the sweep preset. Follow the loading table in the report for the chosen workflow.

## Multi-position subwoofer alignment

```sh
uv run sub_optimizer.py sub-alignment.example.json --output results/sub-part1.html
```

The standalone subwoofer tool aligns the subs across listening positions before 2.1 crossover design. It compares coherent before/after predictions with the saved MSO Part 1 solution, and exports Flex output-PEQ banks with gain and delay settings. [Methodology, configuration and benchmark](SUB_ALIGNMENT.md)

## Inputs

- The [JSON configuration](config.example.json) contains the device profile, internal sample rate in Hz, I/O map, file paths, and optimizer settings. The standard non-Dirac stereo Flex defaults to **96 kHz**. Set 48000 explicitly for a unit configured in 48 kHz mode. The coefficient rate follows the DSP mode. Resolve paths relative to the JSON file. [Flex overview](https://docs.minidsp.com/product-manuals/flex/)
- Each measurement set references left, right, and corrected-sub REW text exports with frequency, SPL, and phase. The sweeps within a set must share a timing reference. Use the recorded SPL and phase directly, retaining the level imbalance that the optimizer needs to correct. The sweeps themselves define the baseline for gain, delay, and filter changes. [REW export format](https://www.roomeqwizard.com/help/help_en-GB/html/file.html) · [MSO measurement guidance](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/measuring.html)
- The house curve is a separate text file with two whitespace-separated columns, frequency in Hz and offset in dB. Interpolate against log frequency. The starter configuration fits the [6 dB base curve](curves/6db_base.txt) as shared electrical voicing above unity. The base leaves the deepest bass near unity, peaks at 40 Hz, and returns to unity at 200 Hz. Apply music and movie voicings separately on top of this base. [REW house curve format](https://www.roomeqwizard.com/help/help_en-GB/html/housecurve.html) · [Harman loudspeaker preference study](https://aes.org/publications/elibrary/elibrary-page/?id=17042)

The starter configuration uses the P1 [left](measurements/Left%20-%20P1.frd), [right](measurements/Right%20-%20P1.frd), and [combined-sub](measurements/Subs%20-%20P1.frd) sweeps copied from `miniDSP/3.0/Part 2`. This is the baseline before adding the 2.1 crossover. All three record a −10 dBFS sweep with the same right-channel acoustic timing reference. They cover 20.14–399.90 Hz. The measured acoustic fit covers 25–390 Hz. The electrical house voicing fit covers 10 Hz–20 kHz using the curve file.

## P1 before-and-after plot

The run's HTML fit and loading report has the output gain and delay table, linked Flex coefficient files, and both embedded plots. The acoustic plot shows before and after for the left main, right main, sub, and coherent stereo. The stereo panel sums complex pressure for equal, in-phase input drives and includes the uncrossed raw sum, the crossover-only sum, and the house target at the stereo reference level.

Set `plot.smoothing` to `"1/48"`, another REW fractional-octave label, or `"None"`. The plot fitter uses a log-frequency Gaussian on the magnitude of the finished sum. REW implements its Gaussian with recursive IIR passes, so numeric curves can differ slightly. The fit and score use unsmoothed acoustic sums regardless of this display setting. [REW smoothing convention](https://www.roomeqwizard.com/help/help_en-GB/html/graph.html) · [REW trace arithmetic](https://www.roomeqwizard.com/help/help_en-GB/html/graph_allspl.html)

Filter fitting and scoring live in [optimizer.py](optimizer.py). Both commands write an HTML report, numeric JSON, and Flex text exports. [plot_response.py](plot_response.py) also renders the two plots and embeds them in the HTML. The optimizer takes one measurement set and uses the same Linkwitz–Riley order for the shared main high-pass and the sub low-pass. Each can reference its own cutoff parameter. The scoring band and electrical cutoff bounds are configurable separately. The alignment guard scores cancellation and dips from 55 to 105 Hz in the example.

```sh
uv run --python 3.12 optimizer.py config.example.json results/p1-fit.json
uv run --python 3.12 plot_response.py config.example.json results/p1.png
```

The output argument sets the parent directory and filename. Each invocation creates a unique folder inside that parent, named with its UTC start time, and prints the actual output path. The report, plots, Flex biquads and reproduction files are all inside that folder.

Use **Load Biquads File** in input PEQ for the two input files. Paste each output file into its crossover's **Advanced** text box and select **Process and Apply**. Enter output gain and delay in the channel strips using the fit report. The numeric report maps each file to its channel. [Flex PEQ import](https://docs.minidsp.com/product-manuals/flex/dsp-reference/peq.html#loading-a-biquad-file) · [Flex crossover programming](https://docs.minidsp.com/product-manuals/flex/dsp-reference/crossover.html#advanced-mode)

## Reproduce a run

In the run folder, `reproduce/run.json` records the full Git commit, source status, entry point, output name, Python version, installed package versions, and run status. `reproduce/original-config.json` is the original JSON. `reproduce/config.json` uses relative paths to the copied sweeps and house curve under `reproduce/inputs/`.

Set `archive` to the absolute path to the run's `reproduce/` directory. For a CLI run, check out the saved commit and use the saved `subcommand` with the archived config:

```sh
uv run --locked biquad-designer design-system "$archive/config.json" --output results/replay.html
```

If the manifest lists a source snapshot, use the archived Python version, requirements and source instead:

```sh
uv run --python PYTHON_VERSION --with-requirements "$archive/requirements.txt" \
  "$archive/source/biquad_cli.py" design-system "$archive/config.json" --output results/replay.html
```

From the repo, set `archive` to the absolute path to the run's `reproduce/` directory. Use the commit, Python version, and entry point from `run.json`. For example, to replay a plot run in a separate checkout:

```sh
archive=/absolute/path/to/results/run-folder/reproduce
git worktree add --detach /tmp/biquad-replay COMMIT_HASH
cd /tmp/biquad-replay
uv run --python PYTHON_VERSION --with-requirements "$archive/requirements.txt" \
  plot_response.py "$archive/config.json" results/p1.png
```

Use `optimizer.py` and a `.json` output for a numeric-only run. If the manifest lists `source_snapshot`, use the script under `"$archive/source/"` to replay the source that was actually run, including any local edits.

## Optimizer configuration

Use named blocks that list the channels they apply to. Each block owns one set of parameters. A block assigned to both mains shares those parameters while consuming slots on each output. A block assigned to one main can be fitted independently, and shared and per-channel blocks can coexist within the slot budget. The JSON defines the count and assignment of main PEQs. The input house-curve block uses the same filters on both stereo inputs and therefore also shapes the sub feed. The corrected .1 gets its low-pass and any enabled integration settings. [MSO shared filter limits](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/optim_options.html#the-main-speaker-shared-peq-limits-property-page) · [Flex signal flow](https://docs.minidsp.com/product-manuals/flex/signal-flow/)

| Setting | What it controls |
| --- | --- |
| Block enable and count | Disabled blocks have a neutral effect. An enabled PEQ bank exposes up to its configured filter count, including the option to leave a filter unused. Enabled high-pass or low-pass blocks consume the number of biquad sections required by their order. |
| Filter limits | Bounds on PEQ frequencies, Q, per-filter gain, and total bank boost or cut. Crossover blocks constrain allowed families and orders and can fix the cutoff or let the optimizer search a range. A shared cutoff parameter can tie the main high-pass and sub low-pass together. |
| Gain and delay | Each block can be disabled, enabled at a fixed value, or enabled for optimization within configured bounds. A fixed gain reference establishes relative levels. A common delay can be removed where the configured bounds and fixed values allow it. Apply output gain and delay in the Flex's dedicated controls. |
| Fit settings | Define the crossover overlap band, house-curve fit band, and how to establish its reference level. Prefer small, bounded corrections when fitting minor main-speaker room modes. |

For blocks with scalar parameters, the example uses `enabled` for whether the block applies and `optimize` for whether its value can move. A parameter with `optimize` set to false uses the supplied value. The starter JSON shows one shared bank with up to two main correction filters and one shared house-curve bank with up to ten filters per input. Its output slot assignments and optimizer bounds are starter settings. [MSO parameter controls](https://www.andyc.diy-audio-engineering.org/mso/html/tech-topics/specialized-configurations/changing_filters.html)

P1 searches 60–80 Hz independently for `main_high_pass_hz` and `sub_low_pass_hz`. Point both crossover blocks at the same parameter to link their electrical cutoffs. The main PEQ bank prioritizes the measured 85–105 Hz hump for its first cut. The optimizer checks each candidate's effect on the coherent crossover response and can retune gain and delay within their configured limits to preserve an existing handoff.

## Crossover prediction

1. Evaluate each measured response as complex pressure. Apply the trial filters, gain, and delay to those responses as changes relative to the sweep.
2. Predict **left + sub** and **right + sub** separately using coherent complex sums and the same measured mono-sub response. Use the output map to assign the resulting DSP settings to physical channels. Apply gain and delay relative to the preset used for the sweeps. [Flex routing](https://docs.minidsp.com/product-manuals/flex/signal-flow/signal-routing.html#subwoofer-integration) · [MSO complex summation](https://www.andyc.diy-audio-engineering.org/mso/html/tech-topics/error-calculations.html)
3. Fit the crossover, gain, and delay first with PEQ bypassed. Then fit bounded room-mode cuts on the high-passed mains and recheck both complex sums after each cut. With the crossover and main cuts fixed, search gain and delay once more within their configured bounds before freezing the output settings.
4. Freeze the acoustic design and fit the shared input house curve from unity using boost-only filters. Refit the house bank jointly when trying each new biquad so overlapping sections can share the configured boost allowance. Check the full input bank from DC through Nyquist, then recompute both acoustic sums with voicing applied.

## Outputs and acceptance checks

| Destination | File and capacity |
| --- | --- |
| Stereo input PEQ | Load a miniDSP biquad text file into each input in Device Console. Each input has 10 slots. State explicitly whether the export preserves trailing slots or fills them with unity filters. A short import leaves trailing slots as they were. |
| Left, right, and sub crossover | Produce one paste-ready Advanced-mode text block per output with all 8 sections, using identity filters for unused sections. Main room-correction PEQ shares the eight slots with each main's high-pass in the example. |
| Device Console settings | Report the channel map and the gain and delay adjustments relative to the measurement setup. Apply the adjustments with the channel strip controls. |
| Verification | Show the before/after magnitude, complex summed response, and main-to-sub phase difference for both pairs. Include house-curve error, crossover region error, filter usage, binding constraints, and a digital gain/headroom estimate. |

[Flex PEQ import](https://docs.minidsp.com/product-manuals/flex/dsp-reference/peq.html#loading-a-biquad-file) · [Flex crossover programming](https://docs.minidsp.com/product-manuals/flex/dsp-reference/crossover.html#advanced-mode) · [Flex output controls](https://docs.minidsp.com/product-manuals/flex/signal-flow/output-channels.html)

Validate input files, channel references, phase availability, fit-band coverage, and hardware slot and parameter limits. Check constraints and report when the available settings cannot meet the requested fit. For coefficient export, normalize to `a0 = 1`, reverse the conventional denominator signs for `a1` and `a2`, and omit the final comma. Verify pole stability and response after coefficient formatting and output gain/delay rounding. Compare the predicted pair responses with in-room verification sweeps when available. [miniDSP coefficient convention](https://www.minidsp.com/applications/advanced-tools/advanced-biquad-programming/) · [MSO prediction verification](https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/verifying-predictions-by-meas.html)

## Initial scope

Use input PEQ and output crossover slots for coefficient export, and use the channel strip controls for level and delay alignment. The starter fit uses P1, the supplied house curve, and the block constraints in the JSON. The design can validate additional measurement sets using the same left/right/sub grouping.
