"""Draw the predicted P1 before-and-after acoustic response."""
# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown", "matplotlib", "numpy", "scipy"]
# ///

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from fit_report import write_report
from flex_export import export_flex
from run_bundle import capture_run
from optimizer import (
    acoustic_comparison,
    coherent_house_target,
    coherent_stereo,
    fit,
    house_offsets,
    octaves,
    pair_sums,
    pressures,
    read_inputs,
    smooth,
    spl,
    transfer,
)

SMOOTHINGS = {"None": 0, **{f"1/{n}": 1 / n for n in (1, 2, 3, 6, 12, 24, 48)}}


def draw(model, sweeps, curve, settings, main_banks, house_bank, smoothing, output, crossover_band):
    hz = octaves(*model["coverage"], 240)
    z = np.exp(-2j * np.pi * hz / model["sample_rate"])
    display = {**model, "frequency": hz, "z": z, "pressure": pressures(sweeps, hz)}
    raw, before_eq, after = acoustic_comparison(display, settings, main_banks, house_bank)

    target = coherent_house_target(model["reference"] + house_offsets(curve, hz))

    def trace(pressure):
        return spl(smooth(abs(pressure), SMOOTHINGS[smoothing], 240))

    fig, axes = plt.subplots(4, 1, figsize=(10.2, 11.5), sharex=True)
    axes[1].sharey(axes[0])
    fig.subplots_adjust(left=.11, right=.97, top=.86, bottom=.095, hspace=.36)
    fig.text(.11, .96, "P1 acoustic response", fontsize=23, fontweight="bold", color="#152638")
    label = "No smoothing" if smoothing == "None" else f"{smoothing}-octave Gaussian display"
    fig.text(.11, .925, f"Measured-response prediction  ·  {label}", color="#4c6073", fontsize=11)
    titles = ("Left main", "Right main", "Sub", "Coherent stereo + sub")
    raw_paths = np.vstack((raw, coherent_stereo(raw)))
    final_paths = np.vstack((after, coherent_stereo(after)))
    legend = []
    for index, (ax, title) in enumerate(zip(axes, titles)):
        ax.axvspan(*crossover_band, color="#e9f1f8", lw=0)
        raw_line, = ax.plot(hz, trace(raw_paths[index]), color="#788692", lw=1.25, alpha=.84,
                           label="Before · raw path")
        final_line, = ax.plot(hz, trace(final_paths[index]), color="#007d77", lw=1.9,
                             label="After · fitted DSP")
        if index == 3:
            baseline, = ax.plot(hz, trace(coherent_stereo(before_eq)), color="#243f64",
                               lw=1.05, ls=(0, (4, 4)), label="Crossover only · stereo")
            target_line, = ax.plot(hz, target, color="#a55016", linestyle="--", lw=1.45,
                                  label="House target · stereo")
            legend = [raw_line, final_line, baseline, target_line]
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#152638", pad=8)
        ax.set(ylabel="dB SPL", xscale="log", xlim=model["coverage"])
        ax.grid(axis="y", color="#c7d3de", alpha=.6, linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=legend, frameon=False, ncol=4, fontsize=9, loc="upper left",
               bbox_to_anchor=(.103, .903))
    ticks = [25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315]
    axes[-1].xaxis.set_major_locator(FixedLocator(ticks))
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda frequency, _: f"{frequency:g}"))
    axes[-1].xaxis.set_minor_formatter(NullFormatter())
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.text(.11, .046, "Raw stereo includes the uncrossed sub. Crossover-only stereo uses final gain and delay.",
             fontsize=9, color="#4c6073")
    fig.text(.11, .025, "Stereo uses equal, in-phase inputs. Its target is 6.02 dB above the single-input target.",
             fontsize=9, color="#4c6073")
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def draw_filters(result, flex, output, sub_outputs=()):
    rate = result.model["sample_rate"]
    hp = result.settings.main_high_pass_hz
    lp = result.settings.sub_low_pass_hz
    sub_gain = result.settings.sub_gain_db
    low = min(10, hp / 8, lp / 8, result.model["coverage"][0] / 2)
    high = min(rate / 2, max(1000, hp * 8, lp * 8, result.model["coverage"][1] * 3))
    hz = np.geomspace(low, high, 1200)
    z = np.exp(-2j * np.pi * hz / rate)
    clean = "#142638"
    main_color, sub_color, right_color = "#007d77", "#a55016", "#4c67a0"
    left, right, sub = result.crossover_banks
    main_gain = result.report["main_gain_db"]
    house = transfer(result.house_bank, z)
    same_mains = np.array_equal(left, right)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
    fig.subplots_adjust(left=.08, right=.97, top=.82, bottom=.13, hspace=.38, wspace=.23)
    fig.text(.08, .95, "Designed filters and biquads", fontsize=24, fontweight="bold", color=clean)
    fig.text(.08, .912, f"miniDSP Flex  ·  {rate / 1000:g} kHz DSP  ·  "
             f"Main LR{result.model['order']} HP {hp:.3f} Hz  ·  "
             f"Sub LR{result.model['sub_order']} LP {lp:.3f} Hz",
             fontsize=12, color="#4c6073")

    full, input_peq, main_bank, sub_bank = axes.ravel()
    panels = ((full, "Full electrical paths"), (input_peq, "Shared input PEQ"),
              (main_bank, "Main output crossover biquads"), (sub_bank, "Sub output crossover biquads"))

    def section_curves(ax, sections, prefix, colors, frequency=hz, grid=z):
        plotted = set()
        for index, section in enumerate(sections):
            section_key = tuple(section)
            if section_key in plotted:
                continue
            plotted.add(section_key)
            matching = [str(i + 1) for i, other in enumerate(sections) if np.array_equal(section, other)]
            name = ("Biquad " if len(matching) == 1 else "Biquads ") + ", ".join(matching)
            ax.plot(frequency, spl(transfer([section], grid)), lw=1.35, ls="--",
                    color=colors[index % len(colors)], label=f"{prefix}{name}")

    paths = [
        (left, main_gain, main_color, "Left and right" if same_mains else "Left"),
        (right, main_gain, right_color, "Right"),
    ]
    if sub_outputs:
        for entry, color in zip(sub_outputs, (sub_color, "#8a60a3")):
            paths.append((np.vstack((sub, entry["sections"])), sub_gain + entry["gain_db"],
                          color, f"Sub {entry['channel']}"))
    else:
        paths.append((sub, sub_gain, sub_color, "Sub"))
    for index, (sections, gain, color, name) in enumerate(paths):
        if index == 1 and same_mains:
            continue
        full.plot(hz, spl(transfer(sections, z) * house) + gain, lw=2.0, color=color, label=name)
    voicing_hz = result.model["voicing_frequency"]
    voicing_z = result.model["voicing_z"]
    input_peq.plot(voicing_hz, result.model["voicing_target_db"], lw=1.2, ls=":",
                   color="#75899d", label="Requested boost")
    input_peq.plot(voicing_hz, spl(transfer(result.house_bank, voicing_z)), lw=2.2,
                   color=clean, label="Applied voicing")
    section_curves(input_peq, result.house_bank, "", (main_color, sub_color, right_color),
                   voicing_hz, voicing_z)
    main_bank.plot(hz, spl(transfer(left, z)), lw=2.2, color=clean,
                   label="Left and right cascade" if same_mains else "Left cascade")
    section_curves(main_bank, left, "" if same_mains else "L · ", (main_color, right_color))
    if not same_mains:
        main_bank.plot(hz, spl(transfer(right, z)), lw=1.7, color=sub_color, label="Right cascade")
        section_curves(main_bank, right, "R · ", (sub_color,))
    sub_bank.plot(hz, spl(transfer(sub, z)), lw=2.2, color=clean, label="Sub cascade")
    section_curves(sub_bank, sub, "", (sub_color,))

    min_hp = min(spl(transfer(left, z)).min(), spl(transfer(right, z)).min())
    max_stopband = max(-100, min(-55, float(min_hp), float(spl(transfer(sub, z)).min())))
    for ax, title in panels:
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=clean, pad=9)
        bounds = result.model["voicing_band"] if ax is input_peq else (low, high)
        ax.set(xscale="log", xlim=bounds, ylabel="Gain (dB)")
        ax.axhline(0, color="#c7d3de", lw=.8, zorder=0)
        ax.grid(axis="y", color="#c7d3de", lw=.65, alpha=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", fontsize=8.5, frameon=False)
        if ax is not input_peq:
            ax.set_ylim(max_stopband, 10)
        if ax in (full, main_bank):
            ax.axvline(hp, color=main_color, lw=.8, ls=":", alpha=.6)
        if ax in (full, sub_bank):
            ax.axvline(lp, color=sub_color, lw=.8, ls=":", alpha=.6)
    ticks = [x for x in (10, 20, 40, 60, 100, 200, 400, 1000, 2000, 5000, 10000) if low <= x <= high]
    for ax in axes.ravel():
        ax_ticks = ticks
        if ax is input_peq:
            lo, hi = result.model["voicing_band"]
            ax_ticks = [value for value in (20, 50, 100, 200, 500, 1000, 5000, 20000)
                        if lo <= value <= hi]
        if ax in axes[-1] or ax is input_peq:
            ax.set_xlabel("Frequency (Hz)")
        ax.xaxis.set_major_locator(FixedLocator(ax_ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    trims = "   ·   ".join(
        f"{role.title()} {entry.get('gain_db', entry.get('gain_adjustment_db')):+.1f} dB / "
        f"{entry.get('delay_ms', entry.get('added_delay_ms')):.2f} ms"
        for role, entry in flex["outputs"].items()
    )
    fig.text(.08, .055, trims, fontsize=10, color=clean)
    fig.text(.08, .029, "Full paths include input PEQ and output gain. Dashed curves show individual active sections.",
             fontsize=9, color="#4c6073")
    fig.savefig(output, dpi=155, facecolor="white", pil_kwargs={"quality": 94})
    plt.close(fig)


def draw_system_paths(system, output):
    result = system.crossover
    model = result.model
    frequency = system.sub_frequency
    z = np.exp(-2j * np.pi * frequency / model["sample_rate"])
    sweep_model = {**model, "frequency": frequency, "z": z, "pressure": pressures(system.sweeps, frequency)}
    _, _, fitted = acoustic_comparison(sweep_model, result.settings, result.main_banks, result.house_bank)
    raw = pressures(system.before, frequency)
    target = model["reference"] + house_offsets(system.curve, frequency)
    left, right = pair_sums(fitted)
    before_left, before_right = pair_sums(raw)
    panels = [
        ("Left input · main + subs", before_left, left, target),
        ("Right input · main + subs", before_right, right, target),
        ("Centered input · L and R in phase", coherent_stereo(raw), coherent_stereo(fitted),
         coherent_house_target(target)),
    ]
    low = result.crossover_banks[2]
    sub_filter = transfer(np.vstack((low, result.house_bank)), z)
    sub_filter *= 10 ** (result.report["sub_gain_db"] / 20)
    for index, sub in enumerate(system.sub_report["outputs"]):
        panels.append((f"Sub output {sub['channel']} · single input", system.sub_raw[index],
                       system.sub_corrected[index] * sub_filter, None))

    smoothing = system.config.get("plot", {}).get("smoothing", "None")
    if smoothing not in SMOOTHINGS:
        raise ValueError(f"plot.smoothing must be one of {', '.join(SMOOTHINGS)}")
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 11.5), sharex=True, layout="constrained")
    fig.suptitle(f"Complete predicted system at {system.seat}")
    for ax, (title, before, after, reference) in zip(axes, panels):
        ax.set(title=title, xscale="log", ylabel="dB SPL")
        ax.axvspan(*model["alignment_guard_band"], color="#e9f1f8")
        before_label = "Before" if reference is not None else "Individual raw sweep"
        ax.plot(frequency, spl(smooth(abs(before), SMOOTHINGS[smoothing], 240)),
                color="#788692", label=before_label)
        ax.plot(frequency, spl(smooth(abs(after), SMOOTHINGS[smoothing], 240)),
                color="#007d77", label="After fitted DSP")
        if reference is not None:
            ax.plot(frequency, reference, ls="--", color="#a55016", label="Target")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=.25)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def crossover_report(config, sweeps, curve, output, reproduction):
    smoothing = config.get("plot", {}).get("smoothing", "None")
    if smoothing not in SMOOTHINGS:
        raise ValueError(f"plot.smoothing must be one of {', '.join(SMOOTHINGS)}")

    result = fit(config, sweeps, curve)
    report_path = output.with_suffix(".json")
    flex = export_flex(config, result, report_path)
    draw(result.model, sweeps, curve, result.settings, result.main_banks,
         result.house_bank, smoothing, output, result.report["bands_hz"]["crossover"])
    filters_path = output.with_name(output.stem + "-filters.jpg")
    draw_filters(result, flex, filters_path)
    report = {"smoothing": smoothing, **result.report, "flex_export": flex, "reproduction": reproduction}
    write_report(report_path, report, [
        ("Predicted acoustic response · four paths", output),
        ("Electrical filters and individual biquads", filters_path),
    ])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, help="PNG plot name and parent for the timestamped run")
    args = parser.parse_args()
    with capture_run(args.config, args.output, Path(__file__).name) as (snapshot, output, reproduction):
        config, sweeps, curve = read_inputs(snapshot)
        report = crossover_report(config, sweeps, curve, output, reproduction)
    print(f"{output}: system error {report['final']['score']:.2f} dB")


if __name__ == "__main__":
    main()
