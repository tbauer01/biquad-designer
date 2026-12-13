"""Write the listening-position plots, metrics, and Flex banks for a subwoofer run."""

from base64 import b64encode
from html import escape
import json

from markdown import markdown
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

from flex_export import biquad_text
from optimizer import smooth, spl, transfer

FINAL = "3. Shared EQ"
METRICS = (
    ("score_db", "Combined score"),
    ("seat_variation_rms_db", "Seat variation RMS"),
    ("mlp_target_rms_db", "MLP target RMS"),
    ("mlp_shape_rms_db", "MLP shape RMS"),
    ("spl_penalty_proxy_db", "SPL penalty (MSO estimate)"),
    ("phase_only_loss_rms_db", "Phase-only loss RMS"),
    ("seat_spread_p95_db", "95th-percentile seat spread"),
)


def safe(value):
    return escape(str(value)).replace("|", "&#124;").replace("\n", " ")


def hz_range(band):
    return f"{band[0]:g}–{band[1]:g} Hz"


def plot_responses(path, model, variants, smoothing):
    if not np.isfinite(smoothing) or not 0 <= smoothing <= 1:
        raise ValueError("Set display smoothing between 0 and 1 octave")
    shown = {name: values for name, values in variants.items()
             if name not in ("1. Phase and delay", "2. Seat consistency")}
    curves = {name: spl(model.sum_pressure(paths)) for name, paths in shown.items()}
    density = model.settings["points_per_octave"]
    low, high = model.frequency[[0, -1]]
    plot_hz = model.frequency
    if smoothing:
        count = int(np.ceil(density * np.log2(high / low)))
        plot_hz = np.geomspace(low, high, count + 1)
    palette = {"Before": "#686e7b", FINAL: "#005bba"}
    labels = {FINAL: "New optimizer"}
    fig, axes = plt.subplots(len(model.seats) + 1, 1, figsize=(10, 2.65 * (len(model.seats) + 1)),
                             sharex=True, layout="constrained")
    ticks = [20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300]
    for index, axis in enumerate(axes):
        spread = index == len(model.seats)
        axis.axvspan(*model.settings["response_range_hz"], color="#dde7f4", alpha=.3, zorder=0)
        for name, curve in curves.items():
            values = np.ptp(curve, axis=0) if spread else curve[index]
            if smoothing:
                values = np.interp(np.log(plot_hz), np.log(model.frequency), values)
                values = smooth(values, smoothing, density)
            axis.semilogx(plot_hz, values,
                          label=labels.get(name, name), color=palette.get(name, "#b15312"),
                          linewidth=2.2 if name == FINAL else 1.5)
        if not spread:
            low, high = model.settings["response_range_hz"]
            axis.plot([low, high], [model.settings["reference_level_db"]] * 2, color="#222",
                      linestyle="--", linewidth=1, label="Flat target")
            axis.set_title(f"{model.seats[index]}" + (" (main listening position)" if index == model.mlp else ""),
                           loc="left")
            axis.set_ylabel("dB SPL")
            if index == 0:
                axis.legend(loc="upper right", ncols=2)
        else:
            axis.set_title("Loudest minus quietest seat", loc="left")
            axis.set_ylabel("dB")
            axis.set_ylim(bottom=0)
        axis.grid(True, alpha=.25)
    axes[-1].set_xlabel("Frequency (Hz)")
    axes[-1].set_xticks([tick for tick in ticks if low <= tick <= high])
    axes[-1].xaxis.set_major_formatter(ScalarFormatter())
    axes[-1].set_xlim(low, high)
    fig.suptitle("Subwoofer alignment across listening positions", fontsize=15)
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def metrics_table(metrics):
    names = list(metrics)
    titles = [safe("New optimizer" if name == FINAL else name) for name in names]
    lines = ["| Metric (dB) | " + " | ".join(titles) + " |",
             "| --- | " + " | ".join(["---:"] * len(names)) + " |"]
    for key, label in METRICS:
        lines.append(f"| {label} | " + " | ".join(f"{metrics[name][key]:.2f}" for name in names) + " |")
    return lines


def write_sub_report(output, report, model, variants, *, export=True):
    plot_path = output.with_suffix(".png")
    plot_responses(plot_path, model, variants, report["smoothing_octaves"])
    flex = output.with_name(output.stem + "-flex")
    if export:
        flex.mkdir()
    report = {**report, "outputs": [entry.copy() for entry in report["outputs"]]}
    for entry in report["outputs"]:
        sections = entry.pop("sections")
        coeff_file = flex / f"output-{entry['channel']}-sub-peq.txt"
        entry["active_biquads"] = len(sections)
        if export:
            coeff_file.write_text(biquad_text(sections, 10, pad=True), encoding="ascii")
            entry["peq_file"] = coeff_file.relative_to(output.parent).as_posix()
        response = spl(transfer(sections, model.z))
        entry["merged_eq_range_db"] = [float(response.min()), float(response.max())]

    response = hz_range(report["response_range_hz"])
    spl_band = hz_range(report["spl_range_hz"])
    metrics = report["metrics"]
    lines = [
        "# Multi-position subwoofer alignment", "",
        f"Response scored over **{response}**. SPL penalty scored over **{spl_band}**. "
        f"Main seat **{safe(report['main_listening_position'])}**. Flat target **{report['target_spl_db']:g} dB SPL**.",
        "",
        f"The estimated SPL penalty is **{metrics[FINAL]['spl_penalty_proxy_db']:.2f} dB** "
        f"against a stage-2 cap of **{report['spl_penalty_cap_db']:.2f} dB**.",
        "",
        "## Before and after", "",
        f"Plot smoothing is {report['smoothing_octaves']:g} octave. Scores use unsmoothed data.",
        "",
        f'<img alt="Coherent subwoofer response at every seat and spread between seats" '
        f'src="data:image/png;base64,{b64encode(plot_path.read_bytes()).decode()}">', "",
        "## Scores", "",
        *metrics_table(metrics), "",
        "Combined score is the weighted RMS of main-seat target error and seat variation. "
        "Main-seat shape RMS removes average level. SPL penalty averages the dB loss across seats at "
        "each frequency, then takes RMS over the band. The loss measures the effect of relative output "
        "gain and acoustic cancellation. Phase-only loss measures the cancellation component.",
        "",
    ]
    if "additional_metrics" in report:
        lines.extend([f"### {hz_range(report['additional_range_hz'])} comparison", "",
                      *metrics_table(report["additional_metrics"]), ""])
    if "boost_decay" in report:
        decay = report["boost_decay"]
        lines += [f"Longest positive PEQ pole decay estimate to −20 dB: "
                  f"**{decay['longest_20db_pole_decay_ms']:.1f} ms** with a **{decay['limit_ms']:g} ms** limit.", ""]
    lines.extend([
        "## Seat levels and deepest dips", "",
        "| Configuration | Seat | Mean SPL | Deepest dip | Frequency |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for name, values in metrics.items():
        for seat, levels in values["seats"].items():
            lines.append(f"| {safe(name)} | {safe(seat)} | {levels['mean_spl_db']:.2f} dB | "
                         f"{levels['min_spl_db']:.2f} dB | {levels['min_spl_hz']:.1f} Hz |")
    lines.extend([
        "", "## Flex settings" if export else "## Sub alignment before crossover", "",
        f"Load the {report['sample_rate_hz'] / 1000:g} kHz files in the subwoofer **output PEQ** banks. "
        "Each file contains shared EQ and that output's filters, with identity sections to fill all ten slots. "
        "Set these gains, delays, and polarities relative to the raw sweeps. Add any later mains-to-sub "
        "gain and delay equally to both subwoofer outputs." if export
        else "These are intermediate sub settings. Use the complete system report for the final Flex kit.",
        "",
        "| Output | Sub | Gain | Delay | Invert | EQ range (dB) | Active sections | Coefficients |",
        "| ---: | --- | ---: | ---: | --- | ---: | ---: | --- |",
    ])
    for entry in report["outputs"]:
        low, high = entry["merged_eq_range_db"]
        link = f"[Load file]({entry['peq_file']})" if export else "—"
        lines.append(
            f"| {entry['channel']} | {safe(entry['name'])} | {entry['gain_db']:+.1f} dB | "
            f"{entry['delay_ms']:.2f} ms | {'On' if entry['polarity'] == -1 else 'Off'} | "
            f"{low:+.1f} to {high:+.1f} | {entry['active_biquads']} | {link} |"
        )
    lines.extend(["", "## Search effort", "",
                  "| Stage | Global iterations | Local iterations | Score evaluations | Constraint evaluations |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, counts in report["stages"].items():
        lines.append(f"| {name} | {counts['global_iterations']} | {counts['local_iterations']} | "
                     f"{counts['score_evaluations']} | {counts['constraint_evaluations']} |")
    run = report["run"]
    lines.extend(["", "## Reproduce", "",
                  f"Git revision <code>{run['commit']}</code>. [Run manifest]({run['manifest']}) · "
                  f"[Archived configuration]({run['config']}) · [Metrics and filter details]({output.stem}.json)"])
    html = markdown("\n".join(lines), extensions=["tables"])
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Multi-position subwoofer alignment</title><style>'
        'body{font:16px/1.55 system-ui,sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#182336}'
        'img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:.9rem}'
        'td,th{border-bottom:1px solid #cdd6e3;padding:.42rem .6rem;text-align:left}'
        'thead{background:#e9eff7}a{color:#005bba}h2{margin-top:2.3rem}</style>'
        f'<main>{html}</main></html>\n', encoding="utf-8",
    )
