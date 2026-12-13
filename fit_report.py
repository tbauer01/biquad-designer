"""Write the numeric fit and a readable Device Console loading and error report."""

from base64 import b64encode
from html import escape
import json


def write_report(path, report, plots=()):
    from markdown import markdown

    path.write_text(json.dumps(report, indent=2) + "\n")
    flex = report["flex_export"]
    before, after = report["unfiltered"], report["final"]
    system = report.get("system")
    sub_order = system["selected"]["orders"][1] if system else report["order"]
    absolute = flex.get("settings_mode") == "absolute"
    voicing = report["voicing"]
    coherent = report["coherent_house"]
    search = report["search"]
    trough = report["coherent_trough"]
    peak_check = report.get("pre_voicing_peaks")
    reproduction = report.get("reproduction")
    alignment, mains, house = (search[key] for key in ("alignment", "main_peq", "house_peq"))
    trim_refit = search.get("trim_refit")
    band = {key: f"{low:g}–{high:g} Hz" for key, (low, high) in report["bands_hz"].items()}

    def pairs(values, unit="dB"):
        return " / ".join(f"{value:.2f} {unit}" if value is not None else "—" for value in values)

    status = "Passed" if after["passes_crossover_gates"] else "Below target"
    lines = [
        "# miniDSP Flex fit report",
        "",
        f"**Crossover result** {status}. LR{report['order']} mains high-pass at "
        f"{report['main_high_pass_hz']:.3f} Hz and LR{sub_order} sub low-pass at "
        f"{report['sub_low_pass_hz']:.3f} Hz.",
        f"Timing-referenced acoustic sums, scored at {band['crossover']} for the crossover and "
        f"{band['house']} for measured flatness. The input PEQ is fit electrically over {band['voicing']}.",
        *(["", f"**Bass peaks before house EQ flagged.** One or more responses exceed the flat "
           f"reference by more than {peak_check['limit_db_above_flat']:g} dB."]
          if peak_check and peak_check["flagged"] else []),
        "",
        "## Enter in Device Console",
        "",
        "Use the output channel strips. The table gives the final displayed values for the complete kit."
        if absolute else "Use the output channel strips. The gain values are adjustments in dB and the delay values "
        "are additions in milliseconds relative to the sweep preset. If that preset used zero trims "
        "and delays, enter these values directly.",
        "",
        "| Flex output | Total gain | Total delay | Polarity | Output PEQ | Crossover file |" if absolute
        else "| Flex output | Gain adjustment | Added delay | Crossover file |",
        "| --- | ---: | ---: | --- | --- | --- |" if absolute else "| --- | ---: | ---: | --- |",
    ]
    for role, entry in flex["outputs"].items():
        if absolute:
            lines.append(f"| **Output {entry['channel']} · {role}** | **{entry['gain_db']:+.2f} dB** | "
                         f"**{entry['delay_ms']:.2f} ms** | {'Invert' if entry['polarity'] == -1 else 'Normal'} | "
                         f"[PEQ text]({entry['peq_file']}) | [Crossover text]({entry['crossover_file']}) |")
        else:
            lines.append(f"| **Output {entry['channel']} · {role}** | **{entry['gain_adjustment_db']:+.1f} dB** | "
                         f"**{entry['added_delay_ms']:.2f} ms** | [Crossover text]({entry['crossover_file']}) |")
    lines += [
        "",
        "<!-- embedded-plots -->",
        "",
        "## Error through each stage",
        "",
        "| Stage | System score | Flat acoustic RMS L / R | Crossover magnitude RMS L / R | "
        "Cancellation RMS L / R | Electrical voicing RMS |",
        "| --- | ---: | --- | --- | --- | ---: |",
    ]
    for title, key in (("Before · no new DSP", "unfiltered"), ("Crossover and alignment", "aligned"),
                       ("After main PEQ", "after_mains_peq"), ("After trim refit", "after_trim_refit"),
                       ("After all filters", "final")):
        if key not in report:
            continue
        entry = report[key]
        lines.append(f"| {title} | {entry['score']:.2f} dB | {pairs(entry['flat_rms_db'])} | "
                     f"{pairs(entry['crossover_rms_db'])} | {pairs(entry['cancellation_rms_db'])} | "
                     f"{entry['voicing_rms_db']:.2f} dB |")

    lines += [
        "",
        f"System score improved by **{before['score'] - after['score']:.2f} dB**. "
        "Scores use unsmoothed complex sums.",
    ]
    if peak_check:
        low, high = peak_check["band_hz"]
        lines += [
            "",
            f"### Bass peaks before house EQ · {low:g}–{high:g} Hz",
            "",
            "The acoustic prediction includes the final crossover, main PEQ, gain and delay. "
            f"The table flags one-twelfth-octave power averages more than "
            f"{peak_check['limit_db_above_flat']:g} dB above the flat acoustic reference.",
            "These predictions assume the combined-sub sweep drove one Flex input.",
            "",
            "| Playback case | Frequencies and peak levels above flat |",
            "| --- | --- |",
        ]
        for role, label in (("left_plus_sub", "Left + sub"), ("right_plus_sub", "Right + sub"),
                            ("coherent_stereo", "Coherent stereo + sub")):
            peaks = peak_check["paths"][role]
            values = ", ".join(f"{peak['peak_hz']:.1f} Hz (+{peak['peak_db_above_flat']:.1f} dB)"
                               for peak in peaks)
            lines.append(f"| {label} | {values or 'Within the peak limit'} |")

    lines += [
        "",
        f"### Alignment guard · {band['alignment_guard']}",
        "",
        "The guard scores both main-plus-sub pairs and in-phase stereo.",
        *([f"Electrical search bounds are {band['main_cutoff_search']} for the shared main high-pass "
           f"and {band['sub_cutoff_search']} for the sub low-pass."]
          if "main_cutoff_search" in band and "sub_cutoff_search" in band else []),
        "",
        "| Metric | Final |",
        "| --- | --- |",
        f"| Cancellation RMS · left / right / stereo | "
        f"{pairs(after['alignment_guard']['cancellation_rms_db'])} |",
        f"| Worst one-twelfth-octave deficit · left / right / stereo | "
        f"{pairs(after['alignment_guard']['worst_local_deficit_db'])} |",
        f"| Stereo RMS from flat | {after['alignment_guard']['stereo_rms_db']:.2f} dB |",
        "",
        f"The largest coherent target deficit in the guard band is at {trough['frequency_hz']:.2f} Hz. "
        f"The final sum is {trough['final_spl_db']:.2f} dB SPL against "
        f"{trough['target_spl_db']:.2f} dB SPL target. At that point the measured main paths are "
        f"{trough['left_right_phase_deg']:.1f}° apart after DSP, and the combined mains and sub are "
        f"{trough['mains_sub_phase_deg']:.1f}° apart.",
        "",
        "## Boost-only input voicing",
        "",
        "The house bank fits the requested dB offsets against a flat electrical input. The acoustic "
        "path stays fixed during that fit. Remaining measured room-response error is reported separately.",
        "",
        f"- Applied input gain range **{voicing['minimum_gain_db']:.2f} to "
        f"{voicing['maximum_gain_db']:.2f} dB** across the DSP band. Gain at 100 Hz "
        f"**{voicing['gain_at_100_hz_db']:+.2f} dB**.",
        f"- The curve requests up to {voicing['requested_peak_db']:.2f} dB. The configured "
        f"boost ceiling is {voicing['maximum_allowed_boost_db']:.2f} dB.",
        f"- The fit uses {house['accepted_filters']} of 10 Flex PEQ slots per input. The boost ceiling "
        f"alone sets a lower bound of {voicing['ceiling_only_floor_rms_db']:.2f} dB RMS electrical error "
        f"against the achieved {after['voicing_rms_db']:.2f} dB RMS.",
        *([f"- Peak gain where the requested curve is flat at 0 dB is "
           f"{voicing['neutral_max_boost_db']:+.2f} dB."] if voicing["neutral_max_boost_db"] is not None else []),
        f"- Measured acoustic RMS against the voiced target L / R "
        f"{pairs(before['house_rms_db'])} before DSP and {pairs(after['house_rms_db'])} after all DSP.",
        "",
        "### Coherent stereo target",
        "",
        f"The target is {coherent['target_offset_db']:.2f} dB above the single-input target "
        "for equal, in-phase inputs. The left, right, and sub panels show isolated paths.",
        "",
        "| Scenario | RMS against stereo target |",
        "| --- | ---: |",
        f"| Final acoustic prediction | {coherent['final_rms_db']:.2f} dB |",
        f"| Same acoustic alignment with exact electrical house voicing | "
        f"{coherent['with_exact_voicing_rms_db']:.2f} dB |",
        f"| Theoretical floor with arbitrary stereo-target boost up to the configured ceiling | "
        f"{coherent['arbitrary_boost_floor_rms_db']:.2f} dB |",
        "",
        "The exact-voicing comparison isolates error already present before house EQ. The theoretical "
        "floor allows a separate boost at every frequency and holds the crossover and main PEQ fixed.",
        "",
        f"Acoustic handoff L / R is {pairs(after['handoff_hz'], 'Hz')}. "
        f"Median absolute phase difference in the balanced handoff is "
        f"{pairs(after['median_phase_error_deg'], '°')}. "
        "A dash means the pair had no qualifying handoff.",
        "",
        f"## Wider check · {band['verification']}",
        "",
        "| Cancellation | Before L / R | After L / R |",
        "| --- | --- | --- |",
    ]
    wider_before = report["verification"]["before"]
    wider_after = report["verification"]["after"]
    for title, key, unit in (("RMS loss", "cancellation_rms_db", "dB"),
                             ("Peak loss", "peak_cancellation_db", "dB"),
                             ("Frequency of peak loss", "peak_cancellation_hz", "Hz")):
        lines.append(f"| {title} | {pairs(wider_before[key], unit)} | {pairs(wider_after[key], unit)} |")
    if report["passband"] is not None:
        check = report["passband"]
        lo, hi = check["band_hz"]
        lines += [
            "",
            f"## Main passband · {lo:g}–{hi:.2f} Hz",
            "",
            "The crossover-only baseline uses the final cutoffs, gains, and delays with input and main "
            "PEQ bypassed. The raw sum includes the full measured sub sweep before the new low-pass.",
            "",
            "| Comparison | Left / Right |",
            "| --- | --- |",
            f"| Raw sum to final, RMS change | {pairs(check['raw_sum_rms_change_db'])} |",
            f"| Crossover-only baseline to final, RMS change | {pairs(check['eq_rms_change_db'])} |",
            f"| Crossover-only baseline to final, largest absolute change | {pairs(check['eq_max_change_db'])} |",
            f"| Main alone, original sweep to final, largest absolute change | "
            f"{pairs(check['main_only_max_change_db'])} |",
            "",
            f"The median modeled sub level across this band drops from "
            f"**{check['raw_sub_median_spl_db']:.1f} to {check['final_sub_median_spl_db']:.1f} dB SPL**.",
        ]
    if report["main_peq_focus"]:
        lines += [
            "",
            "## Main PEQ focus",
            "",
            "The comparison holds the final crossover, gain, and delay fixed. The before column "
            "bypasses main PEQ.",
            "",
            "| Main | Band | Main-only peak before → after | Pair peak before → after main PEQ → final |",
            "| --- | --- | --- | --- |",
        ]
        for row in report["main_peq_focus"]:
            lo, hi = row["band_hz"]
            lines.append(
                f"| {row['channel'].title()} | {lo:g}–{hi:g} Hz | "
                f"{row['main_peak_before_db']:.2f} → {row['main_peak_after_db']:.2f} dB SPL | "
                f"{row['pair_peak_before_db']:.2f} → {row['pair_peak_after_main_peq_db']:.2f} → "
                f"{row['pair_peak_final_db']:.2f} dB SPL |"
            )
    lines += [
        "",
        "## Search effort",
        "",
        f"- Crossover, gain, and delay. {alignment['iterations']} differential evolution generations "
        f"and {alignment['objective_evaluations']} objective evaluations. "
        f"The solver reported `{alignment['termination']}`",
        f"- Main PEQ and alignment. {mains['alignment_evaluations']} gain and delay trials "
        "across the scored cuts.",
        *([f"- Final gain and delay refit at fixed cutoffs. {trim_refit['objective_evaluations']} "
           f"evaluations. {'Accepted new trims.' if trim_refit['accepted'] else 'Kept the existing trims.'}"]
          if trim_refit is not None else []),
        "",
        "| PEQ stage | Search passes | Objective evaluations or scored candidates | "
        "Joint-fit iterations | Filters accepted |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Main | {mains['passes']} | {mains['scored_candidates']} | — | {mains['accepted_filters']} |",
        f"| House | {house['passes']} | {house['objective_evaluations']} | "
        f"{house['refinement_iterations']} across {house['refinements']} SLSQP runs | "
        f"{house['accepted_filters']} |",
        "",
        f"## Device Console · {flex['sample_rate_hz'] / 1000:g} kHz",
        "",
        "On each input PEQ block, use **Load Biquads File**. On each output crossover, switch to "
        "**Advanced**, paste the whole text file, then select **Process and Apply**.",
        "",
        "| Destination | Biquad file | Designed / written |",
        "| --- | --- | ---: |",
    ]
    for role, entry in flex["inputs"].items():
        file = entry["peq_file"]
        link = f"[PEQ text]({file})" if file else "—"
        lines.append(f"| Input {entry['channel']} · {role} | {link} | "
                     f"{entry['active_biquads']} / {entry['written_biquads']} |")
    for role, entry in flex["outputs"].items():
        lines.append(f"| Output {entry['channel']} · {role} | [Crossover text]({entry['crossover_file']}) | "
                     f"{entry['active_biquads']} / {entry['written_biquads']} |")
        if absolute:
            lines.append(f"| Output {entry['channel']} · {role} PEQ | [PEQ text]({entry['peq_file']}) | "
                         f"{entry['active_peq_biquads']} / 10 |")
    lines += [
        "",
        "Apply the total gain, delay and polarity in the output channel strips. Route the matching input "
        "to each main and both inputs to each sub at 0 dB matrix gain." if absolute
        else "Apply the gain and delay adjustments in the output channel strips relative to the sweep preset.",
        "Extra written sections are unity filters. A main's high-pass, delay, and shared input EQ "
        "can change its acoustic contribution even with 0 dB output gain adjustment.",
        "",
        "## Active filters",
        "",
        "| Stage | Filter | Frequency | Gain | Shape |",
        "| --- | --- | ---: | ---: | --- |",
        f"| Both main crossovers | High-pass LR{report['order']} | {report['main_high_pass_hz']:.3f} Hz | — | "
        f"{report['order'] // 2} cascaded sections |",
        f"| Sub crossover | Low-pass LR{sub_order} | {report['sub_low_pass_hz']:.3f} Hz | — | "
        f"{sub_order // 2} cascaded sections |",
    ]
    for entry in report["main_peq"] + report["house_peq"]:
        stage = ", ".join(entry["channels"]) + " main PEQ" if "channels" in entry else "Shared input PEQ"
        shape = f"Q {entry['q']:.3f}" if "q" in entry else f"Shelf S {entry['slope']:.3f}"
        kind = entry["kind"].replace("_", " ").title()
        lines.append(f"| {stage} | {kind} | {entry['frequency_hz']:.2f} Hz | "
                     f"{entry['gain_db']:+.2f} dB | {shape} |")
    if system:
        selected = system["selected"]
        decay = system["boost_decay"]
        headroom = selected["electrical"]["suggested_input_headroom_db"]
        phase = selected["sub_all_pass"]
        lines.extend([
            "", "## End-to-end search", "",
            f"The mains crossover is evaluated at **{escape(system['mains_seat'])}**. "
            "Sub alignment uses the seats in the [sub alignment report](sub-alignment.html).",
            f"Selected **{escape(selected['name'])}** from {len(system['candidates'])} fits. "
            f"Longest positive-sub-PEQ 20 dB pole decay estimate **{decay['longest_20db_pole_decay_ms']:.1f} ms** "
            f"against a **{decay['limit_ms']:g} ms** limit.",
            f"The filter and routing model estimates **{headroom:.1f} dB** of input headroom is needed "
            "for full-scale tones. Preserve additional headroom for real signals and any upstream EQ.",
            "Compare left-only and right-only crossover results separately. The centered trace assumes "
            "equal, in-phase inputs.", "",
            "| Sub candidate | Mains / sub slopes | Shared sub all-pass | Crossover gates | System score |",
            "| --- | --- | --- | ---: | ---: |",
        ])
        for row in system["candidates"]:
            ap = row["sub_all_pass"]
            label = f"{ap['frequency_hz']:g} Hz, Q {ap['q']:g}" if ap else "—"
            main, sub = row["orders"]
            lines.append(f"| {escape(row['name']).replace('|', '&#124;')} | LR{main} / LR{sub} | {label} | "
                         f"{sum(row['passes'])}/2 | {row['score_db']:.2f} dB |")
        if system["comparison_anchor"]:
            anchor = system["comparison_anchor"]
            lines += ["", "The before trace uses the measured comparison sub system. "
                      f"The timing and level bridge had residuals of {anchor['magnitude_residual_rms_db']:.2f} dB "
                      f"and {anchor['phase_residual_rms_deg']:.1f}° RMS in the guard band."]
        if phase:
            lines += ["", f"The sub crossover files also include a shared second-order all-pass at "
                      f"{phase['frequency_hz']:g} Hz, Q {phase['q']:g}."]
    if reproduction:
        lines += ["", "## Reproduce this run", "",
                  f"[Saved config]({reproduction['config']}) · [Run manifest]({reproduction['manifest']})"]
        if reproduction["commit"]:
            lines += ["", f"Git commit `{reproduction['commit']}`."]
        if reproduction["source_snapshot"]:
            lines += ["", "Run the entry point from `reproduce/source/` to use the archived source."]
    lines.append("")
    body = markdown("\n".join(lines), extensions=["tables", "fenced_code"])
    figures = []
    for title, image_path in plots:
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}[image_path.suffix.lower()]
        data = b64encode(image_path.read_bytes()).decode("ascii")
        label = escape(title)
        figures.append(f'<figure><img src="data:{mime};base64,{data}" alt="{label}">'
                       f"<figcaption>{label}</figcaption></figure>")
    html = body.replace("<!-- embedded-plots -->", "\n".join(figures))
    path.with_suffix(".html").write_text(
        """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>miniDSP Flex fit report</title>
<style>
body { margin: 0; background: #f3f6f8; color: #172b40; font: 16px/1.55 system-ui, sans-serif; }
main { background: #fff; max-width: 1080px; margin: 24px auto; padding: 24px clamp(16px, 4vw, 48px); }
h1, h2, h3 { line-height: 1.2; }
h1 { margin: 0 0 16px; }
h2 { margin-top: 32px; }
table { border-collapse: collapse; width: 100%; margin: 16px 0; font-variant-numeric: tabular-nums; }
th, td { padding: 8px 10px; border-bottom: 1px solid #dce4eb; text-align: left; }
thead { background: #eaf1f6; }
td strong { color: #005c55; }
figure { margin: 24px 0; border: 1px solid #dce4eb; }
img { display: block; width: 100%; height: auto; }
figcaption { padding: 8px 12px; color: #425d73; }
a { color: #005c80; }
code { overflow-wrap: anywhere; }
</style>
<main>
""" + html + "\n</main>\n</html>\n", encoding="utf-8")
