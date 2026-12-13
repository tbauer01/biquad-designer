"""Fit complete Flex systems from individual sub sweeps and a stereo pair."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar

from flex_export import channel_numbers
from optimizer import (FitResult, fit, fit_house, load_table, make_model, measure, octaves, pressures,
                       rms, scalar_bounds, spl, transfer)
from sub_optimizer import Fit, Model, all_pass, comparison_outputs, fit_sub_alignment, output_paths
from sub_optimizer import input_files as sub_input_files


def input_files(config):
    for entry, name in sub_input_files(config["sub_alignment"]):
        yield entry, f"subs/{name}"
    crossover = config["crossover"]
    for index, seat in enumerate(crossover["measurement_sets"], 1):
        for role in ("left", "right"):
            yield seat[role], f"crossover/measurement-{index}/{role}"
        if config["system"]["sweep_reference"] == "comparison":
            yield seat["sub"], f"crossover/measurement-{index}/sub"
    yield crossover["house_curve"], "crossover/house-curve"


def pressure_table(frequency, pressure):
    return np.array([frequency, spl(pressure), np.angle(pressure, deg=True)])


def comparison_bridge(frequency, measured, predicted, band):
    inside = (frequency >= band[0]) & (frequency <= band[1])
    if not np.any(inside):
        raise ValueError("The comparison sweep must cover the crossover guard band")
    usable = inside & (abs(predicted) >= abs(predicted[inside]).max() / 100) & (abs(predicted) > 1e-12)
    if np.count_nonzero(usable) < 3:
        raise ValueError("The comparison sweep must have signal across the crossover guard band")
    ratio = measured[usable] / predicted[usable]
    speed = 2j * np.pi * frequency[usable] / 1000

    def phase_error(delay):
        return rms(np.angle(ratio * np.exp(speed * delay), deg=True))

    delay = minimize_scalar(phase_error, bounds=(-2, 2), method="bounded").x
    gain = float(np.median(spl(ratio)))
    bridge = 10 ** (gain / 20) * np.exp(-2j * np.pi * frequency * delay / 1000)
    return bridge, {
        "gain_db": gain, "delay_ms": float(delay),
        "magnitude_residual_rms_db": float(rms(spl(ratio) - gain)),
        "phase_residual_rms_deg": float(phase_error(delay)),
    }


def constrained_crossover(config, outputs):
    """Intersect crossover trim bounds with the capacity remaining on every sub output."""
    config = deepcopy(config)
    ranges = {
        "sub_gain": (max(-72 - row["gain_db"] for row in outputs),
                     min(12 - row["gain_db"] for row in outputs)),
        "sub_delay": (0, min(80 - row["delay_ms"] for row in outputs)),
    }
    for name, (minimum, maximum) in ranges.items():
        block = config["blocks"][name]
        low, high = scalar_bounds(block)
        low, high = max(minimum, low), min(maximum, high)
        if low > high + 1e-8:
            raise ValueError(f"The sub alignment leaves no Flex headroom for configured {name} bounds")
        if block.get("enabled", True) and block["optimize"]:
            block["bounds"] = [round(low, 8), round(max(low, high), 8)]
    return config


def candidate_sub_config(config, candidate, decay_limit):
    config = deepcopy(config)
    config["optimization"]["max_boost_decay_20db_ms"] = decay_limit
    if "seed" in candidate:
        config["optimization"]["seed"] = candidate["seed"]
    for role, orders in candidate.get("all_pass_orders", {}).items():
        config["subwoofers"][role]["all_pass_orders"] = orders
    return config


@dataclass
class SystemResult:
    config: dict
    crossover: FitResult
    sub_report: dict
    sub_model: Model
    sub_variants: dict
    curve: np.ndarray
    sweeps: list
    before: list
    sub_frequency: np.ndarray
    sub_raw: np.ndarray
    sub_corrected: np.ndarray
    seat: str


def design_system(config, directory, revision):
    crossover, subs, options = config["crossover"], config["sub_alignment"], config["system"]
    fs = crossover["device"]["sample_rate_hz"]
    if (crossover["device"]["profile"] != "flex_non_dirac" or fs not in (48000, 96000)
            or subs["device"]["sample_rate_hz"] != fs):
        raise ValueError("Use the same 48 or 96 kHz non-Dirac Flex sample rate for both stages")
    main_roles = ("left", "right")
    roles = list(subs["subwoofers"])
    mains = channel_numbers(crossover["outputs"], main_roles, 4)
    channels = channel_numbers(subs["subwoofers"], roles, 4)
    channel_numbers(crossover["inputs"], main_roles, 2)
    if len(roles) != 2 or set(mains) & set(channels):
        raise ValueError("The Flex system needs two mains and two subs on distinct outputs")
    if any(crossover["outputs"][role].get("sources") != [role] for role in main_roles):
        raise ValueError("Route each main from its matching input and both subwoofers from both inputs")
    if len(crossover["measurement_sets"]) != 1:
        raise ValueError("Provide one mains measurement position for crossover fitting")
    seat = crossover["measurement_sets"][0]
    if seat.get("shared_timing_reference") is not True:
        raise ValueError("Left and right mains require a common timing reference")
    sub_seat = next((row for row in subs["measurement_sets"] if row["name"] == seat["name"]), None)
    if sub_seat is None:
        raise ValueError("The mains position must also have individual sub sweeps")
    mode = options["sweep_reference"]
    if mode not in ("common", "comparison"):
        raise ValueError("system.sweep_reference must be common or comparison")

    main_sweeps = [load_table(directory / seat[role]["file"], 3) for role in main_roles]
    raw_sweeps = [load_table(directory / sub_seat["subs"][role]["file"], 3) for role in roles]
    curve = load_table(directory / crossover["house_curve"]["file"], 2)
    tables = main_sweeps + raw_sweeps
    if mode == "comparison":
        if "comparison" not in subs or "sub" not in seat:
            raise ValueError("Comparison reference needs saved sub filters and a measured combined-sub sweep")
        anchor_sweep = load_table(directory / seat["sub"]["file"], 3)
        tables.append(anchor_sweep)

    low, high = max(table[0, 0] for table in tables), min(table[0, -1] for table in tables)
    if high <= low:
        raise ValueError("The mains and sub sweeps do not share frequency coverage")
    frequency = np.unique(np.r_[octaves(low, high, 240), high])
    raw = pressures(raw_sweeps, frequency)
    before = raw.sum(axis=0)
    bridge, anchor, anchor_prediction = 1, None, 0
    if mode == "comparison":
        baseline = comparison_outputs(subs["comparison"], Fit(subs, Model.from_config(subs, directory)), directory)
        before = pressures([anchor_sweep], frequency)[0]
        predicted = (raw * output_paths(baseline, frequency, fs)).sum(axis=0)
        guard = crossover["crossover_fit"].get("alignment_guard_range_hz",
                                               crossover["crossover_fit"]["overlap_range_hz"])
        bridge, anchor = comparison_bridge(frequency, before, predicted, guard)
        anchor_prediction = before - bridge * predicted
        max_db = options.get("max_anchor_residual_db", 3)
        max_deg = options.get("max_anchor_residual_deg", 25)
        if anchor["magnitude_residual_rms_db"] > max_db or anchor["phase_residual_rms_deg"] > max_deg:
            raise ValueError("The measured comparison disagrees with the saved sub settings across the crossover band")

    before_sweeps = main_sweeps + [pressure_table(frequency, before)]
    house = fit_house(make_model(crossover, before_sweeps, curve, integrated=True),
                      crossover["blocks"]["input_house_curve"])
    default_pair = [crossover["blocks"][key]["order"] for key in ("main_high_pass", "sub_low_pass")]
    orders = options.get("crossover_order_pairs", [default_pair])
    all_passes = options.get("sub_crossover_all_pass", [None])
    count = options.get("crossover_iterations", 90)
    sub_candidates = options.get("sub_candidates", [{"name": "configured"}])
    names = [item["name"] for item in sub_candidates]
    if not orders or not all_passes or not names or len(names) != len(set(names)) or type(count) is not int or count < 1:
        raise ValueError("Specify unique sub candidate names, crossover choices and a positive iteration budget")
    if any(len(pair) != 2 or any(type(order) is not int or order not in (2, 4, 8) for order in pair)
           for pair in orders):
        raise ValueError("Specify crossover order pairs using LR2, LR4 or LR8")
    for phase in all_passes:
        if phase is not None and not (0 < phase["frequency_hz"] < fs / 2 and 0.01 <= phase["q"] < np.inf):
            raise ValueError("Specify sub crossover all-pass frequency below Nyquist and finite positive Q")

    best, rows = None, []
    decay_limit = options.get("max_boost_decay_20db_ms", 250)
    if decay_limit is None:
        raise ValueError("Set a positive sub boost decay limit for end-to-end design")
    for candidate in sub_candidates:
        sub_config = candidate_sub_config(subs, candidate, decay_limit)
        sub_model, variants, sub_report = fit_sub_alignment(sub_config, directory, revision)
        outputs = sub_report["outputs"]
        corrected_paths = raw * output_paths(outputs, frequency, fs) * bridge
        sweeps = main_sweeps + [pressure_table(frequency, corrected_paths.sum(axis=0) + anchor_prediction)]
        bounded = constrained_crossover(crossover, outputs)
        for (main_order, sub_order), phase in product(orders, all_passes):
            bounded["blocks"]["main_high_pass"]["order"] = main_order
            bounded["blocks"]["sub_low_pass"]["order"] = sub_order
            sections = None if phase is None else all_pass(2, phase["frequency_hz"], phase["q"], fs)
            result = fit(bounded, sweeps, curve, integrated=True, house_fit=house, sub_all_pass=sections,
                         alignment_iterations=count)
            metric = result.report["final"]
            electrical = electrical_headroom(result, outputs)
            row = {
                "name": candidate["name"], "orders": [main_order, sub_order], "sub_all_pass": phase,
                "score_db": metric["score"], "passes": metric["passes_crossover_gates_by_pair"],
                "sub_metrics": sub_report["metrics"]["3. Shared EQ"],
                "electrical": electrical,
            }
            rows.append(row)
            rank = (-sum(row["passes"]), row["score_db"], row["sub_metrics"]["score_db"])
            if best is None or rank < best[0]:
                best = (rank, deepcopy(bounded), result, sub_report, sub_model, variants, sweeps, corrected_paths, row)

    _, selected_config, result, sub_report, sub_model, variants, sweeps, corrected, selected = best
    before_pressure = pressures(before_sweeps, result.model["frequency"])
    result.report["unfiltered"] = measure(result.model, before_pressure, np.ones_like(result.model["z"]))
    result.report["system"] = {"selected": selected, "candidates": rows, "mains_seat": seat["name"],
                               "sweep_reference": mode, "comparison_anchor": anchor,
                               "boost_decay": sub_report["boost_decay"]}
    return SystemResult(selected_config, result, sub_report, sub_model, variants, curve, sweeps, before_sweeps,
                        frequency, raw * bridge, corrected, seat["name"])


def electrical_headroom(result, outputs):
    fs = result.model["sample_rate"]
    frequency = np.r_[0, np.geomspace(0.5, fs / 2, 8192)]
    z = np.exp(-2j * np.pi * frequency / fs)
    house = transfer(result.house_bank, z)
    left, right, low = result.crossover_banks
    main_gain = result.report["main_gain_db"]
    peak = [float(spl(house * transfer(sections, z)).max() + main_gain) for sections in (left, right)]
    sub_peaks = {}
    for sub in outputs:
        route_gain = 20 * np.log10(2)
        gain = sub["gain_db"] + result.report["sub_gain_db"]
        sub_peaks[sub["name"]] = float(spl(house * transfer(low, z) * transfer(sub["sections"], z)).max()
                                       + gain + route_gain)
    input_peak = float(spl(house).max())
    return {"input_peq_peak_db": input_peak, "main_peak_db": peak, "sub_peak_dual_mono_db": sub_peaks,
            "suggested_input_headroom_db": max(0.0, input_peak, *peak, *sub_peaks.values())}
