"""Measurement-based fitting and scoring for the starter 2.1 topology."""
# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown", "numpy", "scipy"]
# ///

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.optimize import differential_evolution, minimize
from scipy.signal import butter, find_peaks

from fit_report import write_report
from flex_export import export_flex
from run_bundle import CHANNELS, capture_run

IDENTITY = np.empty((0, 6))
MIN_IMPROVEMENT = 0.01


def octaves(low, high, points_per_octave):
    return low * 2 ** (np.arange(int(points_per_octave * np.log2(high / low)) + 1)
                       / points_per_octave)


def spl(pressure):
    return 20 * np.log10(np.maximum(abs(pressure), 1e-12))


def rms(values):
    return np.sqrt(np.mean(values ** 2, axis=-1))


def smooth(values, fraction, points_per_octave):
    if fraction == 0:
        return values
    sigma = fraction * points_per_octave / np.sqrt(8 * np.log(2))
    weights = gaussian_filter1d(np.ones(values.shape[-1]), sigma, mode="constant")
    return gaussian_filter1d(values, sigma, axis=-1, mode="constant") / weights


def load_table(path, columns):
    data = np.loadtxt(path, comments="*", ndmin=2)
    if (data.shape[0] < 2 or data.shape[1] != columns or not np.isfinite(data).all()
            or data[0, 0] <= 0 or np.any(np.diff(data[:, 0]) <= 0)):
        raise ValueError(f"Expected {columns} finite columns and increasing Hz in {path}")
    return data.T


def pressures(sweeps, frequency):
    log_hz = np.log(frequency)
    return np.array([
        10 ** (np.interp(log_hz, np.log(hz), db) / 20)
        * np.exp(1j * np.interp(log_hz, np.log(hz), np.unwrap(np.deg2rad(phase))))
        for hz, db, phase in sweeps
    ])


def transfer(sections, z):
    result = np.ones_like(z)
    for b0, b1, b2, _, a1, a2 in sections:
        result *= (b0 + z * (b1 + z * b2)) / (1 + z * (a1 + z * a2))
    return result


def peq(kind, values, sample_rate):
    log_hz, shape, gain = values
    amplitude = 10 ** (gain / 40)
    omega = 2 * np.pi * np.exp(log_hz) / sample_rate
    cosine, sine = np.cos(omega), np.sin(omega)
    if kind == "peak":
        alpha = sine / (2 * shape)
        b = [1 + alpha * amplitude, -2 * cosine, 1 - alpha * amplitude]
        a = [1 + alpha / amplitude, -2 * cosine, 1 - alpha / amplitude]
    else:
        if kind not in ("low_shelf", "high_shelf"):
            raise ValueError(f"Unsupported filter type {kind}")
        alpha = sine / 2 * np.sqrt((amplitude + 1 / amplitude) * (1 / shape - 1) + 2)
        beta = 2 * np.sqrt(amplitude) * alpha
        plus, minus = amplitude + 1, amplitude - 1
        if kind == "low_shelf":
            b = amplitude * np.array([plus - minus * cosine + beta,
                                      2 * (minus - plus * cosine),
                                      plus - minus * cosine - beta])
            a = [plus + minus * cosine + beta, -2 * (minus + plus * cosine),
                 plus + minus * cosine - beta]
        else:
            b = amplitude * np.array([plus + minus * cosine + beta,
                                      -2 * (minus + plus * cosine),
                                      plus + minus * cosine - beta])
            a = [plus - minus * cosine + beta, 2 * (minus - plus * cosine),
                 plus - minus * cosine - beta]
    return np.array([*b, *a]) / a[0]


def scalar_bounds(block, neutral=0):
    if not block.get("enabled", True):
        return (neutral, neutral)
    if block["optimize"]:
        return tuple(block["bounds"])
    return (block["value"], block["value"])


def pair_sums(branches):
    return branches[:2] + branches[2]


def coherent_stereo(branches):
    return pair_sums(branches).sum(axis=0)


def coherent_house_target(pair_target):
    return pair_target + 20 * np.log10(2)


def handoff(branch_difference, frequency, cutoff):
    crossing = np.flatnonzero((branch_difference[:-1] <= 0) & (branch_difference[1:] > 0))
    for idx in crossing:
        portion = -branch_difference[idx] / (branch_difference[idx + 1] - branch_difference[idx])
        root = frequency[idx] * (frequency[idx + 1] / frequency[idx]) ** portion
        if abs(np.log2(root / cutoff)) > 1 / 3:
            continue
        lower, upper = idx, idx + 1
        while lower > 0 and abs(branch_difference[lower - 1]) <= 6:
            lower -= 1
        while upper < len(frequency) - 1 and abs(branch_difference[upper + 1]) <= 6:
            upper += 1
        if (np.all(abs(branch_difference[lower:upper + 1]) <= 6)
                and np.log2(frequency[upper] / frequency[lower]) >= 1 / 6):
            return root, slice(lower, upper + 1)
    return None, slice(0, 0)


def house_offsets(curve, frequency):
    hz, offsets = curve
    return np.maximum(0, np.interp(np.log(np.maximum(frequency, hz[0])), np.log(hz), offsets))


def alignment_guard(branches, reference):
    left, right, sub = branches
    mains = np.array([left, right, left + right])
    bass = np.array([sub, sub, 2 * sub])
    summed = spl(mains + bass)
    target = np.array([reference, reference, coherent_house_target(reference)])[:, None]
    deficit = target - summed
    loss = np.maximum(0, spl(abs(mains) + abs(bass)) - summed)
    # Nine bins on the 96 points/octave grid span one twelfth octave
    # between the outer bin centers. Score a short dip, not a single bin.
    trough = uniform_filter1d(np.maximum(0, deficit), 9, axis=1, mode="nearest")
    return {
        "cancellation_rms_db": rms(loss).tolist(),
        "stereo_rms_db": float(rms(deficit[2])),
        "worst_local_deficit_db": trough.max(axis=1).tolist(),
    }


def measure(model, branches, shared_response, cutoff=None, *, voicing_rms_db=None):
    sums = pair_sums(branches)
    overlap = model["overlap"]
    xo = rms(spl(sums[:, overlap]) - model["reference"])
    cancellation = np.maximum(0, spl(abs(branches[:2, overlap]) + abs(branches[2, overlap]))
                              - spl(sums[:, overlap]))
    loss = rms(cancellation)
    acoustic = sums[:, :overlap.start]
    flat = rms(spl(acoustic) - model["reference"])
    house = rms(spl(acoustic * shared_response[:overlap.start]) - model["target"][:overlap.start])
    voicing = model["unvoiced_rms_db"] if voicing_rms_db is None else voicing_rms_db
    guard = alignment_guard(branches[:, model["alignment_guard"]], model["reference"])
    balance = abs(spl(branches[:2, overlap]) - spl(branches[2, overlap])).min(axis=1)
    base = np.max(xo ** 2 + loss ** 2 + flat ** 2 + voicing ** 2)
    score = np.sqrt(base + max(guard["cancellation_rms_db"]) ** 2 + guard["stereo_rms_db"] ** 2
                    + max(guard["worst_local_deficit_db"]) ** 2) + 0.15 * max(balance)
    result = {"score": float(score),
              "crossover_rms_db": xo.tolist(), "cancellation_rms_db": loss.tolist(),
              "flat_rms_db": flat.tolist(), "voicing_rms_db": float(voicing),
              "house_rms_db": house.tolist(), "peak_cancellation_db": cancellation.max(axis=1).tolist(),
              "alignment_guard": guard, "closest_branch_level_gap_db": balance.tolist()}
    if cutoff is not None:
        handoff_band = model["alignment_guard"] if model.get("integrated") else overlap
        differences = spl(branches[:2, handoff_band]) - spl(branches[2, handoff_band])
        fits = [handoff(diff, model["frequency"][handoff_band], cutoff) for diff in differences]
        phase = np.abs(np.angle(branches[:2, handoff_band] * np.conj(branches[2, handoff_band]), deg=True))
        result["handoff_hz"] = [None if root is None else float(root) for root, _ in fits]
        result["median_phase_error_deg"] = [
            None if root is None else float(np.median(values[region]))
            for values, (root, region) in zip(phase, fits)
        ]
        result["cancellation_p95_db"] = np.percentile(cancellation, 95, axis=1).tolist()
        result["passes_crossover_gates_by_pair"] = [
            bool(root is not None and phase_error <= 60 and magnitude <= 3
                 and cancellation_rms <= 1 and cancellation_p95 <= 3)
            for root, phase_error, magnitude, cancellation_rms, cancellation_p95 in zip(
                result["handoff_hz"], result["median_phase_error_deg"], xo, loss,
                result["cancellation_p95_db"]
            )
        ]
        result["passes_crossover_gates"] = all(result["passes_crossover_gates_by_pair"])
    return result


@dataclass(frozen=True)
class Alignment:
    main_high_pass_hz: float
    sub_low_pass_hz: float
    sub_gain_db: float
    relative_delay_ms: float

    @property
    def nominal_handoff_hz(self):
        return float(np.sqrt(self.main_high_pass_hz * self.sub_low_pass_hz))


def alignment_sections(sample_rate, main_cutoff, order, *, sub_cutoff=None, sub_order=None):
    frequencies = (main_cutoff, main_cutoff if sub_cutoff is None else sub_cutoff)
    orders = (order, order if sub_order is None else sub_order)
    return tuple(np.tile(butter(slope // 2, cutoff, btype=kind, fs=sample_rate, output="sos"), (2, 1))
                 for kind, cutoff, slope in zip(("highpass", "lowpass"), frequencies, orders))


def crossover_sections(model, settings, main_banks):
    high, low = alignment_sections(model["sample_rate"], settings.main_high_pass_hz, model["order"],
                                    sub_cutoff=settings.sub_low_pass_hz, sub_order=model.get("sub_order"))
    if model.get("sub_all_pass") is not None:
        low = np.vstack((low, model["sub_all_pass"]))
    return np.vstack((high, main_banks[0])), np.vstack((high, main_banks[1])), low


def alignment_branches(model, settings, bank):
    relative_delay = settings.relative_delay_ms
    left, right, sub = crossover_sections(model, settings, bank)
    z, hz = model["z"], model["frequency"]
    main_delay = max(model["main_delay"][0], model["sub_delay"][0] - relative_delay)
    sub_delay = main_delay + relative_delay
    delay_phase = np.exp(-2j * np.pi * hz * np.array([main_delay, sub_delay])[:, None] / 1000)
    main_gain = delay_phase[0] * 10 ** (model["main_gain"] / 20)
    sub_gain = delay_phase[1] * 10 ** (settings.sub_gain_db / 20)
    return model["pressure"] * np.array([
        transfer(left, z) * main_gain, transfer(right, z) * main_gain, transfer(sub, z) * sub_gain,
    ])


def acoustic_comparison(model, settings, main_banks, house_bank):
    raw = model["pressure"]
    before_eq = alignment_branches(model, settings, (IDENTITY, IDENTITY))
    after = alignment_branches(model, settings, main_banks) * transfer(house_bank, model["z"])
    return raw, before_eq, after


def preserves_alignment(candidate, reference):
    return (all(old is None or new is not None for old, new in
                zip(reference["handoff_hz"], candidate["handoff_hz"]))
            and all(not old or new for old, new in
                    zip(reference["passes_crossover_gates_by_pair"],
                        candidate["passes_crossover_gates_by_pair"])))


def crossover_merit(model, branches, metrics, nominal):
    if not model.get("integrated"):
        return metrics["score"]
    penalty = (
        3 * np.maximum(np.asarray(metrics["crossover_rms_db"]) - 3, 0)
        + 3 * np.maximum(np.asarray(metrics["cancellation_rms_db"]) - 1, 0)
        + np.maximum(np.asarray(metrics["cancellation_p95_db"]) - 3, 0)
    )
    guard = model["alignment_guard"]
    frequency = model["frequency"][guard]
    main, sub = branches[:2, guard], branches[2, guard]
    difference = spl(main) - spl(sub)
    weights = np.exp(-0.5 * ((np.log2(frequency / nominal) / 0.26) ** 2 + (difference / 3) ** 2))
    phase = abs(np.angle(main * sub.conj(), deg=True))
    average = (weights * phase).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
    for index, phase in enumerate(metrics["median_phase_error_deg"]):
        if phase is None:
            penalty[index] += 3 + 0.045 * max(average[index] - 50, 0)
        else:
            penalty[index] += 0.075 * max(phase - 60, 0)
    return metrics["score"] + float(penalty.sum())


def fit_alignment(model, bank=(IDENTITY, IDENTITY), *, incumbent=None):
    unity = np.ones(len(model["frequency"]))
    bounds = model["bounds"]
    starting_values = reference = reference_merit = None
    if incumbent is not None:
        cutoffs = (incumbent.main_high_pass_hz, incumbent.sub_low_pass_hz)
        cutoffs = cutoffs[:len(bounds) - 2]
        bounds = [(cutoff, cutoff) for cutoff in cutoffs] + bounds[-2:]
        starting_values = (*cutoffs, incumbent.sub_gain_db, incumbent.relative_delay_ms)
        branches = alignment_branches(model, incumbent, bank)
        reference = measure(model, branches, unity, incumbent.nominal_handoff_hz)
        reference_merit = crossover_merit(model, branches, reference, incumbent.nominal_handoff_hz)
    integrated = model.get("integrated")
    best = None

    def console_settings(settings):
        precision = [3] * (len(settings) - 2) + [1, 2]
        values = np.clip([round(value, digits) for value, digits in zip(settings, precision)],
                         *np.transpose(bounds))
        main_cutoff = float(values[0])
        sub_cutoff = main_cutoff if model["linked_cutoffs"] else float(values[1])
        return Alignment(main_cutoff, sub_cutoff, float(values[-2]), float(values[-1]))

    def objective(settings):
        nonlocal best
        settings = console_settings(settings)
        branches = alignment_branches(model, settings, bank)
        fit = measure(model, branches, unity, settings.nominal_handoff_hz)
        if reference is not None and not preserves_alignment(fit, reference):
            return np.inf
        merit = crossover_merit(model, branches, fit, settings.nominal_handoff_hz)
        if integrated:
            rank = (-sum(fit["passes_crossover_gates_by_pair"]), merit)
            if best is None or rank < best[0]:
                best = (rank, settings)
        return merit

    optimum = differential_evolution(objective, bounds, seed=42, popsize=12,
                                     maxiter=model.get("alignment_iterations", 90),
                                     tol=1e-6, polish=False, x0=starting_values)
    stats = {
        "iterations": optimum.nit,
        "objective_evaluations": optimum.nfev,
        "termination": optimum.message,
    }
    if integrated:
        rank, settings = best
        if reference is not None:
            old_rank = (-sum(reference["passes_crossover_gates_by_pair"]), reference_merit - MIN_IMPROVEMENT)
            stats["accepted"] = rank < old_rank
            if not stats["accepted"]:
                return incumbent, stats
        return settings, stats
    if reference is not None:
        stats["accepted"] = bool(optimum.fun <= reference_merit - MIN_IMPROVEMENT)
        if not stats["accepted"]:
            return incumbent, stats
    return console_settings(optimum.x), stats


def within_gain(sections, model, limits):
    response = spl(transfer(sections, model["electrical_grid"]))
    return response.min() >= limits[0] - 1e-7 and response.max() <= limits[1] + 1e-7


def channel_room_errors(branches, band, indices, reference):
    return rms(spl(pair_sums(branches)[indices][:, band]) - reference)


def main_cut_alignments(model, settings, section, indices, handoffs):
    # A PEQ changes phase as well as level. Seed sub gain and delay at the
    # existing acoustic handoffs to compensate for the change on the mains.
    anchors = [(i, hz) for i, hz in enumerate(handoffs) if hz is not None]
    if not anchors:
        anchors = [(i, settings.nominal_handoff_hz) for i in indices]
    level_changes, delay_changes = [], []
    for i, hz in anchors:
        z = np.exp(-2j * np.pi * hz / model["sample_rate"])
        response = transfer([section], z) if i in indices else 1
        level_changes.append(float(spl(response)))
        delay_changes.append(-1000 * np.angle(response) / (2 * np.pi * hz))
    gain = settings.sub_gain_db + np.median(level_changes)
    delay = settings.relative_delay_ms + np.median(delay_changes)
    gain_bounds, delay_bounds = model["bounds"][-2:]
    options = {settings: None}
    for dg in (-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3):
        for dt in (-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75):
            options[replace(settings,
                            sub_gain_db=float(np.clip(round(gain + dg, 1), *gain_bounds)),
                            relative_delay_ms=float(np.clip(round(delay + dt, 2), *delay_bounds)))] = None
    return tuple(options)


def fit_main_cuts(model, settings, definitions):
    banks = [IDENTITY, IDENTITY]
    fitted = []
    unity = np.ones(len(model["frequency"]))
    branches = alignment_branches(model, settings, banks)
    reference = measure(model, branches, unity, settings.nominal_handoff_hz)
    incumbent = reference
    incumbent_merit = crossover_merit(model, branches, incumbent, settings.nominal_handoff_hz)
    width = model["overlap"].start
    hz = model["frequency"][:width]
    trend = median_filter(smooth(spl(branches[:2, :width]), 1 / 12, 48),
                          size=(1, 25), mode="nearest")
    passes = candidates_scored = evaluations = 0
    for name, block in definitions:
        if not block["enabled"]:
            continue
        indices = [CHANNELS.index(channel) for channel in block["channels"]]

        def excess(candidate):
            response = smooth(spl(candidate[:2, :width]), 1 / 12, 48)
            return np.maximum(0, response - trend)[indices]

        lo, hi = block["frequency_hz_bounds"]
        band = (hz >= lo) & (hz <= hi)
        # A room cut must serve the channel it affects. Check its own playback
        # path with the sub trim held constant, both in the correction range
        # and above the crossover guard where mains carry most of the signal.
        channel_band = (model["frequency"] >= lo) & (model["frequency"] <= hi)
        channel_band[width:] = False
        passband = channel_band & (model["frequency"] >= model["alignment_guard_band"][1])
        for pass_index in range(block["max_filters"]):
            passes += 1
            current = excess(branches)
            focus = block.get("focus_range_hz") if pass_index == 0 else None
            candidates = []
            for curve, idx in zip(current, indices):
                for peak in find_peaks(curve, height=2)[0]:
                    if band[peak] and spl(branches[idx, peak]) >= spl(branches[2, peak]) - 6:
                        fc = hz[peak]
                        priority = int(focus is not None and not focus[0] <= fc <= focus[1])
                        candidates.append((priority, -curve[peak], fc))
            best = None
            for priority, negative_peak, fc in sorted(set(candidates))[:8]:
                if best is not None and priority > best[0]:
                    break
                local_band = band & (abs(np.log2(hz / fc)) <= 1 / 6)
                current_rms = rms(current[:, local_band])
                for q in (1.5, 3.0, 5.0):
                    if not block["peak_q_bounds"][0] <= q <= block["peak_q_bounds"][1]:
                        continue
                    for cut in (0.5, 1.0):
                        gain = np.clip(negative_peak * cut, *block["gain_db_bounds"])
                        sos = peq("peak", (np.log(fc), q, gain), model["sample_rate"])
                        trial = [np.vstack((bank, sos)) if i in indices else bank
                                 for i, bank in enumerate(banks)]
                        if not all(within_gain(trial[i], model, block["combined_gain_db_bounds"])
                                   for i in indices):
                            continue
                        changed = alignment_branches(model, settings, trial)
                        trial_rms = rms(excess(changed)[:, local_band])
                        if max(trial_rms) > max(current_rms) - 0.25 or np.any(trial_rms > current_rms):
                            continue
                        if model.get("protect_main_peq"):
                            reference_level = model["reference"]
                            before = channel_room_errors(branches, channel_band, indices, reference_level)
                            after = channel_room_errors(changed, channel_band, indices, reference_level)
                            if np.any(after > before - MIN_IMPROVEMENT):
                                continue
                            if np.any(passband) and np.any(
                                channel_room_errors(changed, passband, indices, reference_level)
                                > channel_room_errors(branches, passband, indices, reference_level) + 1e-7
                            ):
                                continue
                        candidates_scored += 1
                        alignments = main_cut_alignments(model, settings, sos, indices,
                                                         incumbent["handoff_hz"])
                        for alignment in alignments:
                            evaluations += 1
                            changed = alignment_branches(model, alignment, trial)
                            metrics = measure(model, changed, unity, alignment.nominal_handoff_hz)
                            merit = crossover_merit(model, changed, metrics, alignment.nominal_handoff_hz)
                            if (not preserves_alignment(metrics, incumbent)
                                    or merit > incumbent_merit - MIN_IMPROVEMENT
                                    or any(np.any(np.array(metrics[key]) > np.array(reference[key]) + 0.25)
                                           for key in ("crossover_rms_db", "cancellation_rms_db"))):
                                continue
                            gates = sum(metrics["passes_crossover_gates_by_pair"]) if model.get("integrated") else 0
                            rank = (-gates, merit)
                            if best is None or rank < best[1]:
                                best = priority, rank, metrics, changed, trial, alignment, (float(fc), q, float(gain))
            if best is None:
                break
            _, (_, incumbent_merit), incumbent, branches, banks, settings, values = best
            fitted.append({"block": name, "channels": block["channels"], "kind": "peak",
                           "frequency_hz": values[0], "q": values[1], "gain_db": values[2]})
    return settings, banks, fitted, {
        "passes": passes, "scored_candidates": candidates_scored,
        "alignment_evaluations": evaluations, "accepted_filters": len(fitted),
    }


def fit_house(model, block):
    """Fit a boost-only bank from unity, refitting all sections at each addition."""
    target = model["voicing_target_db"]
    z = model["voicing_z"]
    incumbent = model["unvoiced_rms_db"]
    stats = {"passes": 0, "objective_evaluations": 0, "refinements": 0,
             "refinement_iterations": 0, "admission_checks": 0, "accepted_filters": 0}
    if not block["enabled"] or incumbent < MIN_IMPROVEMENT:
        return IDENTITY, [], stats

    lo, hi = np.log(block["frequency_hz_bounds"])
    gain_min, gain_max = block["gain_db_bounds"]
    total_min, total_max = block["combined_gain_db_bounds"]
    floor = max(0, total_min)
    fit_gain = (max(0, gain_min), min(gain_max, total_max))
    if not 0 <= floor <= total_max or not 0 <= fit_gain[0] <= fit_gain[1]:
        raise ValueError("Input house PEQ requires nonnegative gain bounds")
    neutral_max = block.get("neutral_max_boost_db")
    if neutral_max is not None and neutral_max < 0:
        raise ValueError("neutral_max_boost_db must be nonnegative")
    neutral_band = model["neutral_band"]
    check_neutral = neutral_max is not None and np.any(neutral_band)
    sample_rate = model["sample_rate"]
    check_grid = model["electrical_grid"]
    # Reserve a small margin for peaks between the dense validation samples.
    peak_limit = total_max - min(0.002, (total_max - floor) / 2)

    bounds_by_kind = {}
    for kind in block["filter_types"]:
        shape = tuple(block["peak_q_bounds"] if kind == "peak" else block["shelf_slope_bounds"])
        if kind == "peak" and not 0 < shape[0] <= shape[1]:
            raise ValueError("House peaking filters require positive Q")
        if kind != "peak" and not 0 < shape[0] <= shape[1] <= 1:
            raise ValueError("Boost-only house shelves require a slope in (0, 1]")
        bounds_by_kind[kind] = ((lo, hi), shape, fit_gain)

    kinds = ()
    parameters = np.empty(0)
    bank = IDENTITY
    for _ in range(block["max_filters"]):
        stats["passes"] += 1
        residual = target - spl(transfer(bank, z))
        ranked = np.argsort(residual)[::-12][:6]
        starts = np.clip(np.log(model["voicing_frequency"][ranked]), lo, hi)
        centers = np.unique(np.r_[np.linspace(lo, hi, 9), starts])
        best = None

        for kind, (_, shape, _) in bounds_by_kind.items():
            trial_kinds = (*kinds, kind)
            bounds = [bound for name in trial_kinds for bound in bounds_by_kind[name]]

            @lru_cache(maxsize=64)
            def evaluate(values):
                sections = np.array([peq(name, row, sample_rate)
                                     for name, row in zip(trial_kinds, np.reshape(values, (-1, 3)))])
                response = spl(transfer(sections, check_grid))
                margins = [peak_limit - response.max()]
                if floor > 0:
                    margins.append(response.min() - floor)
                if check_neutral:
                    margins.append(neutral_max - response[neutral_band].max())
                error = float(np.mean((spl(transfer(sections, z)) - target) ** 2))
                return error, np.array(margins), sections, response

            def objective(values):
                stats["objective_evaluations"] += 1
                return evaluate(tuple(values))[0]

            def margins(values):
                return evaluate(tuple(values))[1]

            seeds = []
            shapes = np.unique(np.clip([0.7, 1.5] if kind == "peak" else [1.0], *shape))
            for center in centers:
                for width in shapes:
                    needed = np.interp(center, np.log(model["voicing_frequency"]), residual)
                    for gain in np.unique(np.clip([max(0.5, needed), np.mean(fit_gain)], *fit_gain)):
                        values = tuple(np.r_[parameters, center, width, gain])
                        error, slack, _, _ = evaluate(values)
                        merit = np.sqrt(error) + 2 * np.maximum(0, -slack).sum()
                        seeds.append((merit, values))
            for _, seed in sorted(seeds)[:4]:
                solved = minimize(objective, seed, method="SLSQP", bounds=bounds,
                                  constraints={"type": "ineq", "fun": margins},
                                  options={"maxiter": 100, "ftol": 1e-9, "eps": 1e-5})
                stats["refinements"] += 1
                stats["refinement_iterations"] += solved.nit
                for values in (seed, tuple(solved.x)):
                    stats["admission_checks"] += 1
                    error, _, sections, response = evaluate(values)
                    if (response.min() < floor - 1e-6 or response.max() > total_max + 1e-6
                            or check_neutral and np.any(response[neutral_band] > neutral_max + 1e-6)):
                        continue
                    error = np.sqrt(error)
                    if error <= incumbent - MIN_IMPROVEMENT and (best is None or error < best[0]):
                        best = error, trial_kinds, np.array(values), sections
        if best is None:
            break
        incumbent, kinds, parameters, bank = best

    fitted = [
        {"kind": kind, "frequency_hz": float(np.exp(log_hz)),
         "q" if kind == "peak" else "slope": float(shape), "gain_db": float(gain)}
        for kind, (log_hz, shape, gain) in zip(kinds, parameters.reshape(-1, 3))
    ]
    stats["accepted_filters"] = len(fitted)
    return bank, fitted, stats


def make_model(config, sweeps, curve, *, integrated=False):
    blocks = config["blocks"]
    high, low = (blocks[key] for key in ("main_high_pass", "sub_low_pass"))
    if (not high["enabled"] or not low["enabled"] or high["family"] != "linkwitz_riley"
            or low["family"] != high["family"] or (not integrated and high["order"] != low["order"])
            or any(block["order"] not in (2, 4, 8) for block in (high, low))
            or set(high["channels"]) != {"left", "right"} or low["channels"] != ["sub"]):
        raise ValueError("Configure a shared LR2, LR4 or LR8 mains high-pass and a compatible sub low-pass"
                         + ("" if integrated else " of the same order"))
    house = config["house_curve"]
    house_hz = octaves(*house["fit_range_hz"], 48)
    crossover = config["crossover_fit"]
    overlap_hz = octaves(*crossover["overlap_range_hz"], 48)
    guard_band = crossover.get("alignment_guard_range_hz", crossover["overlap_range_hz"])
    if not 0 < guard_band[0] <= crossover["overlap_range_hz"][0] < crossover["overlap_range_hz"][1] <= guard_band[1]:
        raise ValueError("The alignment guard band must cover the crossover score band")
    guard_hz = octaves(*guard_band, 96)
    frequency = np.r_[house_hz, overlap_hz, guard_hz]
    reference_hz = octaves(*house["reference_band_hz"], 48)
    minimum = max(sweep[0][0] for sweep in sweeps)
    maximum = min(sweep[0][-1] for sweep in sweeps)
    if min(frequency.min(), reference_hz.min()) < minimum or max(frequency.max(), reference_hz.max()) > maximum:
        raise ValueError("Fit and reference bands must be within common sweep coverage")
    observed = spl(pressures(sweeps, reference_hz)[:2])
    sample_rate = config["device"]["sample_rate_hz"]
    voicing_band = house.get("voicing_fit_range_hz", [curve[0, 0], min(curve[0, -1], sample_rate / 2)])
    if not 0 < voicing_band[0] < voicing_band[1] <= sample_rate / 2:
        raise ValueError("Voicing fit band must be positive and within Nyquist")
    voicing_frequency = np.r_[octaves(*voicing_band, 48), voicing_band[1]]
    voicing_target = house_offsets(curve, voicing_frequency)
    curve_hz, curve_db = curve
    changes_sign = np.flatnonzero(curve_db[:-1] * curve_db[1:] < 0)
    start, end = curve_db[changes_sign], curve_db[changes_sign + 1]
    zero_hz = curve_hz[changes_sign] * (
        curve_hz[changes_sign + 1] / curve_hz[changes_sign]) ** (-start / (end - start))
    knots = np.r_[curve_hz, zero_hz]
    electrical_frequency = np.unique(np.r_[0, np.geomspace(1, sample_rate / 2, 4096),
                                           knots[knots <= sample_rate / 2]])
    reference = float(np.median(observed))
    cutoff_names = list(dict.fromkeys((high["cutoff_parameter"], low["cutoff_parameter"])))
    cutoff_bounds = [scalar_bounds(config["parameters"][name]) for name in cutoff_names]
    if any(lo <= 0 or lo > hi or hi >= sample_rate / 2 for lo, hi in cutoff_bounds):
        raise ValueError("Crossover cutoff bounds must be positive and below Nyquist")
    main_delay = scalar_bounds(blocks["main_delay"])
    sub_delay = scalar_bounds(blocks["sub_delay"])
    gain_bounds = scalar_bounds(blocks["sub_gain"])
    main_gain = scalar_bounds(blocks["main_gain"])
    if main_gain[0] != main_gain[1]:
        raise ValueError("The starter fit uses a fixed shared main gain reference")
    if (min(main_delay + sub_delay) < 0 or max(main_delay + sub_delay) > 80
            or min(gain_bounds + main_gain) < -72 or max(gain_bounds + main_gain) > 12):
        raise ValueError("Output gain or delay bounds exceed standard Flex controls")
    bounds = [*cutoff_bounds, gain_bounds,
              (sub_delay[0] - main_delay[1], sub_delay[1] - main_delay[0])]
    overlap_end = len(house_hz) + len(overlap_hz)
    return {"frequency": frequency, "overlap": slice(len(house_hz), overlap_end),
            "alignment_guard": slice(overlap_end, None), "alignment_guard_band": guard_band,
            "reference": reference, "target": reference + house_offsets(curve, frequency),
            "pressure": pressures(sweeps, frequency), "sample_rate": sample_rate, "order": high["order"],
            "z": np.exp(-2j * np.pi * frequency / sample_rate), "bounds": bounds,
            "main_delay": main_delay, "sub_delay": sub_delay, "main_gain": main_gain[0],
            "linked_cutoffs": len(cutoff_names) == 1,
            "voicing_band": voicing_band, "voicing_frequency": voicing_frequency,
            "voicing_target_db": voicing_target, "unvoiced_rms_db": float(rms(voicing_target)),
            "voicing_z": np.exp(-2j * np.pi * voicing_frequency / sample_rate),
            "electrical_grid": np.exp(-2j * np.pi * electrical_frequency / sample_rate),
            "neutral_band": house_offsets(curve, electrical_frequency) <= 1e-9,
            "coverage": (minimum, maximum), "integrated": integrated, "sub_order": low["order"],
            "protect_main_peq": integrated or crossover.get("require_per_channel_peq_improvement", False)}


@dataclass
class FitResult:
    model: dict
    settings: Alignment
    main_banks: list[np.ndarray]
    house_bank: np.ndarray
    report: dict

    @property
    def crossover_banks(self):
        return crossover_sections(self.model, self.settings, self.main_banks)


def read_inputs(path):
    config = json.loads(path.read_text())
    if len(config["measurement_sets"]) != 1:
        raise ValueError("The starter optimizer expects one measurement set")
    measurement = config["measurement_sets"][0]
    if not measurement["shared_timing_reference"]:
        raise ValueError("Complex acoustic summing requires a common timing reference")
    parent = path.parent
    sweeps = [load_table(parent / measurement[channel]["file"], 3) for channel in CHANNELS]
    curve = load_table(parent / config["house_curve"]["file"], 2)
    return config, sweeps, curve


def verification_metrics(model, sweeps, settings, main_banks, house_bank, band):
    frequency = octaves(*band, 240)
    if band[0] < model["coverage"][0] or band[1] > model["coverage"][1]:
        raise ValueError("Verification band must be within common sweep coverage")
    z = np.exp(-2j * np.pi * frequency / model["sample_rate"])
    measured = pressures(sweeps, frequency)
    grid = {**model, "frequency": frequency, "z": z, "pressure": measured}
    fitted = alignment_branches(grid, settings, main_banks) * transfer(house_bank, z)
    result = {}
    for label, branches in (("before", measured), ("after", fitted)):
        pressure = pair_sums(branches)
        cancellation = np.maximum(0, spl(abs(branches[:2]) + abs(branches[2])) - spl(pressure))
        peak = np.argmax(cancellation, axis=1)
        result[label] = {
            "cancellation_rms_db": rms(cancellation).tolist(),
            "peak_cancellation_db": cancellation.max(axis=1).tolist(),
            "peak_cancellation_hz": frequency[peak].tolist(),
        }
    return result


def passband_metrics(model, sweeps, settings, main_banks, house_bank, start_hz):
    lo, hi = model["coverage"]
    start = max(start_hz, lo)
    if start >= hi:
        return None

    frequency = np.r_[octaves(start, hi, 240), hi]
    z = np.exp(-2j * np.pi * frequency / model["sample_rate"])
    grid = {**model, "frequency": frequency, "z": z, "pressure": pressures(sweeps, frequency)}
    raw, before_eq, after = acoustic_comparison(grid, settings, main_banks, house_bank)
    final = spl(pair_sums(after))
    raw_delta = final - spl(pair_sums(raw))
    eq_delta = final - spl(pair_sums(before_eq))
    main_delta = spl(after[:2]) - spl(raw[:2])

    return {
        "band_hz": [float(start), float(hi)],
        "raw_sum_rms_change_db": rms(raw_delta).tolist(),
        "eq_rms_change_db": rms(eq_delta).tolist(),
        "eq_max_change_db": abs(eq_delta).max(axis=1).tolist(),
        "main_only_max_change_db": abs(main_delta).max(axis=1).tolist(),
        "raw_sub_median_spl_db": float(np.median(spl(raw[2]))),
        "final_sub_median_spl_db": float(np.median(spl(after[2]))),
    }


def main_focus_metrics(model, sweeps, settings, main_banks, house_bank, definitions):
    rows = []
    for name, block in definitions:
        focus = block.get("focus_range_hz")
        if not block["enabled"] or focus is None:
            continue
        lo, hi = focus
        if not model["coverage"][0] <= lo < hi <= model["coverage"][1]:
            raise ValueError(f"{name} focus band must be within common sweep coverage")
        frequency = octaves(lo, hi, 240)
        z = np.exp(-2j * np.pi * frequency / model["sample_rate"])
        grid = {**model, "frequency": frequency, "z": z, "pressure": pressures(sweeps, frequency)}
        aligned = alignment_branches(grid, settings, (IDENTITY, IDENTITY))
        corrected = alignment_branches(grid, settings, main_banks)
        pair_aligned, pair_corrected = pair_sums(aligned), pair_sums(corrected)
        pair_final = pair_corrected * transfer(house_bank, z)
        for role in block["channels"]:
            i = CHANNELS.index(role)
            baseline = spl(aligned[i])
            rows.append({
                "block": name, "channel": role, "band_hz": focus,
                "original_peak_hz": float(frequency[np.argmax(baseline)]),
                "main_peak_before_db": float(baseline.max()),
                "main_peak_after_db": float(spl(corrected[i]).max()),
                "pair_peak_before_db": float(spl(pair_aligned[i]).max()),
                "pair_peak_after_main_peq_db": float(spl(pair_corrected[i]).max()),
                "pair_peak_final_db": float(spl(pair_final[i]).max()),
            })
    return rows


def coherent_house_metrics(model, branches, house_bank, gain_ceiling):
    band = slice(model["overlap"].start)
    pre_house_spl = spl(coherent_stereo(branches[:, band]))
    target = coherent_house_target(model["target"][band])
    wanted = model["target"][band] - model["reference"]
    applied = spl(transfer(house_bank, model["z"][band]))
    correction_needed = target - pre_house_spl
    return {
        "target_offset_db": float(coherent_house_target(0)),
        "before_house_rms_db": float(rms(pre_house_spl - target)),
        "final_rms_db": float(rms(pre_house_spl + applied - target)),
        "with_exact_voicing_rms_db": float(rms(pre_house_spl + wanted - target)),
        "arbitrary_boost_floor_rms_db": float(rms(correction_needed - np.clip(correction_needed, 0,
                                                                              gain_ceiling))),
    }


def pre_voicing_peaks(model, sweeps, settings, main_banks, band, limit_db):
    if type(limit_db) not in (int, float) or not np.isfinite(limit_db) or limit_db < 0:
        raise ValueError("pre_voicing_peak_limit_db must be finite and nonnegative")
    frequency = octaves(*band, 240)
    z = np.exp(-2j * np.pi * frequency / model["sample_rate"])
    grid = {**model, "frequency": frequency, "z": z, "pressure": pressures(sweeps, frequency)}
    branches = alignment_branches(grid, settings, main_banks)
    sums = np.vstack((pair_sums(branches), coherent_stereo(branches)))
    reference = np.array([model["reference"], model["reference"],
                          coherent_house_target(model["reference"])])
    # Twenty intervals on the 240 points/octave grid span one twelfth octave.
    weights = uniform_filter1d(np.ones(len(frequency)), 21, mode="constant")
    mean_power = uniform_filter1d(abs(sums) ** 2, 21, axis=1, mode="constant") / weights
    excess = spl(np.sqrt(np.maximum(mean_power, 0))) - reference[:, None]
    paths = {}
    for role, response in zip(("left_plus_sub", "right_plus_sub", "coherent_stereo"), excess):
        above = response > limit_db
        edges = np.flatnonzero(np.diff(np.r_[False, above, False])).reshape(-1, 2)
        peaks = []
        for start, stop in edges:
            peak = start + np.argmax(response[start:stop])
            peaks.append({"band_hz": [float(frequency[start]), float(frequency[stop - 1])],
                          "peak_hz": float(frequency[peak]),
                          "peak_db_above_flat": float(response[peak])})
        paths[role] = peaks
    return {"band_hz": list(band), "limit_db_above_flat": limit_db,
            "flagged": any(paths.values()), "paths": paths}


def coherent_trough(model, sweeps, curve, settings, main_banks, house_bank):
    frequency = octaves(*model["alignment_guard_band"], 240)
    z = np.exp(-2j * np.pi * frequency / model["sample_rate"])
    grid = {**model, "frequency": frequency, "z": z, "pressure": pressures(sweeps, frequency)}
    _, crossover, final = acoustic_comparison(grid, settings, main_banks, house_bank)
    target = coherent_house_target(model["reference"] + house_offsets(curve, frequency))
    final_spl = spl(coherent_stereo(final))
    idx = np.argmax(target - final_spl)
    left, right, sub = final[:, idx]
    main_sum = left + right
    return {
        "frequency_hz": float(frequency[idx]),
        "final_spl_db": float(final_spl[idx]),
        "target_spl_db": float(target[idx]),
        "crossover_only_spl_db": float(spl(coherent_stereo(crossover)[idx])),
        "main_group_spl_db": float(spl(main_sum)),
        "sub_group_spl_db": float(spl(2 * sub)),
        "left_right_phase_deg": float(abs(np.angle(left * np.conj(right), deg=True))),
        "mains_sub_phase_deg": float(abs(np.angle(main_sum * np.conj(sub), deg=True))),
    }


def fit(config, sweeps, curve, *, integrated=False, house_fit=None, sub_all_pass=None, alignment_iterations=90):
    model = make_model(config, sweeps, curve, integrated=integrated)
    model.update(sub_all_pass=sub_all_pass, alignment_iterations=alignment_iterations)
    blocks = config["blocks"]
    destinations = ("output_crossover", "output_peq") if integrated else ("output_crossover",)
    definitions = [(name, block) for name, block in blocks.items()
                   if block["type"] == "peq" and block["destination"] in destinations]
    limit = 10 if integrated else 8 - model["order"] // 2
    for channel in CHANNELS[:2]:
        if sum(block["max_filters"] for _, block in definitions
               if block["enabled"] and channel in block["channels"]) > limit:
            raise ValueError(f"Configured main filters exceed the {limit} available PEQ sections for {channel}")
    house_block = blocks["input_house_curve"]
    if set(house_block["channels"]) != {"left", "right"} or house_block["max_filters"] > 10:
        raise ValueError("House PEQ must be shared and fit in ten slots per input")
    settings, alignment_stats = fit_alignment(model)
    f = settings.nominal_handoff_hz
    aligned = alignment_branches(model, settings, (IDENTITY, IDENTITY))
    settings, main_banks, main_filters, main_stats = fit_main_cuts(model, settings, definitions)
    corrected = alignment_branches(model, settings, main_banks)
    settings, trim_stats = fit_alignment(model, main_banks, incumbent=settings)
    branches = alignment_branches(model, settings, main_banks)
    house_bank, house_filters, house_stats = fit_house(model, house_block) if house_fit is None else house_fit
    delay = settings.relative_delay_ms
    main_delay = max(model["main_delay"][0], model["sub_delay"][0] - delay)
    electrical_gain = spl(transfer(house_bank, model["electrical_grid"]))
    voicing_gain = spl(transfer(house_bank, model["voicing_z"]))
    voicing_error = float(rms(voicing_gain - model["voicing_target_db"]))
    gain_ceiling = house_block["combined_gain_db_bounds"][1]
    fitted = measure(model, branches, transfer(house_bank, model["z"]), f,
                     voicing_rms_db=voicing_error)
    crossover_config = config["crossover_fit"]
    verification_band = crossover_config.get("verification_range_hz", crossover_config["overlap_range_hz"])
    guard_low, guard_high = model["alignment_guard_band"]
    peak_band = (min(config["house_curve"]["fit_range_hz"][0], guard_low), guard_high)
    peak_limit = crossover_config.get("pre_voicing_peak_limit_db", 3)
    report = {
        "crossover_hz": f, "order": model["order"],
        "main_high_pass_hz": settings.main_high_pass_hz,
        "sub_low_pass_hz": settings.sub_low_pass_hz,
        "main_gain_db": model["main_gain"], "sub_gain_db": settings.sub_gain_db,
        "main_delay_ms": main_delay, "sub_delay_ms": main_delay + delay,
        "main_peq": main_filters, "house_peq": house_filters,
        "unfiltered": measure(model, model["pressure"], np.ones_like(model["z"])),
        "aligned": measure(model, aligned, np.ones_like(model["z"]), f),
        "after_mains_peq": measure(model, corrected, np.ones_like(model["z"]), f),
        "after_trim_refit": measure(model, branches, np.ones_like(model["z"]), f),
        "final": fitted,
        "bands_hz": {
            "crossover": crossover_config["overlap_range_hz"],
            "main_cutoff_search": model["bounds"][0],
            "sub_cutoff_search": model["bounds"][0 if model["linked_cutoffs"] else 1],
            "alignment_guard": model["alignment_guard_band"],
            "house": config["house_curve"]["fit_range_hz"],
            "voicing": model["voicing_band"],
            "verification": verification_band,
        },
        "voicing": {
            "requested_peak_db": float(model["voicing_target_db"].max()),
            "maximum_allowed_boost_db": gain_ceiling,
            "ceiling_only_floor_rms_db": float(rms(np.maximum(model["voicing_target_db"] - gain_ceiling, 0))),
            "minimum_gain_db": float(electrical_gain.min()),
            "maximum_gain_db": float(electrical_gain.max()),
            "neutral_max_boost_db": (float(electrical_gain[model["neutral_band"]].max())
                                     if np.any(model["neutral_band"]) else None),
            "gain_at_100_hz_db": float(spl(transfer(
                house_bank, np.exp(-2j * np.pi * 100 / model["sample_rate"])))),
        },
        "coherent_house": coherent_house_metrics(model, branches, house_bank, gain_ceiling),
        "pre_voicing_peaks": pre_voicing_peaks(model, sweeps, settings, main_banks, peak_band, peak_limit),
        "coherent_trough": coherent_trough(model, sweeps, curve, settings, main_banks, house_bank),
        "search": {"alignment": alignment_stats, "main_peq": main_stats,
                   "trim_refit": trim_stats, "house_peq": house_stats},
        "verification": verification_metrics(model, sweeps, settings, main_banks, house_bank,
                                             verification_band),
        "passband": passband_metrics(model, sweeps, settings, main_banks, house_bank,
                                     crossover_config.get("passband_check_start_hz",
                                                          config["house_curve"]["reference_band_hz"][0])),
        "main_peq_focus": main_focus_metrics(model, sweeps, settings, main_banks, house_bank,
                                             definitions),
    }
    return FitResult(model, settings, main_banks, house_bank, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, help="JSON report name and parent for the timestamped run")
    args = parser.parse_args()
    with capture_run(args.config, args.output, Path(__file__).name) as (snapshot, output, reproduction):
        config, sweeps, curve = read_inputs(snapshot)
        result = fit(config, sweeps, curve)
        flex = export_flex(config, result, output)
        write_report(output, {**result.report, "flex_export": flex, "reproduction": reproduction})
    print(f"{output}: system error {result.report['final']['score']:.2f} dB")


if __name__ == "__main__":
    main()
