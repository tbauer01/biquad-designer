"""Fit and compare subwoofer alignments from time-referenced multi-seat sweeps."""
# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown", "matplotlib", "numpy", "scipy"]
# ///

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy.optimize import NonlinearConstraint, differential_evolution, minimize

from flex_export import biquad_text, channel_numbers
from optimizer import load_table, peq, pressures, rms, spl, transfer
from run_bundle import SOURCE_FILES, capture_run


@dataclass
class Model:
    frequency: np.ndarray
    measured: np.ndarray
    natural: np.ndarray
    weights: np.ndarray
    seats: list
    mlp: int
    sample_rate: int
    response: np.ndarray
    spl_band: np.ndarray
    additional: np.ndarray | None
    settings: dict

    @classmethod
    def from_config(cls, config, directory):
        roles = list(config["subwoofers"])
        seats = config["measurement_sets"]
        if len(roles) < 2 or len(seats) < 2:
            raise ValueError("Provide at least two subwoofers and two listening positions")
        names = [seat["name"] for seat in seats]
        if len(set(names)) != len(names):
            raise ValueError("Listening position names must be unique")
        if any(seat.get("shared_timing_reference") is not True or set(seat["subs"]) != set(roles)
               for seat in seats):
            raise ValueError("Each position requires a sweep for every sub with a common timing reference")
        weights = np.array([seat.get("weight", 1) for seat in seats], dtype=float)
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Seat weights must be positive and finite")
        sample_rate = config["device"]["sample_rate_hz"]
        if sample_rate not in (48000, 96000):
            raise ValueError("Set the Flex internal sample rate to 48000 or 96000")
        settings = config["optimization"]
        if settings["mlp"] not in names:
            raise ValueError("The MLP must name a measured position")
        if not 0 <= settings["mlp_weight"] <= 1:
            raise ValueError("MLP weight must be between 0 and 1")
        if not np.isfinite(settings["reference_level_db"]):
            raise ValueError("The reference level must be finite")
        sweeps = [load_table(directory / seat["subs"][role]["file"], 3)
                  for seat in seats for role in roles]
        ranges = [settings["response_range_hz"], settings["spl_range_hz"]]
        if "additional_range_hz" in config.get("report", {}):
            ranges.append(config["report"]["additional_range_hz"])
        low, high = max(sweep[0, 0] for sweep in sweeps), min(sweep[0, -1] for sweep in sweeps)
        if any(not low <= start < end <= high for start, end in ranges):
            raise ValueError(f"Frequency ranges must be within the common sweep coverage ({low:g}–{high:g} Hz)")
        density = settings["points_per_octave"]
        if type(density) is not int or density < 12:
            raise ValueError("Set points_per_octave to an integer of at least 12")
        # Include each optimization endpoint even when the plotting range is wider.
        grids = [log_grid(band, density) for band in ranges]
        frequency = np.unique(np.concatenate(grids))
        masks = [np.isin(frequency, grid) for grid in grids]
        measured = pressures(sweeps, frequency).reshape(len(seats), len(roles), -1)
        return cls(frequency, measured, np.abs(measured).sum(axis=1), weights / weights.sum(),
                   names, names.index(settings["mlp"]), sample_rate,
                   masks[0], masks[1], masks[2] if len(masks) == 3 else None, settings)

    @property
    def z(self):
        return np.exp(-2j * np.pi * self.frequency / self.sample_rate)

    def sum_pressure(self, paths):
        return (self.measured * paths).sum(axis=1)

    def penalty_loss(self, paths, summed):
        # Normalize by the most driven output. Common EQ/gain cancels, and an
        # output cut cannot masquerade as phase alignment.
        envelope = self.natural * np.abs(paths).max(axis=0)
        return np.maximum(-spl(np.abs(summed) / envelope), 0)

    def phase_loss(self, paths, summed):
        phase = -spl(np.abs(summed) / (np.abs(self.measured) * np.abs(paths)).sum(axis=1))
        return np.maximum(phase, 0)

    def spread(self, levels):
        residual = levels - self.weights @ levels
        if self.settings["allow_seat_level_offsets"]:
            residual -= residual.mean(axis=1, keepdims=True)
        return np.sqrt(self.weights @ (rms(residual) ** 2))

    def score(self, levels):
        error = rms(levels[self.mlp] - self.settings["reference_level_db"])
        weight = self.settings["mlp_weight"]
        return np.sqrt(weight * error ** 2 + (1 - weight) * self.spread(levels) ** 2)


def log_grid(band, density):
    low, high = band
    count = int(np.ceil(density * np.log2(high / low)))
    return np.geomspace(low, high, count + 1)


def checked_bounds(values, name, minimum=-np.inf, maximum=np.inf):
    low, high = values
    if not np.isfinite(values).all() or not minimum <= low <= high <= maximum:
        raise ValueError(f"Invalid bounds for {name}: {values}")
    return low, high


def peq_bounds(block, sample_rate):
    frequency = checked_bounds(block["frequency_hz"], "PEQ frequency", 1, sample_rate / 2 - 1)
    q = checked_bounds(block["q"], "PEQ Q", 0.01)
    gain = checked_bounds(block["gain_db"], "PEQ gain")
    if not gain[0] <= 0 <= gain[1]:
        raise ValueError("PEQs must allow 0 dB so they can be reset between stages")
    return [tuple(np.log(frequency)), tuple(np.log(q)), gain]


def peq_limit(block, sample_rate):
    limit = block.get("combined_gain_db")
    if limit is None:
        return None
    bounds = checked_bounds(limit, "combined PEQ boost and cut")
    if not bounds[0] <= 0 <= bounds[1]:
        raise ValueError("Combined PEQ bounds must allow a neutral response")
    low, high = block["frequency_hz"]
    frequency = np.array([low]) if low == high else log_grid((low, high), 144)
    return bounds, np.exp(-2j * np.pi * frequency / sample_rate)


def peq_margin(banks, limit):
    if limit is None:
        return np.inf
    (low, high), z = limit
    gain = spl(np.asarray([transfer(sections, z) for sections in banks]))
    return min(float(gain.min() - low), float(high - gain.max()))


def all_pass(order, frequency, q, sample_rate):
    omega = 2 * np.pi * frequency / sample_rate
    if order == 1:
        tangent = np.tan(omega / 2)
        a1 = (tangent - 1) / (tangent + 1)
        return [a1, 1, 0, 1, a1, 0]
    alpha = np.sin(omega) / (2 * q)
    a = np.array([1 + alpha, -2 * np.cos(omega), 1 - alpha])
    return np.r_[a[::-1], a] / a[0]


def bank(rows):
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def peq_bank(parameters, sample_rate):
    rows, details = [], []
    for log_f, log_q, gain in np.asarray(parameters).reshape(-1, 3):
        q = float(np.exp(log_q))
        rows.append(peq("peak", (log_f, q, gain), sample_rate))
        details.append({"type": "peak", "frequency_hz": float(np.exp(log_f)), "q": q, "gain_db": float(gain)})
    return bank(rows), details


def boost_decay_ms(parameters, sample_rate):
    """Return the longest 20 dB pole decay estimate among positive PEQs."""
    values = np.asarray(parameters).reshape(-1, 3)
    boosted = values[values[:, 2] > 1e-7]
    if not len(boosted):
        return 0.0
    log_hz, log_q, gain = boosted.T
    omega = 2 * np.pi * np.exp(log_hz) / sample_rate
    alpha = np.sin(omega) / (2 * np.exp(log_q) * 10 ** (gain / 40))
    a1 = -2 * np.cos(omega) / (1 + alpha)
    a2 = (1 - alpha) / (1 + alpha)
    discriminant = a1 ** 2 - 4 * a2
    real_radius = (abs(a1) + np.sqrt(np.maximum(discriminant, 0))) / 2
    radius = np.where(discriminant >= 0, real_radius, np.sqrt(np.maximum(a2, 0))).max()
    return float(-1000 * np.log(10) / (sample_rate * np.log(max(radius, 1e-15))))


@dataclass
class Layout:
    delay: int
    polarity: int
    all_pass: list
    peq: slice


class Fit:
    def __init__(self, config, model):
        self.model = model
        self.z = model.z
        self.roles = list(config["subwoofers"])
        self.channels = channel_numbers(config["subwoofers"], self.roles, 4)
        self.phase_bounds, self.peq_bounds, self.layouts = [], [], []
        settings = model.settings
        apf = settings["all_pass"]
        sample_rate = model.sample_rate
        apf_f = tuple(np.log(checked_bounds(apf["frequency_hz"], "all-pass frequency", 1, sample_rate / 2 - 1)))
        apf_q = tuple(np.log(checked_bounds(apf["q"], "all-pass Q", 0.01)))
        self.shared_count = settings["shared"]["peq_count"]
        self.shared_gain_bounds = checked_bounds(settings["shared"]["gain_db"], "shared gain", -72, 12)
        self.shared_bounds = peq_bounds(settings["shared"]["peq"], sample_rate)
        self.shared_limit = peq_limit(settings["shared"]["peq"], sample_rate)
        self.output_limit = peq_limit(settings["output_peq"], sample_rate)
        self.boost_decay_limit = settings.get("max_boost_decay_20db_ms")
        if self.boost_decay_limit is not None and (
            not np.isfinite(self.boost_decay_limit) or self.boost_decay_limit <= 0
        ):
            raise ValueError("max_boost_decay_20db_ms must be a positive, finite number")
        output_bounds = peq_bounds(settings["output_peq"], sample_rate)
        if type(self.shared_count) is not int or self.shared_count < 0:
            raise ValueError("Shared PEQ count must be a nonnegative integer")
        delay_bounds = []
        for role in self.roles:
            spec = config["subwoofers"][role]
            delay = len(self.phase_bounds)
            interval = checked_bounds(spec["delay_ms"], f"{role} delay", -80, 80)
            self.phase_bounds.append(interval)
            delay_bounds.append(interval)
            positions = []
            for order in spec["all_pass_orders"]:
                if type(order) is not int or order not in (1, 2):
                    raise ValueError("All-pass sections must be order 1 or 2")
                positions.append((order, len(self.phase_bounds)))
                self.phase_bounds.append(apf_f)
                if order == 2:
                    self.phase_bounds.append(apf_q)
            count = spec["peq_count"]
            if type(count) is not int or count < 0 or self.shared_count + len(positions) + count > 10:
                raise ValueError(f"{role} exceeds the Flex output PEQ capacity of 10 sections or has an invalid count")
            if spec["polarity"] not in (-1, 1):
                raise ValueError(f"{role} polarity must be 1 or -1")
            offset = len(self.peq_bounds)
            self.peq_bounds.extend(output_bounds * count)
            self.layouts.append(Layout(delay, spec["polarity"], positions, slice(offset, len(self.peq_bounds))))
        if (0, 0) not in delay_bounds:
            raise ValueError("Fix one subwoofer's relative delay to [0, 0] as the timing anchor")
        if any(high - low > 80 for i, (_, high) in enumerate(delay_bounds)
               for j, (low, _) in enumerate(delay_bounds) if i != j):
            raise ValueError("Relative delay limits must fit in the Flex's 80 ms physical delay span")

    def eq_margin(self, banks, gain_limit, parameters):
        gain_margin = peq_margin(banks, gain_limit)
        if self.boost_decay_limit is None:
            return gain_margin
        decay_margin = self.boost_decay_limit - boost_decay_ms(parameters, self.model.sample_rate)
        return min(gain_margin, decay_margin)

    def paths(self, phase, output_peqs, *, deploy=False):
        delays = np.asarray([phase[layout.delay] for layout in self.layouts])
        if deploy:
            delays = np.round(delays - min(delays), 2)
        electrical, banks, details = [], [], []
        for delay, layout in zip(delays, self.layouts):
            sections, filters = [], []
            for order, index in layout.all_pass:
                hz = float(np.exp(phase[index]))
                q = float(np.exp(phase[index + 1])) if order == 2 else None
                sections.append(all_pass(order, hz, q, self.model.sample_rate))
                filters.append({"type": "all_pass", "order": order, "frequency_hz": hz, "q": q})
            output, output_details = peq_bank(output_peqs[layout.peq], self.model.sample_rate)
            sos = np.vstack((bank(sections), output))
            path = transfer(sos, self.z) * layout.polarity
            path *= np.exp(-2j * np.pi * self.model.frequency * delay / 1000)
            electrical.append(path)
            banks.append(sos)
            details.append(filters + output_details)
        return np.asarray(electrical), banks, details, delays

    def restricted_phase_bounds(self, stage_one):
        movement = self.model.settings["stage_2_movement"]
        delay_range = checked_bounds([0, movement["delay_ms"]], "stage 2 delay movement")[1]
        f_fraction = checked_bounds([0, movement["all_pass_frequency_percent"]],
                                    "stage 2 frequency movement", 0, 99)[1] / 100
        q_range = checked_bounds([0, movement["all_pass_q"]], "stage 2 Q movement")[1]
        restricted = list(self.phase_bounds)

        def narrow(index, low, high):
            original_low, original_high = self.phase_bounds[index]
            restricted[index] = max(original_low, low), min(original_high, high)

        for layout in self.layouts:
            index = layout.delay
            delay = stage_one[index]
            narrow(index, delay - delay_range, delay + delay_range)
            for order, index in layout.all_pass:
                hz = stage_one[index]
                narrow(index, hz + np.log1p(-f_fraction), hz + np.log1p(f_fraction))
                if order == 2:
                    q = np.exp(stage_one[index + 1])
                    narrow(index + 1, np.log(max(q - q_range, 0.01)), np.log(q + q_range))
        return restricted


def neutral_peqs(bounds):
    result = np.mean(np.asarray(bounds).reshape(-1, 3, 2), axis=2)
    result[:, 2] = 0
    return result.ravel()


def search(objective, bounds, initial, seed, iterations, *, constraint=None):
    if type(iterations) is not int or iterations < 0:
        raise ValueError("Iteration budgets must be nonnegative integers")
    bounds = np.asarray(bounds, dtype=float)
    start = np.clip(initial, bounds[:, 0], bounds[:, 1])
    free = bounds[:, 0] != bounds[:, 1]
    if not free.any():
        return start, {"global_iterations": 0, "local_iterations": 0, "score_evaluations": 1,
                       "constraint_evaluations": 0}, float(objective(start))
    calls = [0, 0]

    def full(values):
        candidate = start.copy()
        candidate[free] = values
        return candidate

    def score(values):
        calls[0] += 1
        return objective(full(values))

    def remaining(values):
        calls[1] += 1
        return constraint(full(values))

    limits = bounds[free]
    best = start[free].copy()
    best_score = score(best)
    if constraint and remaining(best) < -1e-8:
        best_score = np.inf
    constraints = (NonlinearConstraint(remaining, 0, np.inf),) if constraint else ()

    def keep(candidate):
        nonlocal best, best_score
        if not constraint or remaining(candidate) >= -1e-8:
            value = score(candidate)
            if value < best_score:
                best, best_score = candidate.copy(), value

    global_result = differential_evolution(score, limits, x0=best, rng=np.random.default_rng(seed),
                                           maxiter=iterations, popsize=7, constraints=constraints,
                                           polish=False, tol=0.0003)
    keep(global_result.x)
    # Work in units of each parameter's allowed range for finite differences.
    low, high = limits.T

    def unscale(unit):
        return low + unit * (high - low)

    def unit_score(unit):
        return score(unscale(unit))

    local = minimize(unit_score, (best - low) / (high - low), method="SLSQP",
                     bounds=[(0, 1)] * len(best),
                     constraints=[{"type": "ineq", "fun": lambda x: remaining(unscale(x))}] if constraint else (),
                     options={"maxiter": 280, "ftol": 1e-9, "eps": 1e-5})
    keep(np.clip(unscale(local.x), low, high))
    return full(best), {"global_iterations": int(global_result.nit), "local_iterations": int(local.nit),
                        "score_evaluations": calls[0], "constraint_evaluations": calls[1]}, float(best_score)


def spl_loss_rms(loss, weights, mask):
    # Average the dB loss across seats at each frequency before taking RMS.
    return float(rms(weights @ loss[:, mask]))


def level_trim(levels, model, bounds, *, deploy=False):
    gain = model.settings["reference_level_db"] - levels[model.mlp, model.response].mean()
    if deploy:
        limits = np.ceil(bounds[0] * 10) / 10, np.floor(bounds[1] * 10) / 10
        if limits[0] > limits[1]:
            raise ValueError("Shared gain limits must include a 0.1 dB entry")
        return float(np.clip(np.round(gain, 1), *limits))
    return float(np.clip(gain, *bounds))


def optimize(fit):
    model, settings = fit.model, fit.model.settings
    budgets, seed = settings["iterations"], settings["seed"]
    allowed = checked_bounds([0, settings["allowed_spl_penalty_increase_db"]], "SPL penalty allowance")[1]
    neutral = neutral_peqs(fit.peq_bounds)
    phase_size = len(fit.phase_bounds)
    gains = fit.shared_gain_bounds

    def penalty(paths, summed):
        return spl_loss_rms(model.penalty_loss(paths, summed), model.weights, model.spl_band)

    def phase_loss(candidate):
        paths = fit.paths(candidate, neutral)[0]
        return penalty(paths, model.sum_pressure(paths))

    phase, phase_stats, _ = search(phase_loss, fit.phase_bounds, np.mean(fit.phase_bounds, axis=1),
                                   seed, budgets["stage_1"])
    stage_one = fit.paths(phase, neutral, deploy=True)[0]
    cap = penalty(stage_one, model.sum_pressure(stage_one)) + allowed
    # Both SLSQP callbacks examine the same candidate. Cache only that state.
    last = {}

    def evaluate(candidate):
        if not np.array_equal(last.get("x"), candidate):
            paths, banks, _, _ = fit.paths(candidate[:phase_size], candidate[phase_size:])
            summed = model.sum_pressure(paths)
            levels = spl(summed)
            trim = level_trim(levels, model, gains)
            last.update(x=candidate.copy(), objective=model.score((levels + trim)[:, model.response]),
                        remaining=min(cap - penalty(paths, summed),
                                      fit.eq_margin(banks, fit.output_limit, candidate[phase_size:])))
        return last

    start = np.r_[phase, neutral]
    picked, response_stats, _ = search(lambda x: evaluate(x)["objective"],
                                       fit.restricted_phase_bounds(phase) + fit.peq_bounds,
                                       start, seed + 1, budgets["stage_2"],
                                       constraint=lambda x: evaluate(x)["remaining"])
    # Check the actual Flex delay settings. If quantization consumes the last
    # fraction of the margin, move back into the feasible set toward stage 1.
    for fraction in (1, .999, .995, .99, .975, .95, .9, .8, .6, .4, .2, 0):
        candidate = start + fraction * (picked - start)
        stage_two, banks, filters, delays = fit.paths(candidate[:phase_size], candidate[phase_size:], deploy=True)
        summed = model.sum_pressure(stage_two)
        if (penalty(stage_two, summed) <= cap + 1e-8
                and fit.eq_margin(banks, fit.output_limit, candidate[phase_size:]) >= -1e-8):
            break
    levels = spl(summed)
    stage_two_gain = level_trim(levels, model, gains, deploy=True)
    stage_two = stage_two * 10 ** (stage_two_gain / 20)

    def shared_score(parameters):
        sections, _ = peq_bank(parameters, model.sample_rate)
        equalized = levels + spl(transfer(sections, fit.z))
        gain = level_trim(equalized, model, gains)
        return rms(equalized[model.mlp, model.response] + gain - settings["reference_level_db"])

    bounds = fit.shared_bounds * fit.shared_count
    shared_stats = {"global_iterations": 0, "local_iterations": 0, "score_evaluations": 0,
                    "constraint_evaluations": 0}
    shared, shared_filters = bank([]), []
    if bounds:
        def shared_margin(parameters):
            sections, _ = peq_bank(parameters, model.sample_rate)
            return fit.eq_margin([sections], fit.shared_limit, parameters)

        shared_parameters, shared_stats, _ = search(shared_score, bounds, neutral_peqs(bounds),
                                                   seed + 2, budgets["stage_3"],
                                                   constraint=shared_margin if (
                                                       fit.shared_limit or fit.boost_decay_limit is not None) else None)
        shared, shared_filters = peq_bank(shared_parameters, model.sample_rate)
    shared_transfer = transfer(shared, fit.z)
    gain = level_trim(levels + spl(shared_transfer), model, gains, deploy=True)
    after = summed * shared_transfer * 10 ** (gain / 20)
    # Ensure deployment rounding cannot worsen the stage-2 flatness result.
    if rms(spl(after)[model.mlp, model.response] - settings["reference_level_db"]) > (
            rms(levels[model.mlp, model.response] + stage_two_gain - settings["reference_level_db"]) + 1e-8):
        shared, shared_filters = bank([]), []
        shared_transfer = transfer(shared, fit.z)
        gain = stage_two_gain
    final = stage_two * shared_transfer * 10 ** ((gain - stage_two_gain) / 20)
    outputs = [
        {"name": role, "channel": channel, "delay_ms": float(delay), "gain_db": gain,
         "polarity": layout.polarity, "filters": detail,
         "sections": np.vstack((shared, individual))}
        for role, channel, delay, layout, detail, individual in
        zip(fit.roles, fit.channels, delays, fit.layouts, filters, banks)
    ]
    stages = {"1. Phase and delay": stage_one, "2. Seat consistency": stage_two, "3. Shared EQ": final}
    stats = {"1. Phase and delay": phase_stats, "2. Seat consistency": response_stats, "3. Shared EQ": shared_stats}
    return stages, outputs, shared_filters, stats, cap, fraction


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
BIQUAD_HEADER = re.compile(r"biquad(\d+)\s*,?\s*")
COEFFICIENT = re.compile(rf"(b0|b1|b2|a1|a2)\s*=\s*({NUMBER})\s*,?\s*")


def read_biquads(path):
    tokens = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    sections = []
    for offset in range(0, len(tokens), 6):
        header = BIQUAD_HEADER.fullmatch(tokens[offset])
        values = [COEFFICIENT.fullmatch(line) for line in tokens[offset + 1:offset + 6]]
        if (not header or int(header[1]) != len(sections) + 1 or not all(values)
                or [value[1] for value in values] != ["b0", "b1", "b2", "a1", "a2"]):
            raise ValueError(f"Invalid miniDSP bank at line {offset + 1} in {path}")
        b0, b1, b2, a1, a2 = (float(value[2]) for value in values)
        sections.append([b0, b1, b2, 1, -a1, -a2])
    result = bank(sections)
    biquad_text(result, 10, pad=False)
    return result


def comparison_outputs(config, fit, directory):
    if config["sample_rate_hz"] != fit.model.sample_rate:
        raise ValueError("The reference biquads and the fit must use the same sample rate")
    shared = read_biquads(directory / config["shared_peq"]["file"])
    outputs = []
    for role, channel in zip(fit.roles, fit.channels):
        output = config["subwoofers"][role]
        sections = read_biquads(directory / output["file"])
        if len(sections) + len(shared) > 10 or output["polarity"] not in (-1, 1):
            raise ValueError(f"Invalid saved comparison output for {role}")
        if not np.isfinite([output["delay_ms"], output["gain_db"]]).all():
            raise ValueError(f"Non-finite saved comparison settings for {role}")
        outputs.append({"name": role, "channel": channel, "sections": np.vstack((shared, sections)),
                        "gain_db": output["gain_db"], "delay_ms": output["delay_ms"],
                        "polarity": output["polarity"]})
    return outputs


def output_paths(outputs, frequency, sample_rate):
    z = np.exp(-2j * np.pi * frequency / sample_rate)
    return np.asarray([
        transfer(output["sections"], z) * np.exp(-2j * np.pi * frequency * output["delay_ms"] / 1000)
        * 10 ** (output["gain_db"] / 20) * output["polarity"]
        for output in outputs
    ])


def comparison_paths(config, fit, directory):
    return output_paths(comparison_outputs(config, fit, directory), fit.model.frequency,
                        fit.model.sample_rate)


def evaluate(model, paths, response, spl_band):
    summed = model.sum_pressure(paths)
    levels = spl(summed)[:, response]
    penalty = model.penalty_loss(paths, summed)
    phase = model.phase_loss(paths, summed)
    span = np.ptp(levels, axis=0)
    mlp = levels[model.mlp]
    return {
        "score_db": float(model.score(levels)),
        "seat_variation_rms_db": float(model.spread(levels)),
        "mlp_target_rms_db": float(rms(mlp - model.settings["reference_level_db"])),
        "mlp_shape_rms_db": float(rms(mlp - mlp.mean())),
        "spl_penalty_proxy_db": spl_loss_rms(penalty, model.weights, spl_band),
        "phase_only_loss_rms_db": spl_loss_rms(phase, model.weights, spl_band),
        "seat_spread_p95_db": float(np.percentile(span, 95)),
        "worst_seat_spread_db": float(span.max()),
        "worst_seat_spread_hz": float(model.frequency[response][span.argmax()]),
        "seats": {
            seat: {"mean_spl_db": float(curve.mean()), "target_rms_db": float(rms(curve - model.settings["reference_level_db"])),
                   "min_spl_db": float(curve.min()), "min_spl_hz": float(model.frequency[response][curve.argmin()])}
            for seat, curve in zip(model.seats, levels)
        },
    }


def input_files(config):
    for index, seat in enumerate(config["measurement_sets"], 1):
        for channel, role in enumerate(config["subwoofers"], 1):
            yield seat["subs"][role], f"measurement-{index}/sub-{channel}"
    if "comparison" in config:
        yield config["comparison"]["shared_peq"], "comparison/shared"
        for channel, role in enumerate(config["subwoofers"], 1):
            yield config["comparison"]["subwoofers"][role], f"comparison/sub-{channel}"


def fit_sub_alignment(config, directory, revision=None):
    model = Model.from_config(config, directory)
    fit = Fit(config, model)
    raw = np.ones_like(model.measured[0])
    variants = {"Before": raw}
    if "comparison" in config:
        reference_name = config["comparison"]["name"]
        if reference_name in ("Before", "1. Phase and delay", "2. Seat consistency", "3. Shared EQ"):
            raise ValueError("Choose a unique name for the saved comparison")
        variants[reference_name] = comparison_paths(config["comparison"], fit, directory)
    stages, outputs, shared, stats, cap, kept_fraction = optimize(fit)
    variants.update(stages)
    report = {
        "run": revision,
        "sample_rate_hz": model.sample_rate,
        "seat_weights": dict(zip(model.seats, model.weights.tolist())),
        "main_listening_position": model.seats[model.mlp],
        "target_spl_db": model.settings["reference_level_db"],
        "response_range_hz": model.settings["response_range_hz"],
        "spl_range_hz": model.settings["spl_range_hz"],
        "spl_penalty_method": "rms_of_seat_weighted_db_loss",
        "smoothing_octaves": config.get("report", {}).get("smoothing_octaves", 0),
        "spl_penalty_cap_db": cap,
        "stage_2_fraction_after_delay_rounding": kept_fraction,
        "metrics": {name: evaluate(model, path, model.response, model.spl_band)
                    for name, path in variants.items()},
        "stages": stats,
        "shared_filters": shared,
        "outputs": outputs,
        "comparison": config.get("comparison"),
    }
    if fit.boost_decay_limit is not None:
        details = shared + [item for output in outputs for item in output["filters"] if item["type"] == "peak"]
        values = [(np.log(item["frequency_hz"]), np.log(item["q"]), item["gain_db"]) for item in details]
        report["boost_decay"] = {
            "limit_ms": fit.boost_decay_limit,
            "longest_20db_pole_decay_ms": boost_decay_ms(values, model.sample_rate),
        }
    additional_range = config.get("report", {}).get("additional_range_hz")
    if additional_range is not None:
        report["additional_range_hz"] = additional_range
        report["additional_metrics"] = {name: evaluate(model, path, model.additional, model.additional)
                                        for name, path in variants.items()}
    return model, variants, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/sub-alignment.html"))
    args = parser.parse_args()
    if args.output.suffix != ".html":
        parser.error("--output must end in .html")
    # Fix the plotting backend before importing the reporting module.
    os.environ.setdefault("MPLBACKEND", "Agg")
    from sub_report import write_sub_report

    with capture_run(args.config, args.output, Path(__file__).name, input_files=input_files,
                     source_files=(*SOURCE_FILES, "sub_optimizer.py", "sub_report.py")) as (snapshot, output, revision):
        config = json.loads(snapshot.read_text(encoding="utf-8"))
        model, variants, report = fit_sub_alignment(config, snapshot.parent, revision)
        write_sub_report(output, report, model, variants)
    print(output)


if __name__ == "__main__":
    main()
