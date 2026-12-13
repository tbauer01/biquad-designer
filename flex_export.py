"""Serialize fitted second-order sections for miniDSP Flex Advanced mode."""

import numpy as np

IDENTITY_SECTION = (1, 0, 0, 1, 0, 0)
COEFFICIENT_NAMES = ("b0", "b1", "b2", "a1", "a2")


def biquad_text(sections, slots, *, pad):
    if len(sections) > slots or (not pad and len(sections) == 0):
        raise ValueError(f"Expected a nonempty bank of at most {slots} biquads, or an empty padded bank")
    if pad:
        padding = np.tile(IDENTITY_SECTION, (slots - len(sections), 1))
        sections = np.vstack((sections, padding))

    lines = []
    for index, section in enumerate(sections, 1):
        if not np.isfinite(section).all() or section[3] == 0:
            raise ValueError(f"Biquad {index} has invalid coefficients")
        b0, b1, b2, _, a1, a2 = section / section[3]
        if np.any(np.abs(np.roots([1, a1, a2])) >= 1):
            raise ValueError(f"Biquad {index} is unstable")
        lines.append(f"biquad{index}")
        for name, value in zip(COEFFICIENT_NAMES, (b0, b1, b2, -a1, -a2)):
            # Keep exact decimal round-trip precision without exponent notation.
            number = np.format_float_positional(value, trim="-") if value else "0"
            lines.append(f"{name}={number}")
    return ",\n".join(lines) + "\n"


def channel_numbers(mapping, roles, capacity):
    numbers = [mapping[role]["channel"] for role in roles]
    if (any(type(number) is not int or not 1 <= number <= capacity for number in numbers)
            or len(set(numbers)) != len(numbers)):
        raise ValueError(f"Expected distinct Flex channel numbers from 1 through {capacity}")
    return numbers


def write_banks(files):
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="ascii")


def export_flex(config, result, report_path):
    sample_rate = result.model["sample_rate"]
    if config["device"]["profile"] != "flex_non_dirac" or sample_rate not in (48000, 96000):
        raise ValueError("Flex biquad export requires the non-Dirac profile at 48 or 96 kHz")
    policy = config.get("export", {}).get("unused_input_peq_slots", "fill_with_identity")
    if policy not in ("fill_with_identity", "preserve"):
        raise ValueError("unused_input_peq_slots must be fill_with_identity or preserve")
    pad_input = policy == "fill_with_identity"
    directory = report_path.with_name(report_path.stem + "-flex")
    inputs, outputs, files = {}, {}, {}
    main_roles = ("left", "right")
    output_roles = (*main_roles, "sub")

    for role, channel in zip(main_roles, channel_numbers(config["inputs"], main_roles, 2)):
        active = len(result.house_bank)
        path = None
        if active or pad_input:
            path = directory / f"input-{channel}-{role}-peq.txt"
            files[path] = biquad_text(result.house_bank, 10, pad=pad_input)
        inputs[role] = {
            "channel": channel,
            "peq_file": str(path.relative_to(report_path.parent)) if path else None,
            "active_biquads": active,
            "written_biquads": 10 if pad_input else active,
        }

    channels = channel_numbers(config["outputs"], output_roles, 4)
    for role, channel, sections in zip(output_roles, channels, result.crossover_banks):
        path = directory / f"output-{channel}-{role}-crossover.txt"
        files[path] = biquad_text(sections, 8, pad=True)
        gain_group = "sub" if role == "sub" else "main"
        outputs[role] = {
            "channel": channel,
            "crossover_file": str(path.relative_to(report_path.parent)),
            "active_biquads": len(sections),
            "written_biquads": 8,
            "gain_adjustment_db": result.report[f"{gain_group}_gain_db"],
            "added_delay_ms": result.report[f"{gain_group}_delay_ms"],
        }

    write_banks(files)
    return {
        "sample_rate_hz": sample_rate,
        "unused_input_peq_slots": policy,
        "inputs": inputs,
        "outputs": outputs,
    }


def export_system_flex(config, result, sub_outputs, report_path):
    sample_rate = result.model["sample_rate"]
    if config["device"]["profile"] != "flex_non_dirac" or sample_rate not in (48000, 96000):
        raise ValueError("Flex biquad export requires the non-Dirac profile at 48 or 96 kHz")
    roles = ("left", "right")
    directory = report_path.with_name(report_path.stem + "-flex")
    left, right, low = result.crossover_banks
    main_crossovers = [row[:result.model["order"] // 2] for row in (left, right)]
    files, inputs, outputs = {}, {}, {}

    def add_bank(port, channel, name, destination, sections, slots):
        path = directory / f"{port}-{channel}-{name}-{destination}.txt"
        files[path] = biquad_text(sections, slots, pad=True)
        return path.relative_to(report_path.parent).as_posix()

    def add_output(name, channel, filters, crossover, gain, delay, polarity, sources):
        if not -72 <= gain <= 12 or not 0 <= delay <= 80 or polarity not in (-1, 1):
            raise ValueError(f"Output {channel} exceeds Flex gain, delay or polarity limits")
        outputs[name] = {
            "channel": channel, "sources": sources, "gain_db": gain, "delay_ms": delay, "polarity": polarity,
            "peq_file": add_bank("output", channel, name, "peq", filters, 10),
            "crossover_file": add_bank("output", channel, name, "crossover", crossover, 8),
            "active_peq_biquads": len(filters), "active_biquads": len(crossover), "written_biquads": 8,
        }

    for role, input_channel, output_channel, filters, crossover in zip(
        roles, channel_numbers(config["inputs"], roles, 2), channel_numbers(config["outputs"], roles, 4),
        result.main_banks, main_crossovers,
    ):
        inputs[role] = {
            "channel": input_channel,
            "peq_file": add_bank("input", input_channel, role, "peq", result.house_bank, 10),
            "active_biquads": len(result.house_bank), "written_biquads": 10,
        }
        add_output(role, output_channel, filters, crossover, round(result.report["main_gain_db"], 2),
                   round(result.report["main_delay_ms"], 2), 1, [role])
    for sub in sub_outputs:
        channel = sub["channel"]
        add_output(f"sub-{channel}", channel, sub["sections"], low,
                   round(sub["gain_db"] + result.report["sub_gain_db"], 2),
                   round(sub["delay_ms"] + result.report["sub_delay_ms"], 2), sub["polarity"],
                   list(roles))

    write_banks(files)
    return {"sample_rate_hz": sample_rate, "settings_mode": "absolute", "inputs": inputs,
            "outputs": dict(sorted(outputs.items(), key=lambda item: item[1]["channel"]))}
