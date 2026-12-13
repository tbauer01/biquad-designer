import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from flex_export import export_system_flex
from optimizer import Alignment, FitResult, coherent_stereo, pair_sums, peq, transfer
from sub_optimizer import boost_decay_ms, read_biquads
from system_design import comparison_bridge, constrained_crossover


class SystemDesignTest(unittest.TestCase):
    def test_common_sub_routing_for_single_and_centered_inputs(self):
        branches = np.array([[1 + 1j], [1 - 1j], [-1j]])
        np.testing.assert_allclose(pair_sums(branches).ravel(), [1, 1 - 2j])
        np.testing.assert_allclose(coherent_stereo(branches), [2 - 2j])

    def test_comparison_bridge_recovers_the_level_and_timing_offset(self):
        frequency = np.geomspace(25, 200, 300)
        predicted = np.exp(0.01j * frequency)
        expected = 10 ** (-1.8 / 20) * np.exp(-2j * np.pi * frequency * 0.62 / 1000)
        bridge, metrics = comparison_bridge(frequency, expected * predicted, predicted, (55, 125))
        np.testing.assert_allclose(bridge, expected, atol=1e-6)
        self.assertAlmostEqual(metrics["gain_db"], -1.8)
        self.assertAlmostEqual(metrics["delay_ms"], 0.62, places=5)

    def test_decay_flags_the_narrow_sub_boost(self):
        values = [np.log(20.7), np.log(15.6), 7.8]
        section = peq("peak", (values[0], 15.6, values[2]), 96000)
        radius = abs(np.roots(section[3:])).max()
        expected = -1000 * np.log(10) / (96000 * np.log(radius))
        decay = boost_decay_ms(values, 96000)
        self.assertAlmostEqual(decay, expected, places=6)
        self.assertGreater(decay, 250)
        self.assertEqual(boost_decay_ms([values[0], values[1], -values[2]], 96000), 0)

    def test_relative_trim_stays_within_every_sub_output_limit(self):
        gain = {"enabled": True, "optimize": True, "bounds": [-24, 12]}
        delay = {"enabled": True, "optimize": True, "bounds": [0, 30]}
        config = {"blocks": {"sub_gain": gain, "sub_delay": delay}}
        outputs = [{"gain_db": 9.5, "delay_ms": 0}, {"gain_db": -7, "delay_ms": 75.49}]
        limits = constrained_crossover(config, outputs)["blocks"]
        self.assertEqual(limits["sub_gain"]["bounds"], [-24, 2.5])
        self.assertEqual(limits["sub_delay"]["bounds"], [0, 4.51])
        self.assertEqual(gain["bounds"], [-24, 12])

    def test_export_separates_room_eq_and_shared_crossovers(self):
        mapping = {"right": {"channel": 1}, "left": {"channel": 2}}
        config = {"device": {"profile": "flex_non_dirac"}, "inputs": mapping, "outputs": mapping}
        rate = 96000
        identity = np.empty((0, 6))
        peak = peq("peak", (np.log(100), 2, -4), rate).reshape(1, 6)
        result = FitResult(
            {"sample_rate": rate, "order": 8, "sub_order": 4}, Alignment(85, 90, -3, 4),
            [peak, identity], identity,
            {"main_gain_db": 0, "main_delay_ms": 0, "sub_gain_db": -3, "sub_delay_ms": 4},
        )
        subs = [
            {"channel": 3, "sections": peak, "gain_db": -4, "delay_ms": 2, "polarity": -1},
            {"channel": 4, "sections": identity, "gain_db": -8, "delay_ms": 5, "polarity": 1},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory)
            exported = export_system_flex(config, result, subs, path / "fit.json")
            outputs = exported["outputs"]
            left = outputs["left"]
            right = outputs["right"]
            left_xo = read_biquads(path / left["crossover_file"])
            right_xo = read_biquads(path / right["crossover_file"])
            np.testing.assert_array_equal(left_xo, right_xo)
            bank = read_biquads(path / left["peq_file"])
            z = np.exp(-2j * np.pi * np.geomspace(20, 500, 180) / rate)
            np.testing.assert_allclose(transfer(np.vstack((bank, left_xo)), z),
                                       transfer(result.crossover_banks[0], z))
            self.assertEqual(len(bank), 10)
            self.assertEqual(len(left_xo), 8)
            self.assertEqual((outputs["sub-3"]["gain_db"], outputs["sub-3"]["delay_ms"],
                              outputs["sub-3"]["polarity"]), (-7, 6, -1))
            self.assertEqual(outputs["sub-4"]["sources"], ["left", "right"])
            self.assertEqual(exported["settings_mode"], "absolute")


if __name__ == "__main__":
    unittest.main()
