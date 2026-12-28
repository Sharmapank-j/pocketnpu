"""Regression tests for equal-work three-way comparisons."""
import unittest
from unittest.mock import patch

import android_compare as android

from compare_revisions import checked_group, summarize


class RevisionChecks(unittest.TestCase):
    def setUp(self):
        run = dict(engine="PocketNPU", ids=[1, 2, 3], prompt_tokens=5, stop="max_tokens",
                   text="ok", requested_output=3, generated_tokens=3, pair=1,
                   decode_tps=12, prefill_tps=25, command=["private/path"])
        self.runs = dict(baseline=run, candidate=dict(run, decode_tps=15))
        self.runs["llama.cpp"] = dict(engine="llama.cpp", prompt_tokens=5, text="ok",
                                      decode_steps=2, prefill_tps=20, decode_tps=10)

    def test_good_group_omits_text_and_commands(self):
        group = checked_group(self.runs)
        self.assertTrue(group["accepted"])
        self.assertEqual(summarize([group])["decode_tps"]["differences_pct"],
                         {"baseline": 25, "llama.cpp": 50})
        for r in group["runs"].values():
            self.assertTrue({"ids", "text", "command"}.isdisjoint(r))

    def test_warm_admission_and_cooling(self):
        base = dict(battery_deci_c=410, cpu6_cap_khz=1401600, android_thermal_status=0)
        self.assertTrue(android.warm_ready(base))
        for change in (dict(battery_deci_c=411), dict(battery_deci_c=0),
                       dict(android_thermal_status=1), dict(cpu6_cap_khz=0)):
            self.assertFalse(android.warm_ready(dict(base, **change)))
        with patch.object(android, "warm_state", side_effect=[dict(base, battery_deci_c=420), base]), \
                patch.object(android.time, "sleep") as pause:
            self.assertEqual(android.warm_start("device"), base)
            pause.assert_called_once_with(12)

    def test_warm_samples_and_command_separation(self):
        args = ["llama", "a; echo quoted"]
        with patch.object(android, "shell", return_value=("ok", "__PNPU_WARM_1401600_419__")) as run:
            out, err, timing = android.warm_trial("device", args)
            self.assertEqual(run.call_args.args[1][-2:], args)
            self.assertEqual((out, err), ("ok", ""))
            self.assertEqual(timing["battery_samples_deci_c"], [419])
        for marker in ("", "__PNPU_WARM_2208000_420__", "__PNPU_WARM_0_411__"):
            with patch.object(android, "shell", return_value=("ok", marker)):
                with self.assertRaises(RuntimeError):
                    android.warm_trial("device", args)

    def test_warm_readings_required(self):
        readings = [("  temperature: 409\n", ""), ("Thermal Status: 0\n", ""), ("1651200", "")]
        with patch.object(android, "shell", side_effect=readings):
            self.assertEqual(android.warm_state("device")["battery_deci_c"], 409)
        with patch.object(android, "shell", side_effect=[("", ""), *readings[1:]]):
            with self.assertRaises(RuntimeError):
                android.warm_state("device")

    def test_same_text_different_ids(self):
        self.runs["candidate"]["ids"] = [1, 3, 2]
        self.assertIsNone(summarize([checked_group(self.runs)]))

    def test_rejects_different_work_and_text(self):
        good = checked_group(self.runs)
        self.runs["llama.cpp"]["decode_steps"] = 3
        self.assertIsNone(summarize([good, checked_group(self.runs)]))
        self.runs["llama.cpp"].update(decode_steps=2, text="different")
        self.assertIsNone(summarize([checked_group(self.runs)]))


if __name__ == "__main__":
    unittest.main()
