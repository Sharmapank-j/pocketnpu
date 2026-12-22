"""Regression tests for the shared Windows and Android comparison logic."""
import unittest
from unittest.mock import patch

from android_compare import compare_pair, sample_cpu6


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.engine = dict(engine="PocketNPU", prompt_tokens=5, stop="eos",
                           text="hello", generated_tokens=3, requested_output=8,
                           pair=1, decode_tps=12)
        self.ref = dict(engine="llama.cpp", prompt_tokens=5, decode_steps=3,
                        text="hello [end of text]", decode_tps=10)

    @patch("android_compare.shell")
    def test_sampler_keeps_prompt_separate_and_observes_mid_run_limit(self, shell):
        args = ["/path with spaces/cli", "-p", "quoted 'text' and $variable"]
        shell.return_value = ("answer", "__PNPU_CPU6_2208000__\n__PNPU_CPU6_1804800__\n"
                                        "timings\n__PNPU_CPU6_2208000__")
        stdout, stderr, caps = sample_cpu6("device", args)
        self.assertEqual(stdout, "answer")
        self.assertEqual(stderr.strip(), "timings")
        self.assertEqual(caps, [2208000, 1804800, 2208000])
        command = shell.call_args.args[1]
        self.assertEqual(command[4:], args)
        self.assertNotIn(args[-1], command[2])

    @patch("android_compare.shell")
    def test_sampler_requires_real_readings(self, shell):
        for log in ("", "__PNPU_CPU6_0__", "__PNPU_CPU6_2208000____PNPU_CPU6_unknown__"):
            shell.return_value = ("answer", log)
            with self.assertRaises(RuntimeError):
                sample_cpu6("device", ["cli"])

    def test_early_stop_keeps_the_raw_reference(self):
        result = compare_pair(self.ref, self.engine)
        self.assertTrue(result["matched_text"])
        self.assertTrue(result["matched_early_eos"])
        self.assertFalse(result["equal_full_workload"])
        self.assertEqual(result["decode_ratio"], 1.2)
        self.assertEqual(self.ref["text"], "hello [end of text]")

    def test_unmatched_stop_and_different_work(self):
        self.ref["decode_steps"] += 1
        result = compare_pair(self.engine, self.ref)
        self.assertFalse(result["matched_text"])
        self.assertIsNone(result["decode_ratio"])

    def test_literal_marker_at_limit(self):
        self.engine.update(stop="max_tokens", generated_tokens=8)
        self.ref["decode_steps"] = 7
        result = compare_pair(self.engine, self.ref)
        self.assertFalse(result["matched_text"])
        self.assertTrue(result["equal_full_workload"])
        self.assertFalse(result["matched_early_eos"])

    def test_marker_cannot_hide_a_different_token(self):
        self.ref["text"] = "hallo [end of text]"
        self.ref["prompt_tokens"] = 7
        result = compare_pair(self.engine, self.ref)
        self.assertEqual(result["first_difference"], 1)
        self.assertIsNone(result["decode_ratio"])


if __name__ == "__main__":
    unittest.main()
