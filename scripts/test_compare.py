"""Regression tests for the shared Windows and Android comparison logic."""
import unittest

from android_compare import compare_pair


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.engine = dict(engine="PocketNPU", prompt_tokens=5, stop="eos",
                           text="hello", generated_tokens=3, requested_output=8,
                           pair=1, decode_tps=12)
        self.ref = dict(engine="llama.cpp", prompt_tokens=5, decode_steps=3,
                        text="hello [end of text]", decode_tps=10)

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
