"""Regression tests for equal-work three-way comparisons."""
import unittest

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
