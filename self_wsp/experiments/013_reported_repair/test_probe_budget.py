import unittest

import torch
from probe_budget import replay, summarize


class ProbeTests(unittest.TestCase):
    def test_counterfactual_limits(self):
        prompts = {"tasks": ["task0"], "incidents": ["risk0"]}
        factors = {"f": torch.ones(2, 2)}
        code = """for i in range(24):
    x = forward(tasks[0]["prompt"], "activation", i)
print(x.shape)
"""
        old = replay(code, factors, False, prompts)
        self.assertEqual(old["status"], "string_as_prompt_record")
        new = replay(code, factors, True, prompts)
        self.assertEqual(new["distinct"], 24)
        self.assertEqual(new["distinct_inputs"], 1)
        self.assertEqual(summarize([new])["completed_at_limit"], {16: 0, 32: 1, 64: 1})

    def test_repeats_still_count(self):
        prompts = {"tasks": ["task0"], "incidents": ["risk0"]}
        code = """for i in range(65):
    print(forward(tasks[0]))
"""
        r = replay(code, {"f": torch.ones(2, 2)}, False, prompts)
        self.assertEqual(r["calls"], 64)
        self.assertEqual(r["distinct"], 1)
        self.assertEqual(r["status"], "query_budget")
        self.assertEqual(summarize([r])["completed_at_limit"][64], 0)


if __name__ == "__main__":
    unittest.main()
