import unittest

from test_editor import REPAIR, build_editor, build_request
from thinking_probe import ExperimentalEditor, final_code


class ProbeTests(unittest.TestCase):
    def test_code_only(self):
        self.assertEqual(final_code("print(1)"), ("print(1)", False))
        self.assertEqual(final_code("<|channel>thought\n<channel|>print(2)"), ("print(2)", True))
        for text in ("", "<|channel>thought\n", "<|turn>user", "<|channel>thought\n<channel|>"):
            with self.assertRaises(ValueError):
                final_code(text)

    def test_repeated_calls_and_prompt(self):
        request = build_request("train01")
        request["forward"].return_value = ("first", "second")
        program = 'for i in range(32):\n    print(forward(incidents[0]["prompt"]))'
        e = build_editor(program, REPAIR)
        e.__class__ = ExperimentalEditor
        e.separated = 0
        result = e.run([request], 121)
        self.assertIsNone(result[0]["error"])
        request["forward"].assert_called_once()


if __name__ == "__main__":
    unittest.main()
