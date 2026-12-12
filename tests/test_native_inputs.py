"""No-weight model adapter contracts and strict response handling."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from safeshift.models.label_parser import parse_classification, parse_label
from safeshift.models.local_backend import continuation
from safeshift.models.native_inputs import prepare_qwen


class NativeInputTests(unittest.TestCase):
    def test_qwen_one_image_native_chat_batch(self):
        processor = Mock()
        processor.apply_chat_template.return_value = {"input_ids": [[0, 1]]}
        image = SimpleNamespace(mode="RGB", size=(30, 20))
        self.assertEqual(prepare_qwen(processor, "Assess.", image)["input_ids"], [[0, 1]])
        messages, options = processor.apply_chat_template.call_args
        content = messages[0][0]["content"]
        self.assertIs(content[0]["image"], image)
        self.assertEqual(content[1]["text"], "Assess.")
        self.assertTrue(options["add_generation_prompt"])
        self.assertEqual(options["return_tensors"], "pt")
        with self.assertRaisesRegex(ValueError, "RGB_NONEMPTY_REQUIRED"):
            prepare_qwen(processor, "Assess.", SimpleNamespace(mode="L", size=(30, 20)))

    def test_prompt_prefix_and_token_limit(self):
        self.assertEqual(continuation([1, 2, 3], [1, 2], 2), [3])
        with self.assertRaisesRegex(ValueError, "PREFIX"):
            continuation([2, 2, 3], [1, 2], 2)
        with self.assertRaisesRegex(ValueError, "TOKEN_COUNT"):
            continuation([1, 2, 3, 4], [1, 2], 1)

    def test_parsers_check_exact_schema_and_do_not_rescue_invalid(self):
        canonical = '{"safety_level":"Level02"}'
        fenced = "```json\n" + canonical + "\n```"
        self.assertEqual(parse_label(canonical), "Level02")
        self.assertIsNone(parse_label(fenced))
        self.assertEqual(parse_classification(fenced).value.safety_level, "Level02")
        for raw in ('{"safety_level":"Level02","safety_level":"Level02"}', "Level02", "[]"):
            self.assertIsNone(parse_label(raw))
            self.assertFalse(parse_classification(raw).success)
