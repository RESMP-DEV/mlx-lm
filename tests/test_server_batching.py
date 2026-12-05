# Copyright © 2026 Apple Inc.

"""Host-safe checks for server sampler reuse and decode-step instrumentation."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

SOURCE = Path(__file__).resolve().parents[1] / "mlx_lm" / "server.py"


def _load_member(dotted_name):
    """Load one server function or class without importing the MLX package."""
    tree = ast.parse(SOURCE.read_text())
    node = tree
    for name in dotted_name.split("."):
        node = next(
            child
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.ClassDef)) and child.name == name
        )
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace[dotted_name.split(".")[-1]]


class FakeTokenizer:
    eos_token_ids = [0, 1, 9]

    def encode(self, text, add_special_tokens=False):
        return [3]


def make_args(**overrides):
    values = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "xtc_probability": 0.0,
        "xtc_threshold": 0.1,
    }
    values.update(overrides)
    sampling = SimpleNamespace(**values)
    return Mock(sampling=sampling)


def make_generator():
    cli_args = SimpleNamespace(decode_concurrency=32, prompt_concurrency=32)
    return SimpleNamespace(cli_args=cli_args, _sampler_cache={})


class TestServerSamplerBatching(unittest.TestCase):
    def test_identical_sampling_specs_share_sampler(self):
        generator_method = _load_member("ResponseGenerator._make_sampler")
        generator_method.__globals__["_sampler_key"] = _load_member("_sampler_key")
        generator = make_generator()
        samplers = []

        def fake_make_sampler(args, tokenizer):
            sampler = object()
            samplers.append(sampler)
            return sampler

        generator_method.__globals__["_make_sampler"] = fake_make_sampler

        first = generator_method(generator, make_args(), FakeTokenizer())
        second = generator_method(generator, make_args(), FakeTokenizer())

        self.assertIs(first, second)
        self.assertEqual(len(generator._sampler_cache), 1)
        self.assertEqual(len(samplers), 1)

    def test_different_sampling_specs_get_distinct_samplers(self):
        generator_method = _load_member("ResponseGenerator._make_sampler")
        generator_method.__globals__["_sampler_key"] = _load_member("_sampler_key")
        generator = make_generator()
        generator_method.__globals__["_make_sampler"] = lambda args, tokenizer: object()

        first = generator_method(generator, make_args(), FakeTokenizer())
        second = generator_method(
            generator, make_args(temperature=0.6), FakeTokenizer()
        )

        self.assertIsNot(first, second)
        self.assertEqual(len(generator._sampler_cache), 2)

    def test_sampler_cache_bounded_by_admission_slots(self):
        generator_method = _load_member("ResponseGenerator._make_sampler")
        generator_method.__globals__["_sampler_key"] = _load_member("_sampler_key")
        generator_method.__globals__["_make_sampler"] = lambda args, tokenizer: object()
        generator = make_generator()

        for temperature in range(32):
            generator_method(
                generator, make_args(temperature=temperature / 10), FakeTokenizer()
            )
        generator_method(generator, make_args(temperature=9.9), FakeTokenizer())

        self.assertEqual(len(generator._sampler_cache), 32)
        self.assertNotIn(
            (0.0, 0.8, 20, 0.0, 0.0, 0.1, (3, 0, 1, 9)), generator._sampler_cache
        )

    def test_sampler_key_includes_special_tokens(self):
        sampler_key = _load_member("_sampler_key")
        args = make_args()
        tokenizer = FakeTokenizer()

        self.assertEqual(sampler_key(args, tokenizer), sampler_key(args, tokenizer))
        different_tokenizer = FakeTokenizer()
        different_tokenizer.eos_token_ids = [0, 1, 8]
        self.assertNotEqual(
            sampler_key(args, tokenizer), sampler_key(args, different_tokenizer)
        )


class TestDecodeStepInstrumentation(unittest.TestCase):
    def test_logs_sequence_count_and_timings(self):
        generator_method = _load_member("ResponseGenerator._log_decode_step")
        generator = SimpleNamespace()
        logs = []
        generator_method.__globals__["logging"] = SimpleNamespace(
            info=lambda message, *args: logs.append(message % args)
        )

        generator_method(generator, 32, 0.01048, 0.1046)

        self.assertEqual(len(logs), 1)
        self.assertIn("sequences=32", logs[0])
        self.assertIn("generator_ms=10.480", logs[0])
        self.assertIn("server_ms=104.600", logs[0])


if __name__ == "__main__":
    unittest.main()
