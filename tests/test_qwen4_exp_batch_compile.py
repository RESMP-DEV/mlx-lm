# Copyright © 2026 Apple Inc.

"""Tests for batched compiled decode and the automatic PLE hash backend."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SOURCE = Path(__file__).resolve().parents[1] / "mlx_lm" / "models" / "qwen4_exp.py"

try:
    import mlx.core as mx
    import mlx.nn as nn

    from mlx_lm.models import qwen4_exp

    IMPORT_ERROR = None
except Exception as exc:  # Importing MLX can fail without a Metal backend.
    mx = None
    nn = None
    qwen4_exp = None
    IMPORT_ERROR = exc

METAL_REASON = "requires the Metal backend"
if IMPORT_ERROR is not None:
    METAL_REASON = f"{METAL_REASON}: {IMPORT_ERROR}"


def _load_function(dotted_name):
    """Compile one model function for tests that need no real arrays."""
    tree = ast.parse(SOURCE.read_text())
    node = tree
    for part in dotted_name.split("."):
        node = next(
            (
                child
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.ClassDef))
                and child.name == part
            ),
            None,
        )
        if node is None:
            raise AssertionError(f"{dotted_name} is not in {SOURCE}")
    namespace = {"Any": Any, "mx": SimpleNamespace(array=object)}
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace[dotted_name.split(".")[-1]]


class TestBatchCompileDispatch(unittest.TestCase):
    def test_decode_dispatch_supports_static_batches(self):
        uses_compiled = _load_function("_uses_compiled_decode")
        compiled = object()
        single = SimpleNamespace(shape=(1, 1, 8))
        batch = SimpleNamespace(shape=(32, 1, 8))
        extended = SimpleNamespace(shape=(32, 2, 8))

        self.assertFalse(uses_compiled(single, None))
        self.assertTrue(uses_compiled(single, compiled))
        self.assertTrue(uses_compiled(batch, compiled))
        self.assertFalse(uses_compiled(extended, compiled))


class TestAutoPLEHashBackend(unittest.TestCase):
    def test_auto_uses_mlx_for_each_batch_size(self):
        class FakeHash:
            hash_backend = "auto"

            def _mlx_gids(self, ids, previous):
                return ("mlx", ids.shape[0])

            def _host_gids(self, ids, previous):
                return ("host", ids.shape[0])

        gid = _load_function("NGramEmbedding._gid")
        ids = SimpleNamespace(shape=(32, 1))
        previous = object()

        self.assertEqual(gid(FakeHash(), ids, previous), ("mlx", 32))


class TestBatchedCompiledPaths(unittest.TestCase):
    """Checks that execute the selected compiled paths with real arrays."""

    @unittest.skipUnless(IMPORT_ERROR is None, METAL_REASON)
    def test_batched_moe_uses_the_compiled_path(self):
        args = qwen4_exp.TextArgs(
            hidden_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            prefused_moe=True,
        )
        moe = qwen4_exp.SparseMoeBlock(args)
        nn.quantize(moe, group_size=32, bits=4, mode="mxfp4")
        moe.compile_decode()
        x = mx.random.normal((32, 1, 64), dtype=mx.bfloat16)
        eager = moe._forward(x)
        compiled = moe(x)
        mx.eval(eager, compiled)
        self.assertTrue(bool(mx.allclose(eager, compiled, atol=2e-2).item()))

    @unittest.skipUnless(IMPORT_ERROR is None, METAL_REASON)
    def test_batched_gdn_output_uses_the_compiled_path(self):
        args = qwen4_exp.TextArgs(
            hidden_size=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
        )
        gdn = qwen4_exp.GatedDeltaNet(args)
        nn.quantize(gdn, group_size=32, bits=4, mode="mxfp4")
        gdn.compile_decode()
        out = mx.random.normal((32, 1, 4, 16), dtype=mx.bfloat16)
        z = mx.random.normal((32, 1, 4, 16), dtype=mx.bfloat16)
        eager = gdn._output(out, z)
        compiled = gdn._compiled_output(out, z)
        mx.eval(eager, compiled)
        self.assertTrue(bool(mx.allclose(eager, compiled, atol=2e-2).item()))


if __name__ == "__main__":
    unittest.main()
