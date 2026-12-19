# Copyright © 2026 Apple Inc.

"""Tests for the compiled gated delta net output path.

The compiled output kernel runs an MXFP4 quantized matmul, so it needs the
scales of a matching quantized projection. The Qwen4-35B MXFP4 artifact keeps
some modules dense BF16, and a dense projection has no scales. The compiled
path must fall back to the eager path for such a module.

The decision and the fallback are tested on every host. The checks that build
real arrays need the Metal backend and are skipped when it is missing.
"""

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
except Exception as exc:  # The Metal backend can be missing on a headless host.
    mx = None
    nn = None
    qwen4_exp = None
    IMPORT_ERROR = exc

METAL_REASON = "requires the Metal backend"
if IMPORT_ERROR is not None:
    METAL_REASON = f"{METAL_REASON}: {IMPORT_ERROR}"


def _compiled_kernel(*args):
    """Stand in for the compiled kernel, which needs real arrays."""
    return "compiled"


def _load_functions(*dotted_names):
    """Compile the named functions from the model source.

    The model module imports mlx.core, so it needs the Metal backend. The
    functions are compiled from their own source, so the fallback logic is
    tested on a host without the backend.
    """
    tree = ast.parse(SOURCE.read_text())
    namespace = {
        "Any": Any,
        "mx": SimpleNamespace(array=object),
        "_compiled_gdn_output": _compiled_kernel,
    }
    bodies = []
    for name in dotted_names:
        node = tree
        for part in name.split("."):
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
                raise AssertionError(f"{name} is not in {SOURCE}")
        bodies.append(node)
    module = ast.Module(body=bodies, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace


FUNCTIONS = _load_functions(
    "_can_compile_gdn_output",
    "GatedDeltaNet.compile_decode",
    "GatedDeltaNet._compiled_output",
)


class DenseProjection:
    """A dense BF16 projection. It has no scales."""

    def __init__(self):
        self.weight = object()


class QuantizedProjection:
    """A quantized projection with the attributes of a quantized linear."""

    def __init__(
        self,
        mode="mxfp4",
        bits=4,
        group_size=32,
        scales=object(),
        biases=None,
        bias=None,
    ):
        self.mode = mode
        self.bits = bits
        self.group_size = group_size
        self.weight = object()
        self.scales = scales
        self.biases = biases
        self.bias = bias


class FakeGdn:
    """A stand-in for the gated delta net that needs no arrays."""

    def __init__(self, out_proj):
        self.out_proj = out_proj
        self.norm = SimpleNamespace(weight=None)
        self.compiled_output = None
        self.compiled_output_supported = False

    def _output(self, out, z):
        return ("eager", out, z)


class TestGdnCompileFallback(unittest.TestCase):
    def setUp(self):
        self.can_compile = FUNCTIONS["_can_compile_gdn_output"]

    def test_dense_projection_without_scales_is_not_compilable(self):
        # A dense BF16 module has no scales for the compiled kernel.
        self.assertFalse(self.can_compile(DenseProjection()))
        self.assertFalse(self.can_compile(QuantizedProjection(scales=None)))

    def test_mxfp4_projection_is_compilable(self):
        self.assertTrue(self.can_compile(QuantizedProjection()))

    def test_other_quantization_modes_are_not_compilable(self):
        # The compiled kernel runs an MXFP4 matmul with group size 32.
        self.assertFalse(self.can_compile(QuantizedProjection(mode="affine")))
        self.assertFalse(self.can_compile(QuantizedProjection(mode="nvfp4")))
        self.assertFalse(self.can_compile(QuantizedProjection(bits=8)))
        self.assertFalse(self.can_compile(QuantizedProjection(group_size=64)))

    def test_projection_with_a_bias_is_not_compilable(self):
        # The compiled kernel has no bias term.
        self.assertFalse(self.can_compile(QuantizedProjection(biases=object())))
        self.assertFalse(self.can_compile(QuantizedProjection(bias=object())))

    def test_dense_projection_falls_back_to_the_eager_path(self):
        gdn = FakeGdn(DenseProjection())
        FUNCTIONS["compile_decode"](gdn)
        self.assertTrue(gdn.compiled_output)
        self.assertFalse(gdn.compiled_output_supported)
        out, z = object(), object()
        result = FUNCTIONS["_compiled_output"](gdn, out, z)
        self.assertEqual(result, ("eager", out, z))

    def test_mxfp4_projection_keeps_the_compiled_path(self):
        gdn = FakeGdn(QuantizedProjection())
        FUNCTIONS["compile_decode"](gdn)
        self.assertTrue(gdn.compiled_output_supported)
        result = FUNCTIONS["_compiled_output"](gdn, object(), object())
        self.assertEqual(result, "compiled")


class TestGdnCompileFallbackOnDevice(unittest.TestCase):
    """Checks that build real arrays and need the Metal backend."""

    def _gdn(self):
        args = qwen4_exp.TextArgs(
            hidden_size=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
        )
        return qwen4_exp.GatedDeltaNet(args)

    @unittest.skipUnless(IMPORT_ERROR is None, METAL_REASON)
    def test_dense_gdn_keeps_the_eager_output(self):
        gdn = self._gdn()
        out = mx.random.normal((1, 1, 4, 16), dtype=mx.bfloat16)
        z = mx.random.normal((1, 1, 4, 16), dtype=mx.bfloat16)
        eager = gdn._output(out, z)
        gdn.compile_decode()
        self.assertFalse(gdn.compiled_output_supported)
        compiled = gdn._compiled_output(out, z)
        mx.eval(eager, compiled)
        self.assertTrue(bool(mx.all(eager == compiled).item()))

    @unittest.skipUnless(IMPORT_ERROR is None, METAL_REASON)
    def test_mxfp4_gdn_keeps_the_compiled_path(self):
        gdn = self._gdn()
        nn.quantize(gdn, group_size=32, bits=4, mode="mxfp4")
        gdn.compile_decode()
        self.assertTrue(gdn.compiled_output_supported)
        out = mx.random.normal((1, 1, 4, 16), dtype=mx.bfloat16)
        z = mx.random.normal((1, 1, 4, 16), dtype=mx.bfloat16)
        eager = gdn._output(out, z)
        compiled = gdn._compiled_output(out, z)
        mx.eval(eager, compiled)
        self.assertTrue(bool(mx.all(eager == compiled).item()))


if __name__ == "__main__":
    unittest.main()
