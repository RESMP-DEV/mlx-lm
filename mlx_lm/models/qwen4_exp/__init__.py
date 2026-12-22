# Copyright © 2026 Apple Inc.

# Qwen3.8-Flash-Next: qwen3_next with QSA sparse attention, hyper-connections
# and an n-gram embedding (PLE).

import importlib.util
import sys
from pathlib import Path

from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

# The fork's decode-optimization tests use the pre-package implementation.
# It lives in the sibling module, which the package's name would otherwise hide.
_FORK_APIS = frozenset(
    {
        "MLP",
        "Attention",
        "GatedDeltaNet",
        "GatedResidual",
        "NGramEmbedding",
        "SparseMoeBlock",
        "TextArgs",
        "_AttnCache",
        "_BatchAttnCache",
        "_LayerCache",
        "_compiled_inject_block",
        "_gdn_conv_decode_update",
        "_inject_block",
    }
)
_FORK_MODULE = "mlx_lm.models._qwen4_exp_fork"


def _fork_module():
    module = sys.modules.get(_FORK_MODULE)
    if module is not None:
        return module
    path = Path(__file__).resolve().parent.parent / "qwen4_exp.py"
    spec = importlib.util.spec_from_file_location(_FORK_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "mlx_lm.models"
    sys.modules[_FORK_MODULE] = module
    spec.loader.exec_module(module)
    return module


def __getattr__(name):
    if name in _FORK_APIS:
        return getattr(_fork_module(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
