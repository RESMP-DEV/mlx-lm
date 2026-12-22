# Copyright © 2026 Apple Inc.

"""Image processors of multimodal models, one module per model."""

import importlib
from typing import Any

from mlx import nn

from . import muse_spark

# The processor of each model module.
PROCESSORS = {
    "muse_spark": muse_spark.Processor,
}

# A model package whose processor is imported on first use, so that importing
# this module never imports a model.
_PROCESSOR_MODULES = {
    "inkling2": "mlx_lm.models.inkling2.processor",
}


def _processor(name: str) -> Any:
    processor = PROCESSORS.get(name)
    if processor is None and name in _PROCESSOR_MODULES:
        processor = importlib.import_module(_PROCESSOR_MODULES[name]).Processor
    return processor


def load_processor(
    model: nn.Module | dict[str, Any], config: dict[str, Any] | None = None
) -> Any:
    """The processor of a model, or None.

    Accepts ``load_processor(model, config)`` and the upstream call shape
    ``load_processor(config)``. The name comes from ``processor_type``, else
    the model's module, else ``model_type``.
    """
    if isinstance(model, dict):
        model, config = None, model
    if config is None:
        raise TypeError("load_processor() missing required argument: 'config'")
    if not config.get("vision_config"):
        return None
    name = config.get("processor_type")
    if name is None:
        name = (
            type(model).__module__.rsplit(".", 1)[-1]
            if model is not None
            else config.get("model_type")
        )
    processor = _processor(name) if name else None
    return processor.from_config(config) if processor else None
