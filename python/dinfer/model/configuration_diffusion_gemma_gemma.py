"""
dInfer compatibility exports for Diffusion-Gemma.

Use this module from an environment that has the Diffusion-Gemma-enabled
Transformers build installed, for example:

    /data/jingyu/diffusiongemma-int8-vllm/.venv/bin/python
"""

try:
    from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
        DiffusionGemmaConfig,
        DiffusionGemmaTextConfig,
    )
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
        DiffusionGemmaGenerationConfig,
    )
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Diffusion-Gemma support is not available in this Python environment. "
        "Run with /data/jingyu/diffusiongemma-int8-vllm/.venv/bin/python or install "
        "a Transformers build that provides transformers.models.diffusion_gemma."
    ) from exc


__all__ = [
    "DiffusionGemmaConfig",
    "DiffusionGemmaTextConfig",
    "DiffusionGemmaGenerationConfig",
]
