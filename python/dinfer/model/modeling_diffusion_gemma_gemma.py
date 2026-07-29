"""
dInfer adapter for Diffusion-Gemma INT8.

This file intentionally lives beside the LLaDA2.0 adapter but does not modify any
existing dInfer package exports. Import it directly:

    from dinfer.model.modeling_diffusion_gemma_gemma import DiffusionGemmaModelLMGemma

Diffusion-Gemma support currently requires the Transformers build from the local
vLLM deployment environment:

    PYTHONPATH=/data/jingyu/dInfer/python \
      /data/jingyu/diffusiongemma-int8-vllm/.venv/bin/python ...
"""

from __future__ import annotations

import copy
import time
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

try:
    from transformers import AutoTokenizer
    from transformers.activations import ACT2FN
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
        DiffusionGemmaGenerationConfig,
        EntropyBoundSamplerConfig,
    )
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
        DiffusionGemmaForBlockDiffusion,
    )
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Diffusion-Gemma support is not available in this Python environment. "
        "Use /data/jingyu/diffusiongemma-int8-vllm/.venv/bin/python with "
        "PYTHONPATH=/data/jingyu/dInfer/python, or install a Transformers build "
        "that provides transformers.models.diffusion_gemma."
    ) from exc


DEFAULT_DIFFUSIONGEMMA_MODEL_PATH_GEMMA = "/data/jingyu/diffusiongemma-int8-vllm/model"


def load_diffusion_gemma_tokenizer_gemma(
    model_path: str = DEFAULT_DIFFUSIONGEMMA_MODEL_PATH_GEMMA,
    **kwargs: Any,
):
    kwargs.setdefault("trust_remote_code", True)
    kwargs.setdefault("local_files_only", True)
    return AutoTokenizer.from_pretrained(model_path, **kwargs)


def _clone_generation_config_gemma(model: DiffusionGemmaForBlockDiffusion) -> DiffusionGemmaGenerationConfig:
    config = getattr(model, "generation_config", None)
    if config is None:
        return DiffusionGemmaGenerationConfig()
    return copy.deepcopy(config)


def _set_if_not_none_gemma(obj: Any, name: str, value: Any) -> None:
    if value is not None:
        setattr(obj, name, value)


class DiffusionGemmaInt8LinearGemma(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=torch.int8),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty((out_features, 1), dtype=torch.bfloat16),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=torch.bfloat16),
                requires_grad=False,
            )
        else:
            self.bias = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(torch.float32) * self.weight_scale.to(torch.float32)
        bias = None if self.bias is None else self.bias.to(torch.float32)
        output = F.linear(input.to(torch.float32), weight, bias)
        return output.to(input.dtype)


class DiffusionGemmaInt8ExpertGemma(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = DiffusionGemmaInt8LinearGemma(
            config.hidden_size, config.moe_intermediate_size, bias=False
        )
        self.up_proj = DiffusionGemmaInt8LinearGemma(
            config.hidden_size, config.moe_intermediate_size, bias=False
        )
        self.down_proj = DiffusionGemmaInt8LinearGemma(
            config.moe_intermediate_size, config.hidden_size, bias=False
        )
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class DiffusionGemmaExpertCacheGemma(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.top_k_experts = config.top_k_experts
        for expert_idx in range(self.num_experts):
            self.add_module(str(expert_idx), DiffusionGemmaInt8ExpertGemma(config))
        self.gpu_expert_budget = self.num_experts
        self.expert_devices: tuple[torch.device, ...] = ()
        self.expert_device_capacities: tuple[int, ...] = ()
        self.resident_gpu_experts: set[int] = set()
        self.collect_stats = False
        self.reset_stats()

    def expert(self, expert_idx: int) -> DiffusionGemmaInt8ExpertGemma:
        return self._modules[str(expert_idx)]

    def reset_stats(self) -> None:
        self.offload_stats = {
            "cpu_tokens": 0,
            "gpu_tokens": 0,
            "cpu_calls": 0,
            "gpu_calls": 0,
            "cpu_compute_time": 0.0,
            "gpu_compute_time": 0.0,
            "cpu_tokens_move_time": 0.0,
            "gpu_tokens_move_time": 0.0,
            "experts_move_time": 0.0,
            "promotions": 0,
            "demotions": 0,
        }

    def get_expert_device(self, expert_idx: int) -> torch.device:
        expert = self.expert(expert_idx)
        return next(expert.parameters()).device

    def refresh_resident_gpu_experts(self) -> None:
        self.resident_gpu_experts = {
            idx
            for idx in range(self.num_experts)
            for expert in (self.expert(idx),)
            if next(expert.parameters()).device.type == "cuda"
        }

    @torch.no_grad()
    def enable_offload(
        self,
        gpu_expert_budget: int,
        expert_devices: tuple[torch.device, ...],
        expert_device_capacities: tuple[int, ...] | None = None,
        collect_stats: bool = False,
    ) -> None:
        self.gpu_expert_budget = min(gpu_expert_budget, self.num_experts)
        self.expert_devices = expert_devices
        if expert_device_capacities is None:
            expert_device_capacities = (self.gpu_expert_budget,) * len(expert_devices)
        self.expert_device_capacities = expert_device_capacities
        self.collect_stats = collect_stats
        for idx in range(self.num_experts):
            expert = self.expert(idx)
            target = expert_devices[idx % len(expert_devices)] if idx < self.gpu_expert_budget else torch.device("cpu")
            expert.to(target)
        self.refresh_resident_gpu_experts()
        self.reset_stats()

    @torch.no_grad()
    def update_expert_placement(self, target_gpu_experts: list[int]) -> None:
        if not self.expert_devices:
            return
        target_order = target_gpu_experts[: self.gpu_expert_budget]
        target_set = set(target_order)
        start = time.perf_counter()
        for idx in list(self.resident_gpu_experts):
            if idx not in target_set:
                self.expert(idx).to("cpu")
                if self.collect_stats:
                    self.offload_stats["demotions"] += 1

        device_counts = {device: 0 for device in self.expert_devices}
        for idx in target_set:
            if idx in self.resident_gpu_experts:
                device_counts[self.get_expert_device(idx)] += 1

        for idx in target_order:
            if idx in self.resident_gpu_experts:
                continue
            available = [
                device
                for device, capacity in zip(self.expert_devices, self.expert_device_capacities)
                if device_counts[device] < capacity
            ]
            target_device = available[0] if available else self.expert_devices[0]
            self.expert(idx).to(target_device)
            device_counts[target_device] = device_counts.get(target_device, 0) + 1
            if self.collect_stats:
                self.offload_stats["promotions"] += 1
        self.resident_gpu_experts = target_set
        if self.collect_stats:
            self.offload_stats["experts_move_time"] += time.perf_counter() - start

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        refresh_experts: bool = False,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_token_counts = expert_mask.sum(dim=(1, 2))
            if self.gpu_expert_budget < self.num_experts:
                top_counts, top_indices = torch.topk(
                    expert_token_counts,
                    k=min(self.gpu_expert_budget, self.num_experts),
                )
                self.update_expert_placement(top_indices[top_counts > 0].tolist())

        for expert_idx in torch.greater(expert_token_counts, 0).nonzero():
            expert_idx = int(expert_idx[0].item())
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            expert = self.expert(expert_idx)
            expert_device = self.get_expert_device(expert_idx)
            move_time = 0.0
            if current_state.device != expert_device:
                start = time.perf_counter()
                current_state = current_state.to(expert_device)
                move_time += time.perf_counter() - start
            start = time.perf_counter()
            current_hidden_states = expert(current_state)
            compute_time = time.perf_counter() - start
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None].to(expert_device)
            if current_hidden_states.device != final_hidden_states.device:
                start = time.perf_counter()
                current_hidden_states = current_hidden_states.to(final_hidden_states.device)
                move_time += time.perf_counter() - start
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
            if self.collect_stats:
                tokens = int(token_idx.numel())
                if expert_device.type == "cpu":
                    self.offload_stats["cpu_tokens"] += tokens
                    self.offload_stats["cpu_calls"] += 1
                    self.offload_stats["cpu_compute_time"] += compute_time
                    self.offload_stats["cpu_tokens_move_time"] += move_time
                else:
                    self.offload_stats["gpu_tokens"] += tokens
                    self.offload_stats["gpu_calls"] += 1
                    self.offload_stats["gpu_compute_time"] += compute_time
                    self.offload_stats["gpu_tokens_move_time"] += move_time
        return final_hidden_states


def _should_replace_linear_gemma(name: str) -> bool:
    skip = ("router", "lm_head", "embed", "vision", "self_conditioning")
    return not any(part in name for part in skip)


def _replace_quantized_linears_gemma(module: nn.Module, prefix: str = "") -> None:
    for child_name, child in list(module.named_children()):
        full_name = child_name if not prefix else f"{prefix}.{child_name}"
        if isinstance(child, nn.Linear) and _should_replace_linear_gemma(full_name):
            setattr(
                module,
                child_name,
                DiffusionGemmaInt8LinearGemma(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                ),
            )
            continue
        _replace_quantized_linears_gemma(child, full_name)


def _replace_text_experts_gemma(layers) -> list[tuple[int, DiffusionGemmaExpertCacheGemma]]:
    moe_layers = []
    for layer_idx, layer in enumerate(layers):
        if hasattr(layer, "experts"):
            layer.experts = DiffusionGemmaExpertCacheGemma(layer.experts.config)
            moe_layers.append((layer_idx, layer.experts))
    return moe_layers


def _replace_decoder_experts_gemma(model: nn.Module) -> list[tuple[int, DiffusionGemmaExpertCacheGemma]]:
    decoder = getattr(getattr(model, "model", None), "decoder", None)
    return _replace_text_experts_gemma(getattr(decoder, "layers", []))


def _replace_encoder_experts_gemma(model: nn.Module) -> None:
    encoder = getattr(getattr(model, "model", None), "encoder", None)
    language_model = getattr(encoder, "language_model", None)
    _replace_text_experts_gemma(getattr(language_model, "layers", []))


def _tie_attr_gemma(target: nn.Module, source: nn.Module, attr: str) -> None:
    if hasattr(target, attr) and hasattr(source, attr):
        setattr(target, attr, getattr(source, attr))


def _tie_linear_gemma(target: nn.Module, source: nn.Module) -> None:
    _tie_attr_gemma(target, source, "weight")
    _tie_attr_gemma(target, source, "weight_scale")
    _tie_attr_gemma(target, source, "bias")


def _move_layer_non_expert_gemma(layer: nn.Module, device: torch.device) -> None:
    if hasattr(layer, "layer_scalar"):
        layer.layer_scalar = layer.layer_scalar.to(device)
    for name in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "pre_feedforward_layernorm_2",
        "post_feedforward_layernorm_1",
        "post_feedforward_layernorm_2",
        "self_attn",
        "mlp",
        "router",
    ):
        if hasattr(layer, name):
            getattr(layer, name).to(device)


class DiffusionGemmaModelLMGemma(DiffusionGemmaForBlockDiffusion):
    """
    Diffusion-Gemma model class with dInfer-style generation and TIDE-compatible
    metrics hooks.

    The LLaDA2.0 TIDE path moves individual expert modules between CPU/GPU.
    Diffusion-Gemma's official implementation stores MoE experts as fused 3D
    tensors, so this adapter exposes the same control surface while using the
    model's native accelerated diffusion generation path instead of per-expert
    migration.
    """

    def __init__(self, config):
        super().__init__(config)
        filtered_tied_weights = {
            key: value
            for key, value in self.model._tied_weights_keys.items()
            if "gate_up_proj" not in key and "down_proj" not in key
        }
        self.model._tied_weights_keys = filtered_tied_weights
        self.model.__class__._tied_weights_keys = filtered_tied_weights
        _replace_quantized_linears_gemma(self)
        _replace_encoder_experts_gemma(self)
        self.moe_layers: list[tuple[int, DiffusionGemmaExpertCacheGemma]] = _replace_decoder_experts_gemma(self)
        text_config = getattr(config, "text_config", config)
        self.predictive_offload_enabled = False
        self.collect_stats = False
        self.jump_steps = 1
        self._dinfer_tide_config_gemma: dict[str, Any] = {
            "mode": "diffusiongemma_native",
            "expert_offload_enabled": True,
            "num_sparse_moe_layers": len(self.moe_layers) or int(getattr(text_config, "num_hidden_layers", 0)),
        }

    @torch.no_grad()
    def _move_non_expert_modules_to_devices_gemma(self, devices: tuple[torch.device, ...]) -> None:
        primary = devices[0]
        self.lm_head.to(primary)
        self.model.decoder.embed_tokens.to(primary)
        self.model.decoder.norm.to(primary)
        if hasattr(self.model.decoder, "rotary_emb"):
            self.model.decoder.rotary_emb.to(primary)
        if hasattr(self.model.decoder, "self_conditioning"):
            self.model.decoder.self_conditioning.to(primary)
        encoder_lm = self.model.encoder.language_model
        encoder_lm.embed_tokens.to(primary)
        encoder_lm.norm.to(primary)
        if hasattr(encoder_lm, "rotary_emb"):
            encoder_lm.rotary_emb.to(primary)

        for layer in self.model.decoder.layers:
            _move_layer_non_expert_gemma(layer, primary)
        for layer in encoder_lm.layers:
            _move_layer_non_expert_gemma(layer, primary)

    def mark_tied_weights_as_initialized(self, loading_info):
        if hasattr(loading_info, "missing_keys"):
            filtered_missing_keys = [
                key
                for key in loading_info.missing_keys
                if not (
                    key.startswith("model.encoder.language_model.")
                    or key == "lm_head.weight"
                )
            ]
            loading_info.missing_keys = type(loading_info.missing_keys)(filtered_missing_keys)
        try:
            return super().mark_tied_weights_as_initialized(loading_info)
        except AttributeError as exc:
            if "gate_up_proj" not in str(exc) and "down_proj" not in str(exc):
                raise
            return None

    def tie_weights(self, missing_keys=None, recompute_mapping: bool = True):
        decoder = self.model.decoder
        encoder_lm = self.model.encoder.language_model
        _tie_attr_gemma(self.lm_head, decoder.embed_tokens, "weight")
        _tie_attr_gemma(encoder_lm.embed_tokens, decoder.embed_tokens, "weight")
        _tie_attr_gemma(encoder_lm.norm, decoder.norm, "weight")

        for enc_layer, dec_layer in zip(encoder_lm.layers, decoder.layers):
            for name in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_1",
                "post_feedforward_layernorm_2",
            ):
                if hasattr(enc_layer, name) and hasattr(dec_layer, name):
                    _tie_attr_gemma(getattr(enc_layer, name), getattr(dec_layer, name), "weight")

            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(enc_layer.self_attn, name) and hasattr(dec_layer.self_attn, name):
                    _tie_linear_gemma(getattr(enc_layer.self_attn, name), getattr(dec_layer.self_attn, name))
            for name in ("q_norm", "k_norm"):
                if hasattr(enc_layer.self_attn, name) and hasattr(dec_layer.self_attn, name):
                    _tie_attr_gemma(getattr(enc_layer.self_attn, name), getattr(dec_layer.self_attn, name), "weight")

            for name in ("gate_proj", "up_proj", "down_proj"):
                if hasattr(enc_layer.mlp, name) and hasattr(dec_layer.mlp, name):
                    _tie_linear_gemma(getattr(enc_layer.mlp, name), getattr(dec_layer.mlp, name))

            for name in ("scale", "per_expert_scale"):
                _tie_attr_gemma(enc_layer.router, dec_layer.router, name)
            _tie_linear_gemma(enc_layer.router.proj, dec_layer.router.proj)

            if isinstance(enc_layer.experts, DiffusionGemmaExpertCacheGemma) and isinstance(dec_layer.experts, DiffusionGemmaExpertCacheGemma):
                for expert_idx in range(dec_layer.experts.num_experts):
                    enc_expert = enc_layer.experts.expert(expert_idx)
                    dec_expert = dec_layer.experts.expert(expert_idx)
                    for name in ("gate_proj", "up_proj", "down_proj"):
                        _tie_linear_gemma(getattr(enc_expert, name), getattr(dec_expert, name))
        return None

    @torch.no_grad()
    def enable_tide_acceleration_gemma(
        self,
        max_denoising_steps: Optional[int] = 32,
        sampler_entropy_bound: Optional[float] = 0.1,
        confidence_threshold: Optional[float] = 0.95,
        stability_threshold: Optional[int] = 1,
        cache_implementation: Optional[str] = "static",
        disable_compile: Optional[bool] = True,
        block_length: Optional[int] = 32,
        threshold: Optional[float] = None,
        tau: Optional[int] = 6,
        collect_stats: bool = False,
        jump_steps: Optional[int] = None,
    ) -> dict[str, Any]:
        if threshold is not None:
            confidence_threshold = threshold
        if jump_steps is None:
            jump_steps = tau if tau is not None else 1

        generation_config = _clone_generation_config_gemma(self)
        _set_if_not_none_gemma(generation_config, "max_denoising_steps", max_denoising_steps)
        _set_if_not_none_gemma(generation_config, "confidence_threshold", confidence_threshold)
        _set_if_not_none_gemma(generation_config, "stability_threshold", stability_threshold)
        _set_if_not_none_gemma(generation_config, "cache_implementation", cache_implementation)
        _set_if_not_none_gemma(generation_config, "disable_compile", disable_compile)
        _set_if_not_none_gemma(generation_config, "block_length", block_length)
        _set_if_not_none_gemma(generation_config, "threshold", confidence_threshold)
        _set_if_not_none_gemma(generation_config, "tau", tau)

        if sampler_entropy_bound is not None:
            generation_config.sampler_config = EntropyBoundSamplerConfig(
                entropy_bound=sampler_entropy_bound
            )

        self.generation_config = generation_config
        self.collect_stats = collect_stats
        self.predictive_offload_enabled = True
        self.jump_steps = jump_steps
        self._dinfer_tide_config_gemma = {
            "enabled": True,
            "mode": "diffusiongemma_native_tide",
            "expert_offload_enabled": True,
            "max_denoising_steps": max_denoising_steps,
            "sampler_entropy_bound": sampler_entropy_bound,
            "confidence_threshold": confidence_threshold,
            "threshold": confidence_threshold,
            "stability_threshold": stability_threshold,
            "cache_implementation": cache_implementation,
            "disable_compile": disable_compile,
            "block_length": block_length,
            "tau": tau,
            "jump_steps": jump_steps,
            "num_sparse_moe_layers": len(self.moe_layers),
        }
        return dict(self._dinfer_tide_config_gemma)

    @torch.no_grad()
    def enable_predictive_expert_offload(
        self,
        max_gpu_experts_per_layer: int,
        reserve_vram_gb: float = 1.5,
        collect_stats: bool = False,
        jump_steps: Optional[int] = None,
        tau: Optional[int] = 6,
        block_length: Optional[int] = 32,
        threshold: Optional[float] = 0.95,
        expert_devices: str | list[int] | tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        placement = self.enable_tide_acceleration_gemma(
            collect_stats=collect_stats,
            jump_steps=jump_steps,
            tau=tau,
            block_length=block_length,
            threshold=threshold,
        )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Diffusion-Gemma expert cache.")

        if expert_devices is None:
            device_ids = [torch.cuda.current_device()]
        elif isinstance(expert_devices, str):
            device_ids = [int(value) for value in expert_devices.replace(",", "+").split("+")]
        else:
            device_ids = [int(value) for value in expert_devices]
        devices = tuple(torch.device(f"cuda:{device_id}") for device_id in device_ids)
        if not devices:
            raise ValueError("expert_devices must not be empty")

        self._move_non_expert_modules_to_devices_gemma(devices)
        per_device_capacity = max(1, max_gpu_experts_per_layer // len(devices))
        capacities = tuple(per_device_capacity for _ in devices)
        for _, moe_block in self.moe_layers:
            moe_block.enable_offload(
                gpu_expert_budget=max_gpu_experts_per_layer,
                expert_devices=devices,
                expert_device_capacities=capacities,
                collect_stats=collect_stats,
            )

        self.collect_stats = collect_stats
        self.predictive_offload_enabled = True
        placement.update({
            "requested_gpu_expert_budget_per_layer": max_gpu_experts_per_layer,
            "gpu_expert_budget_per_layer": min(max_gpu_experts_per_layer, self.config.text_config.num_experts),
            "reserve_vram_gb": reserve_vram_gb,
            "expert_devices": [str(device) for device in devices],
            "expert_device_capacities": capacities,
            "num_sparse_moe_layers": len(self.moe_layers),
            "note": "Diffusion-Gemma experts are ModuleList-backed in dInfer; cap controls resident GPU experts per layer.",
        })
        self._dinfer_tide_config_gemma.update(placement)
        return placement

    def get_offload_stats(self) -> dict[str, float]:
        total_stats: dict[str, float] = {}
        for _, moe_block in self.moe_layers:
            for key, value in moe_block.offload_stats.items():
                total_stats[key] = total_stats.get(key, 0) + value
        return total_stats

    def get_offload_stats_by_layer(self) -> dict[int, dict[str, float]]:
        return {
            layer_idx: dict(moe_block.offload_stats)
            for layer_idx, moe_block in self.moe_layers
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        gen_length: Optional[int] = None,
        steps: Optional[int] = None,
        block_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        eos_early_stop: Optional[bool] = None,
        return_dinfer_stats: bool = True,
        return_full_text: bool = False,
        generation_config: Optional[DiffusionGemmaGenerationConfig] = None,
        **kwargs: Any,
    ):
        if input_ids is None:
            input_ids = kwargs.pop("inputs", None)
        if input_ids is None:
            raise ValueError("input_ids is required")

        prompt_length = int(input_ids.shape[1])
        generation_config = copy.deepcopy(generation_config) if generation_config is not None else _clone_generation_config_gemma(self)
        _set_if_not_none_gemma(generation_config, "max_new_tokens", gen_length)
        _set_if_not_none_gemma(generation_config, "max_denoising_steps", steps)
        _set_if_not_none_gemma(generation_config, "temperature", temperature)
        _set_if_not_none_gemma(generation_config, "top_p", top_p)
        _set_if_not_none_gemma(generation_config, "top_k", top_k)
        if eos_early_stop is not None:
            generation_config.early_stopping = eos_early_stop

        started = time.perf_counter()
        output = super().generate(
            input_ids=input_ids,
            generation_config=generation_config,
            **kwargs,
        )
        elapsed_s = time.perf_counter() - started

        sequences = getattr(output, "sequences", output)
        if not return_full_text and sequences.shape[1] > prompt_length:
            sequences = sequences[:, prompt_length:]

        if not return_dinfer_stats:
            return sequences

        generated_tokens = int(sequences.numel())
        stats = [
            {
                "block": 0,
                "step": 0,
                "elapsed_ms": elapsed_s * 1000.0,
                "active_tokens": generated_tokens,
                "transferred_tokens": generated_tokens,
                "offload_stats": self.get_offload_stats(),
                "offload_stats_by_layer": self.get_offload_stats_by_layer(),
                "generation_config": generation_config.to_dict(),
                "block_length": block_length,
                "mode": self._dinfer_tide_config_gemma.get("mode", "diffusiongemma_native"),
            }
        ]
        if self.collect_stats:
            for _, moe_block in self.moe_layers:
                moe_block.reset_stats()
        return sequences, stats


__all__ = [
    "DEFAULT_DIFFUSIONGEMMA_MODEL_PATH_GEMMA",
    "DiffusionGemmaModelLMGemma",
    "load_diffusion_gemma_tokenizer_gemma",
]
