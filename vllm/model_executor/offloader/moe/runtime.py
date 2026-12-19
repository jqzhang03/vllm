# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM integration hooks for the opt-in MoE expert weight offload.

Three small hook points, all gated by ``VLLM_MOE_OFFLOAD=1`` and the
DeepSeek-V2-Lite BF16 geometry:

* ``UnquantizedFusedMoEMethod.create_weights`` asks for slot-backed ``w13`` /
  ``w2`` tensors (the full 64-expert tensors are never materialised);
* ``DeepseekV2ForCausalLM.load_weights`` drops routed-expert checkpoint
  weights (they live in the SSD expert pack, not in the model parameters);
* ``MoERunner._apply_quant_method`` calls the tiered executor after real
  ``topk_ids`` are known and before ``RoutedExperts.forward_modular``.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Iterator
from typing import Any

import torch

from .config import MoeOffloadConfig, moe_offload_enabled

_TIER: Any = None
_TIER_LOCK = threading.Lock()

# DeepSeek-V2-Lite routed-expert geometry (validated against the manifest).
_V2LITE = {
    "num_experts": 64,
    "hidden_size": 2048,
    "intermediate_size": 1408,
    "w13_up_dim": 2816,
    "dtype": torch.bfloat16,
}

_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.weight$"
)


def get_tier():
    """Return the process-wide tier, constructing it on first use."""
    global _TIER
    if _TIER is None:
        with _TIER_LOCK:
            if _TIER is None:
                from . import expert_pack
                from .tier import MoeExpertTier

                cfg = MoeOffloadConfig.from_env()
                manifest = expert_pack.load_manifest(cfg.pack_dir)
                _TIER = MoeExpertTier(cfg, manifest)
    return _TIER


def shutdown_tier() -> None:
    global _TIER
    tier = _TIER
    _TIER = None
    if tier is not None:
        tier.close()


def tier_snapshot() -> dict | None:
    return None if _TIER is None else _TIER.snapshot()


def maybe_slot_expert_weights(
    layer: Any,
    *,
    num_experts: int,
    w13_up_dim: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    params_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(w13, w2)`` slot-buffer views for an offloaded MoE layer."""
    if not moe_offload_enabled():
        return None
    if (
        num_experts != _V2LITE["num_experts"]
        or w13_up_dim != _V2LITE["w13_up_dim"]
        or hidden_size != _V2LITE["hidden_size"]
        or intermediate_size_per_partition != _V2LITE["intermediate_size"]
        or params_dtype != _V2LITE["dtype"]
    ):
        raise ValueError(
            "VLLM_MOE_OFFLOAD supports only DeepSeek-V2-Lite BF16 routed "
            f"experts (E=64, H=2048, I=1408, w13_up=2816, bf16); got "
            f"E={num_experts}, w13_up={w13_up_dim}, H={hidden_size}, "
            f"I={intermediate_size_per_partition}, dtype={params_dtype}"
        )
    if getattr(layer, "layer_name", "").count(".mlp.experts") == 0:
        raise ValueError(f"unexpected offloaded layer name {layer.layer_name!r}")
    tier = get_tier()
    layer_idx = tier.layer_index_from_name(layer.layer_name)
    tier.register_layer(layer, layer_idx)
    return tier.gpu_w13, tier.gpu_w2


def is_offloaded_layer(layer: Any) -> bool:
    return getattr(layer, "_moe_offload_layer", None) is not None


def maybe_forward_modular_moe(
    runner: Any,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor | None:
    """Run the tiered routed-expert path, or return None when not offloaded."""
    layer_module = runner.routed_experts
    if not is_offloaded_layer(layer_module):
        return None
    layer_idx = layer_module._moe_offload_layer
    return get_tier().forward_layer(
        layer_idx, hidden_states, topk_weights, topk_ids, layer_module
    )


def maybe_filter_expert_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Drop checkpoint tensors for routed experts owned by the SSD pack."""
    if not moe_offload_enabled():
        return weights

    def _filtered() -> Iterator[tuple[str, torch.Tensor]]:
        dropped = 0
        for name, weight in weights:
            if _EXPERT_WEIGHT_RE.match(name):
                dropped += 1
                continue
            yield name, weight
        if dropped:
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "MoE expert offload: skipped %d routed-expert checkpoint tensors",
                dropped,
            )

    return _filtered()
