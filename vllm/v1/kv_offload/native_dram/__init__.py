# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional C++-backed DRAM primary tier for tiered KV offloading."""

from vllm.v1.kv_offload.native_dram.manager import (
    DeferredStoreResult,
    EvictionVictim,
    NativeDramPrimaryTierManager,
    validate_native_primary_config,
)

__all__ = [
    "DeferredStoreResult",
    "EvictionVictim",
    "NativeDramPrimaryTierManager",
    "validate_native_primary_config",
]
