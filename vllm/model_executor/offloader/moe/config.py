# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Environment-driven configuration for opt-in MoE expert weight offloading.

The feature is disabled unless ``VLLM_MOE_OFFLOAD=1``.  It is validated against
the DeepSeek-V2-Lite BF16 geometry when the first MoE layer is constructed.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value is None or value == "" else int(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


@dataclass
class MoeOffloadConfig:
    """Runtime knobs (all read from ``VLLM_MOE_*`` environment variables)."""

    pack_dir: str = "/home/zjq/moe_store/v1_bf16"
    gpu_slots: int = 384
    dram_slots: int = 96
    prefetch: str = "off"
    prefetch_top: int = 6
    prefetch_gpu: bool = True
    read_threads: int = 2
    write_threads: int = 1
    max_inflight_jobs: int = 16
    use_o_direct: int = 1
    copy_stream: bool = True
    pinned: bool = True
    wave_slots: int = 0
    stats_path: str = ""
    trace_path: str = ""
    stats_interval_layers: int = 0

    @classmethod
    def from_env(cls) -> MoeOffloadConfig:
        return cls(
            pack_dir=os.environ.get("VLLM_MOE_PACK_DIR", cls.pack_dir),
            gpu_slots=_env_int("VLLM_MOE_GPU_SLOTS", cls.gpu_slots),
            dram_slots=_env_int("VLLM_MOE_DRAM_SLOTS", cls.dram_slots),
            prefetch=os.environ.get("VLLM_MOE_PREFETCH", cls.prefetch).lower(),
            prefetch_top=_env_int("VLLM_MOE_PREFETCH_TOP", cls.prefetch_top),
            prefetch_gpu=_env_bool("VLLM_MOE_PREFETCH_GPU", cls.prefetch_gpu),
            read_threads=_env_int("VLLM_MOE_READ_THREADS", cls.read_threads),
            write_threads=_env_int("VLLM_MOE_WRITE_THREADS", cls.write_threads),
            max_inflight_jobs=_env_int("VLLM_MOE_MAX_INFLIGHT", cls.max_inflight_jobs),
            use_o_direct=_env_int("VLLM_MOE_USE_ODIRECT", cls.use_o_direct),
            copy_stream=_env_bool("VLLM_MOE_COPY_STREAM", cls.copy_stream),
            pinned=_env_bool("VLLM_MOE_PINNED", cls.pinned),
            wave_slots=_env_int("VLLM_MOE_WAVE_SLOTS", cls.wave_slots),
            stats_path=os.environ.get("VLLM_MOE_STATS_PATH", ""),
            trace_path=os.environ.get("VLLM_MOE_TRACE_PATH", ""),
            stats_interval_layers=_env_int("VLLM_MOE_STATS_INTERVAL_LAYERS", 0),
        )

    def as_dict(self) -> dict:
        return asdict(self)


def moe_offload_enabled() -> bool:
    return _env_bool("VLLM_MOE_OFFLOAD", False)
