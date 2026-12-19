# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional NVTX markers for KV-offload request timelines.

Nsight Systems traces of an SSD-hit request need per-request phase markers
(lookup, promotion, SSD load submit/done, DRAM ready, H2D submit/done).  They
are emitted only when ``VLLM_KV_OFFLOAD_NVTX=1`` is set before the process
starts; otherwise every helper is a single truthiness check and no torch import
occurs.
"""

from __future__ import annotations

import os

_ENABLED = os.environ.get("VLLM_KV_OFFLOAD_NVTX", "0").lower() not in ("", "0")

if _ENABLED:
    import torch

    _nvtx = torch.cuda.nvtx
else:
    _nvtx = None


def nvtx_enabled() -> bool:
    return _ENABLED


def mark(name: str) -> None:
    """Emit an instant NVTX marker (no-op unless enabled)."""
    if _nvtx is not None:
        _nvtx.mark(name)
