# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Authoritative BF16 routed-expert pack for DeepSeek-V2-Lite.

DeepSeek-V2-Lite has 27 layers: layer 0 is dense, layers 1..26 each hold 64
routed experts.  This module serializes those 1664 experts into one contiguous
read-only slot file (``slots.bin``) plus a JSON manifest.  It is standalone
(torch / safetensors / stdlib only) so the offline packing CLI and the runtime
SSD repair path share the exact same byte layout.

Slot layout (raw little-endian BF16 torch tensor bytes, contiguous row-major,
no padding, no swizzle)::

    slot      = (layer - FIRST_MOE_LAYER) * NUM_EXPERTS + expert
    w13       = torch.cat([gate_proj.weight, up_proj.weight], dim=0)
                -> [2816, 2048] BF16 = 11,534,336 bytes
    w2        = down_proj.weight
                -> [2048, 1408] BF16 = 5,767,168 bytes
    slot byte = w13_bytes ++ w2_bytes = 17,301,504 bytes

Why this equals the layout vLLM's unquantized TRITON backend consumes:

* The checkpoint mapping assigns ``gate_proj`` to shard ``w1`` and ``up_proj``
  to shard ``w3`` (``routed_experts.py:1357-1361``); ``_load_w13`` narrows the
  first half of ``w13_weight`` for ``w1`` and the second half for ``w3``
  (``routed_experts.py:612-618``).  ``w13_weight`` is allocated as
  ``[E, 2 * intermediate, hidden]`` and ``w2_weight`` as
  ``[E, hidden, intermediate]`` (``unquantized_fused_moe_method.py:110-139``).
* For the unquantized TRITON backend on CUDA,
  ``convert_to_unquantized_kernel_format`` returns ``w13_weight`` and
  ``w2_weight`` contiguous and otherwise unchanged
  (``oracle/unquantized.py:522-529``).
* A gated activation (SILU) consumes the first half of the 2*d intermediate
  vector as gate and the second half as up
  (``activation.py:47-53`` and ``activation.py:349-356``), matching
  ``[gate; up]`` row order in ``w13``.

``repair_slot`` rewrites one slot in place with ``pwrite`` + ``fsync`` (never a
rename), so it is safe while another process / the native SSD engine holds
``slots.bin`` open: the inode does not change and the write lands at the same
offset.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Layout contract (DeepSeek-V2-Lite)
# ---------------------------------------------------------------------------
NUM_LAYERS = 27
FIRST_MOE_LAYER = 1
NUM_MOE_LAYERS = 26
NUM_EXPERTS = 64
HIDDEN = 2048
INTER = 1408
W13_SHAPE = (2816, 2048)
W2_SHAPE = (2048, 1408)
W13_BYTES = 11534336
W2_BYTES = 5767168
SLOT_BYTES = 17301504
SLOT_STRIDE = SLOT_BYTES
NUM_SLOTS = 1664
DEFAULT_PACK_DIR = "/home/zjq/moe_store/v1_bf16"

# Identifiers stored in manifest.json.
FORMAT = "vllm-moe-expert-pack"
VERSION = 1
MODEL_NAME = "DeepSeek-V2-Lite"
MODEL_ID = "deepseek-ai/DeepSeek-V2-Lite"
SLOTS_FILE = "slots.bin"
MANIFEST_FILE = "manifest.json"
SLOT_KEY_PREFIX = "moe/v1/bf16/"
DEFAULT_FLUSH_BYTES = 64 * 1024 * 1024
DEFAULT_SPACE_MARGIN_BYTES = 4 * 1024**3
DEFAULT_SOURCE_SAMPLES = 20
VERIFY_CHUNK_BYTES = 4 * 1024 * 1024
SOURCE_SAMPLE_SEED = 20261219

SLOT_INDEX_RULE = (
    f"slot = (layer - {FIRST_MOE_LAYER}) * {NUM_EXPERTS} + expert; "
    f"layer in {FIRST_MOE_LAYER}..{FIRST_MOE_LAYER + NUM_MOE_LAYERS - 1}, "
    f"expert in 0..{NUM_EXPERTS - 1}; slot 0 = (layer 1, expert 0), "
    f"slot {NUM_SLOTS - 1} = (layer {FIRST_MOE_LAYER + NUM_MOE_LAYERS - 1}, "
    f"expert {NUM_EXPERTS - 1})"
)

PACKING = (
    f"slot = (layer - {FIRST_MOE_LAYER}) * {NUM_EXPERTS} + expert; "
    "slot_bytes = w13_bytes ++ w2_bytes; "
    "w13 = torch.cat([gate_proj.weight, up_proj.weight], dim=0) "
    f"{list(W13_SHAPE)} bf16; "
    f"w2 = down_proj.weight {list(W2_SHAPE)} bf16; "
    "raw little-endian contiguous torch tensor bytes, row-major, no padding/swizzle"
)

_EXPERT_TENSOR_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.weight$"
)
_COMPONENTS = ("gate_proj", "up_proj", "down_proj")
_W13_ELEMS = W13_SHAPE[0] * W13_SHAPE[1]
_W2_ELEMS = W2_SHAPE[0] * W2_SHAPE[1]
_SLOT_ELEMS = _W13_ELEMS + _W2_ELEMS

if not (
    NUM_SLOTS == NUM_MOE_LAYERS * NUM_EXPERTS
    and W13_SHAPE == (2 * INTER, HIDDEN)
    and W2_SHAPE == (HIDDEN, INTER)
    and W13_BYTES == _W13_ELEMS * 2
    and W2_BYTES == _W2_ELEMS * 2
    and SLOT_BYTES == W13_BYTES + W2_BYTES
    and _SLOT_ELEMS * 2 == SLOT_BYTES
    and SLOT_STRIDE == SLOT_BYTES
):
    raise RuntimeError("inconsistent DeepSeek-V2-Lite pack layout constants")

_REQUIRED_MANIFEST_KEYS = (
    "format",
    "version",
    "model",
    "model_path",
    "dtype",
    "quantization",
    "packing",
    "num_layers",
    "first_moe_layer",
    "num_moe_layers",
    "num_experts",
    "hidden_size",
    "moe_intermediate_size",
    "w13_shape",
    "w2_shape",
    "w13_bytes",
    "w2_bytes",
    "slot_bytes",
    "slot_stride",
    "num_slots",
    "slots_file",
    "slot_index",
    "expert_sha256",
    "file_bytes",
    "model_index_sha256",
    "created_at",
    "elapsed_seconds",
    "read_mb_s",
    "write_mb_s",
)

_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ExpertPackError(RuntimeError):
    """The expert pack, its manifest, or the source checkpoint is inconsistent."""


# ---------------------------------------------------------------------------
# Slot helpers
# ---------------------------------------------------------------------------
def _check_layer_expert(layer: int, expert: int) -> None:
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise ExpertPackError(f"layer must be an int, got {layer!r}")
    if isinstance(expert, bool) or not isinstance(expert, int):
        raise ExpertPackError(f"expert must be an int, got {expert!r}")
    last_layer = FIRST_MOE_LAYER + NUM_MOE_LAYERS - 1
    if not FIRST_MOE_LAYER <= layer <= last_layer:
        raise ExpertPackError(
            f"layer {layer} outside MoE range {FIRST_MOE_LAYER}..{last_layer}"
        )
    if not 0 <= expert < NUM_EXPERTS:
        raise ExpertPackError(f"expert {expert} outside range 0..{NUM_EXPERTS - 1}")


def expert_slot(layer: int, expert: int) -> int:
    """Return the global slot index for ``(layer, expert)``."""
    _check_layer_expert(layer, expert)
    return (layer - FIRST_MOE_LAYER) * NUM_EXPERTS + expert


def slot_to_layer_expert(slot: int) -> tuple[int, int]:
    """Inverse of :func:`expert_slot`."""
    if isinstance(slot, bool) or not isinstance(slot, int):
        raise ExpertPackError(f"slot must be an int, got {slot!r}")
    if not 0 <= slot < NUM_SLOTS:
        raise ExpertPackError(f"slot {slot} outside range 0..{NUM_SLOTS - 1}")
    return FIRST_MOE_LAYER + slot // NUM_EXPERTS, slot % NUM_EXPERTS


def slot_key(layer: int, expert: int) -> bytes:
    """Stable key for the native KV engine: ``moe/v1/bf16/lXX/eYY`` (19 B)."""
    _check_layer_expert(layer, expert)
    return b"moe/v1/bf16/l%02d/e%02d" % (layer, expert)


def slot_offset(slot: int) -> int:
    if not 0 <= slot < NUM_SLOTS:
        raise ExpertPackError(f"slot {slot} outside range 0..{NUM_SLOTS - 1}")
    return slot * SLOT_STRIDE


def all_slot_keys() -> list[bytes]:
    """Keys for all slots in slot order (``slot = 0 .. NUM_SLOTS - 1``)."""
    return [
        slot_key(layer, expert)
        for layer in range(FIRST_MOE_LAYER, FIRST_MOE_LAYER + NUM_MOE_LAYERS)
        for expert in range(NUM_EXPERTS)
    ]


def slots_path(pack_dir: str | os.PathLike[str]) -> str:
    return os.path.join(os.fspath(pack_dir), SLOTS_FILE)


def manifest_path(pack_dir: str | os.PathLike[str]) -> str:
    return os.path.join(os.fspath(pack_dir), MANIFEST_FILE)


# ---------------------------------------------------------------------------
# Small static helpers
# ---------------------------------------------------------------------------
def _sha256_file(path: str | os.PathLike[str], chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _fsync_dir(path: str | os.PathLike[str]) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_all(f: Any, buf: Any) -> None:
    """Write a full buffer (bytes / bytearray / 1-D memoryview) to a raw file."""
    mv = memoryview(buf)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    total = mv.nbytes
    off = 0
    while off < total:
        n = f.write(mv[off:])
        if n is None or n <= 0:
            raise OSError(f"short write: wrote {off} of {total} bytes")
        off += n


def _read_exact(f: Any, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining:
        b = f.read(remaining)
        if not b:
            raise ExpertPackError(f"short read: wanted {n} bytes, got {n - remaining}")
        chunks.append(b)
        remaining -= len(b)
    if len(chunks) == 1:
        return chunks[0]
    return b"".join(chunks)


def _tensor_bytes(t: torch.Tensor) -> memoryview:
    """Raw bytes of a BF16 tensor, row-major contiguous, without copying twice."""
    if t.dtype != torch.bfloat16:
        raise ExpertPackError(f"expected bfloat16 tensor, got {t.dtype}")
    t = t.contiguous()
    return memoryview(t.view(torch.uint8).numpy())


def _read_model_revision(model_dir: str) -> str | None:
    meta = os.path.join(
        model_dir, ".cache", "huggingface", "download", "config.json.metadata"
    )
    try:
        with open(meta, encoding="utf-8") as f:
            first = f.readline().strip()
    except OSError:
        return None
    return first if re.fullmatch(r"[0-9a-f]{40}", first) else None


def _validate_model_config(model_dir: str) -> tuple[dict[str, Any], str]:
    path = os.path.join(model_dir, "config.json")
    with open(path, "rb") as f:
        raw = f.read()
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ExpertPackError(f"invalid config.json: {e}") from None
    expected = {
        "num_hidden_layers": NUM_LAYERS,
        "first_k_dense_replace": FIRST_MOE_LAYER,
        "moe_layer_freq": 1,
        "n_routed_experts": NUM_EXPERTS,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
    }
    bad = {
        k: {"got": cfg.get(k), "expected": v}
        for k, v in expected.items()
        if cfg.get(k) != v
    }
    if bad:
        raise ExpertPackError(f"config.json does not match pack geometry: {bad}")
    if str(cfg.get("torch_dtype", "")).lower() not in ("bfloat16", "bf16"):
        raise ExpertPackError(
            f"config.json torch_dtype={cfg.get('torch_dtype')!r}, expected bfloat16"
        )
    return cfg, hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Lazy source-checkpoint reader
# ---------------------------------------------------------------------------
class _ExpertSource:
    """Lazily reads routed-expert tensors from the checkpoint's safetensors shards.

    A single ``safe_open`` handle is kept per shard for the lifetime of the
    reader; only the tensors of the expert being packed are materialized.
    """

    def __init__(self, model_dir: str | os.PathLike[str]):
        self.model_dir = os.path.abspath(os.fspath(model_dir))
        self.config, self.config_sha256 = _validate_model_config(self.model_dir)
        self.model_revision = _read_model_revision(self.model_dir)

        index_path = os.path.join(self.model_dir, "model.safetensors.index.json")
        with open(index_path, "rb") as f:
            raw = f.read()
        self.index_sha256 = hashlib.sha256(raw).hexdigest()
        try:
            index = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ExpertPackError(f"invalid model index: {e}") from None
        wm = index.get("weight_map")
        if not isinstance(wm, dict):
            raise ExpertPackError("model index has no weight_map object")
        self.weight_map: dict[str, str] = wm

        entries: list[dict[str, str] | None] = [None] * NUM_SLOTS
        unexpected: list[str] = []
        for name in wm:
            m = _EXPERT_TENSOR_RE.match(name)
            if m is None:
                if ".mlp.experts." in name and "shared_experts" not in name:
                    unexpected.append(name)
                continue
            layer, expert, comp = int(m.group(1)), int(m.group(2)), m.group(3)
            try:
                slot = expert_slot(layer, expert)
            except ExpertPackError:
                unexpected.append(name)
                continue
            entry = entries[slot]
            if entry is None:
                entry = entries[slot] = {}
            if comp in entry:
                raise ExpertPackError(f"duplicate expert tensor {name}")
            entry[comp] = name
        missing: list[tuple[int, list[str]]] = []
        names: list[tuple[str, str, str]] = []
        for slot in range(NUM_SLOTS):
            entry = entries[slot] or {}
            miss = [c for c in _COMPONENTS if c not in entry]
            if miss:
                missing.append((slot, miss))
            else:
                names.append((entry["gate_proj"], entry["up_proj"], entry["down_proj"]))
        if missing or unexpected:
            raise ExpertPackError(
                "expert tensor set is incomplete/irregular: "
                f"missing={missing[:4]} ({len(missing)} slots), "
                f"unexpected={unexpected[:4]} ({len(unexpected)} names)"
            )
        self.expert_names = names

        used_shards = sorted({wm[n] for triple in names for n in triple})
        self.shard_files: dict[str, str] = {}
        for shard in used_shards:
            p = os.path.join(self.model_dir, shard)
            if not os.path.isfile(p):
                raise ExpertPackError(f"safetensors shard not found: {p}")
            self.shard_files[shard] = p

        self._handles: dict[str, Any] = {}
        self._stack = contextlib.ExitStack()

    def __enter__(self) -> _ExpertSource:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self._handles.clear()
        self._stack.close()

    def _handle(self, shard: str) -> Any:
        h = self._handles.get(shard)
        if h is None:
            from safetensors import safe_open

            h = self._stack.enter_context(
                safe_open(self.shard_files[shard], framework="pt", device="cpu")
            )
            self._handles[shard] = h
        return h

    def _get(self, name: str, shape: tuple[int, int]) -> torch.Tensor:
        shard = self.weight_map[name]
        t = self._handle(shard).get_tensor(name)
        if t.dtype != torch.bfloat16:
            raise ExpertPackError(f"{name}: dtype {t.dtype}, expected torch.bfloat16")
        if tuple(t.shape) != shape:
            raise ExpertPackError(f"{name}: shape {tuple(t.shape)}, expected {shape}")
        return t

    def read_expert_slot(
        self, slot: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0 <= slot < NUM_SLOTS:
            raise ExpertPackError(f"slot {slot} outside range 0..{NUM_SLOTS - 1}")
        gate_name, up_name, down_name = self.expert_names[slot]
        gate = self._get(gate_name, (INTER, HIDDEN))
        up = self._get(up_name, (INTER, HIDDEN))
        down = self._get(down_name, (HIDDEN, INTER))
        return gate, up, down

    def read_expert(
        self, layer: int, expert: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.read_expert_slot(expert_slot(layer, expert))


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------
def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX_RE.match(value))


def validate_manifest(manifest: Any) -> list[str]:
    """Return a list of problems with ``manifest`` (empty list means valid).

    The manifest must describe exactly the canonical DeepSeek-V2-Lite layout
    implemented by this module.
    """
    if not isinstance(manifest, dict):
        return [f"manifest is {type(manifest).__name__}, expected object"]
    errors: list[str] = []
    for key in _REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            errors.append(f"missing key {key!r}")
    if errors:
        return errors

    if manifest["format"] != FORMAT:
        errors.append(f"format {manifest['format']!r} != {FORMAT!r}")
    if manifest["version"] != VERSION:
        errors.append(f"version {manifest['version']!r} != {VERSION!r}")
    if not isinstance(manifest["model"], str) or not manifest["model"]:
        errors.append("model must be a non-empty string")
    if not isinstance(manifest["model_path"], str) or not manifest["model_path"]:
        errors.append("model_path must be a non-empty string")
    if manifest["dtype"] != "bfloat16":
        errors.append(f"dtype {manifest['dtype']!r} != 'bfloat16'")
    if manifest["quantization"] != "none":
        errors.append(f"quantization {manifest['quantization']!r} != 'none'")
    if not isinstance(manifest["packing"], str) or not manifest["packing"]:
        errors.append("packing must be a non-empty string")
    if manifest["slots_file"] != SLOTS_FILE:
        errors.append(f"slots_file {manifest['slots_file']!r} != {SLOTS_FILE!r}")
    if not isinstance(manifest["slot_index"], str) or not manifest["slot_index"]:
        errors.append("slot_index must be a non-empty string")

    ints = {
        "num_layers": NUM_LAYERS,
        "first_moe_layer": FIRST_MOE_LAYER,
        "num_moe_layers": NUM_MOE_LAYERS,
        "num_experts": NUM_EXPERTS,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
        "w13_bytes": W13_BYTES,
        "w2_bytes": W2_BYTES,
        "slot_bytes": SLOT_BYTES,
        "slot_stride": SLOT_STRIDE,
        "num_slots": NUM_SLOTS,
        "file_bytes": NUM_SLOTS * SLOT_STRIDE,
    }
    for key, expected in ints.items():
        value = manifest[key]
        if isinstance(value, bool) or not isinstance(value, int) or value != expected:
            errors.append(f"{key}={value!r}, expected {expected}")
    if list(manifest["w13_shape"]) != list(W13_SHAPE):
        errors.append(f"w13_shape={manifest['w13_shape']!r} != {list(W13_SHAPE)}")
    if list(manifest["w2_shape"]) != list(W2_SHAPE):
        errors.append(f"w2_shape={manifest['w2_shape']!r} != {list(W2_SHAPE)}")

    hashes = manifest["expert_sha256"]
    if not isinstance(hashes, list) or len(hashes) != NUM_SLOTS:
        errors.append(
            "expert_sha256 must be a list of "
            f"{NUM_SLOTS} hex digests (got {type(hashes).__name__} "
            f"len={len(hashes) if isinstance(hashes, list) else 'n/a'})"
        )
    elif not all(_is_hex64(h) for h in hashes):
        errors.append("expert_sha256 contains a non-sha256 hex string")
    if not _is_hex64(manifest["model_index_sha256"]):
        errors.append("model_index_sha256 must be a 64-char lowercase hex string")

    created = manifest["created_at"]
    if not isinstance(created, str) or not created:
        errors.append("created_at must be an ISO-8601 UTC string")
    else:
        try:
            datetime.fromisoformat(created.replace("Z", "+00:00"))
        except ValueError:
            errors.append(f"created_at {created!r} is not ISO-8601")
    for key in ("elapsed_seconds", "read_mb_s", "write_mb_s"):
        value = manifest[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{key} must be a number")
        elif value < 0 or value != value:
            errors.append(f"{key}={value!r} is invalid")
    if manifest.get("file_sha256") is not None and not _is_hex64(
        manifest["file_sha256"]
    ):
        errors.append("file_sha256 must be null or a 64-char hex string")
    if manifest.get("model_revision") is not None and not isinstance(
        manifest["model_revision"], str
    ):
        errors.append("model_revision must be null or a string")
    if "config_sha256" in manifest and not _is_hex64(manifest["config_sha256"]):
        errors.append("config_sha256 must be a 64-char hex string")
    return errors


def manifest_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    """Copy of ``manifest`` without the large ``expert_sha256`` list."""
    out = {k: v for k, v in manifest.items() if k != "expert_sha256"}
    hashes = manifest.get("expert_sha256")
    if isinstance(hashes, list):
        out["expert_sha256_count"] = len(hashes)
        out["expert_sha256_first"] = hashes[0] if hashes else None
        out["expert_sha256_last"] = hashes[-1] if hashes else None
        out["expert_sha256_sha256"] = hashlib.sha256(
            "".join(hashes).encode("ascii")
        ).hexdigest()
    return out


def load_manifest(
    pack_dir: str | os.PathLike[str], *, validate: bool = True
) -> dict[str, Any]:
    """Load ``<pack_dir>/manifest.json`` and (by default) validate its schema."""
    path = manifest_path(pack_dir)
    try:
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
    except FileNotFoundError:
        raise ExpertPackError(f"manifest not found: {path}") from None
    except json.JSONDecodeError as e:
        raise ExpertPackError(f"manifest is not valid JSON ({path}): {e}") from None
    if validate:
        errors = validate_manifest(manifest)
        if errors:
            raise ExpertPackError(f"invalid manifest {path}: " + "; ".join(errors[:8]))
    return manifest


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------
def _base_manifest(source: _ExpertSource) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "version": VERSION,
        "model": MODEL_NAME,
        "model_id": MODEL_ID,
        "model_path": source.model_dir,
        "model_revision": source.model_revision,
        "dtype": "bfloat16",
        "quantization": "none",
        "packing": PACKING,
        "num_layers": NUM_LAYERS,
        "first_moe_layer": FIRST_MOE_LAYER,
        "num_moe_layers": NUM_MOE_LAYERS,
        "num_experts": NUM_EXPERTS,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
        "w13_shape": list(W13_SHAPE),
        "w2_shape": list(W2_SHAPE),
        "w13_bytes": W13_BYTES,
        "w2_bytes": W2_BYTES,
        "slot_bytes": SLOT_BYTES,
        "slot_stride": SLOT_STRIDE,
        "num_slots": NUM_SLOTS,
        "slots_file": SLOTS_FILE,
        "slot_index": SLOT_INDEX_RULE,
        "slot_key_format": SLOT_KEY_PREFIX + "l%02d/e%02d",
        "file_bytes": NUM_SLOTS * SLOT_STRIDE,
        "model_index_sha256": source.index_sha256,
        "config_sha256": source.config_sha256,
    }


def _now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _try_reuse_pack(
    model_dir: str, pack_dir: str, *, progress: bool
) -> dict[str, Any] | None:
    """Return a reuse summary when an existing pack is complete and sampled-valid."""
    spath, mpath = slots_path(pack_dir), manifest_path(pack_dir)
    if not (os.path.isfile(spath) and os.path.isfile(mpath)):
        return None
    try:
        manifest = load_manifest(pack_dir)
    except ExpertPackError as e:
        if progress:
            print(f"[pack] existing pack unusable: {e}", file=sys.stderr, flush=True)
        return None

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    try:
        index_sha = _sha256_file(index_path, 1 << 20)
    except OSError as e:
        if progress:
            print(f"[pack] cannot read source index: {e}", file=sys.stderr, flush=True)
        return None
    if index_sha != manifest["model_index_sha256"]:
        if progress:
            print(
                "[pack] existing pack is from a different checkpoint index",
                file=sys.stderr,
                flush=True,
            )
        return None
    try:
        actual_size = os.path.getsize(spath)
    except OSError:
        return None
    if actual_size != manifest["file_bytes"]:
        if progress:
            print(
                "[pack] existing slots.bin has unexpected size",
                file=sys.stderr,
                flush=True,
            )
        return None

    # Cheap sampled integrity check before trusting an existing store.
    try:
        with open(spath, "rb", buffering=0) as f:
            for slot in (0, NUM_SLOTS // 2, NUM_SLOTS - 1):
                f.seek(slot * SLOT_STRIDE)
                digest = hashlib.sha256(_read_exact(f, SLOT_BYTES)).hexdigest()
                if digest != manifest["expert_sha256"][slot]:
                    if progress:
                        print(
                            "[pack] existing pack failed sampled sha256 at slot "
                            f"{slot}",
                            file=sys.stderr,
                            flush=True,
                        )
                    return None
    except (OSError, ExpertPackError):
        return None

    if progress:
        print(
            f"[pack] reusing valid existing pack at {pack_dir} "
            f"(created_at={manifest.get('created_at')}); use --force to rebuild",
            file=sys.stderr,
            flush=True,
        )
    return {
        "built": False,
        "reused": True,
        "pack_dir": pack_dir,
        "slots_path": spath,
        "manifest_path": mpath,
        "manifest": manifest,
        "elapsed_seconds": manifest["elapsed_seconds"],
        "read_bytes": manifest.get("read_bytes", manifest["file_bytes"]),
        "write_bytes": manifest.get("write_bytes", manifest["file_bytes"]),
        "read_mb_s": manifest["read_mb_s"],
        "write_mb_s": manifest["write_mb_s"],
        "file_sha256": manifest.get("file_sha256"),
        "timings": None,
    }


def pack_experts(
    model_dir: str | os.PathLike[str],
    pack_dir: str | os.PathLike[str] = DEFAULT_PACK_DIR,
    *,
    force: bool = False,
    flush_bytes: int = DEFAULT_FLUSH_BYTES,
    progress: bool = True,
    compute_file_sha256: bool = False,
    space_margin_bytes: int = DEFAULT_SPACE_MARGIN_BYTES,
) -> dict[str, Any]:
    """Build (or reuse) the authoritative BF16 expert pack.

    Reads only the routed-expert tensors lazily from the safetensors shards in
    ``model_dir`` in slot order, streams ``[w13 | w2]`` bytes into
    ``<pack_dir>/slots.bin.tmp`` while hashing every slot, fsyncs, atomically
    renames it to ``slots.bin``, then publishes ``manifest.json`` the same way.
    On failure the ``.tmp`` files are removed and previously published files
    are left untouched (unless failure happens after ``slots.bin`` is renamed
    but before the manifest is, which is a sub-millisecond window).

    Returns a summary dict; ``manifest`` is the dict that was published.
    """
    model_dir = os.path.abspath(os.fspath(model_dir))
    pack_dir = os.path.abspath(os.fspath(pack_dir))
    os.makedirs(pack_dir, exist_ok=True)

    if not force:
        reused = _try_reuse_pack(model_dir, pack_dir, progress=progress)
        if reused is not None:
            return reused

    if flush_bytes <= 0:
        raise ExpertPackError("flush_bytes must be positive")
    spath, mpath = slots_path(pack_dir), manifest_path(pack_dir)
    tmp_slots, tmp_manifest = spath + ".tmp", mpath + ".tmp"

    source = _ExpertSource(model_dir)
    manifest = _base_manifest(source)
    file_bytes = manifest["file_bytes"]

    # Pre-flight: the new slots file must fit next to any existing pack, with margin.
    free = shutil.disk_usage(pack_dir).free
    need = file_bytes + int(space_margin_bytes)
    if free < need:
        source.close()
        raise ExpertPackError(
            f"insufficient free space in {pack_dir}: have {free:,} B, "
            f"need {need:,} B ({file_bytes:,} slots + "
            f"{int(space_margin_bytes):,} margin)"
        )

    hashes: list[str] = []
    read_bytes = 0
    write_bytes = 0
    read_time = 0.0
    hash_time = 0.0
    write_time = 0.0
    fsync_time = 0.0
    file_hasher = hashlib.sha256() if compute_file_sha256 else None
    start = time.perf_counter()
    last_report = start
    pending = bytearray()
    publish_time = 0.0

    def _flush_pending(f: Any) -> None:
        nonlocal write_bytes, write_time
        if not pending:
            return
        t = time.perf_counter()
        _write_all(f, pending)
        write_bytes += len(pending)
        pending.clear()
        write_time += time.perf_counter() - t

    try:
        with source, open(tmp_slots, "wb", buffering=0) as f:
            for layer in range(FIRST_MOE_LAYER, FIRST_MOE_LAYER + NUM_MOE_LAYERS):
                for expert in range(NUM_EXPERTS):
                    slot = expert_slot(layer, expert)
                    t = time.perf_counter()
                    gate, up, down = source.read_expert_slot(slot)
                    read_bytes += W13_BYTES + W2_BYTES
                    read_time += time.perf_counter() - t

                    t = time.perf_counter()
                    h = hashlib.sha256()
                    for tensor in (gate, up, down):
                        mv = _tensor_bytes(tensor)
                        h.update(mv)
                        if file_hasher is not None:
                            file_hasher.update(mv)
                        pending.extend(mv)
                    hashes.append(h.hexdigest())
                    hash_time += time.perf_counter() - t

                    if len(pending) >= flush_bytes:
                        _flush_pending(f)
                now = time.perf_counter()
                if progress and (now - last_report >= 1.0 or layer == FIRST_MOE_LAYER):
                    done = (layer - FIRST_MOE_LAYER + 1) * NUM_EXPERTS
                    gb = done * SLOT_BYTES / 1e9
                    rate = done * SLOT_BYTES / (now - start) / 1e6
                    n_layers = FIRST_MOE_LAYER + NUM_MOE_LAYERS - 1
                    print(
                        f"[pack] layer {layer:02d}/{n_layers} "
                        f"done: {done}/{NUM_SLOTS} slots, {gb:.2f} GB, "
                        f"{now - start:.1f}s, {rate:.0f} MB/s effective",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_report = now
            _flush_pending(f)
            t = time.perf_counter()
            os.fsync(f.fileno())
            fsync_time += time.perf_counter() - t

        if len(hashes) != NUM_SLOTS or write_bytes != file_bytes:
            raise ExpertPackError(
                f"internal size mismatch: hashes={len(hashes)} "
                f"write_bytes={write_bytes} file_bytes={file_bytes}"
            )

        # Publish: slots.bin.tmp -> slots.bin, then manifest.json.tmp -> manifest.json.
        publish_start = time.perf_counter()
        os.replace(tmp_slots, spath)
        _fsync_dir(pack_dir)
        publish_time = time.perf_counter() - publish_start
        build_elapsed = time.perf_counter() - start

        manifest["expert_sha256"] = hashes
        manifest["created_at"] = _now_utc()
        manifest["elapsed_seconds"] = round(build_elapsed, 3)
        manifest["read_bytes"] = read_bytes
        manifest["write_bytes"] = write_bytes
        manifest["read_mb_s"] = round(read_bytes / build_elapsed / 1e6, 1)
        manifest["write_mb_s"] = round(write_bytes / build_elapsed / 1e6, 1)
        if file_hasher is not None:
            manifest["file_sha256"] = file_hasher.hexdigest()

        errors = validate_manifest(manifest)
        if errors:
            raise ExpertPackError(
                "internal error: manifest failed validation: " + "; ".join(errors[:5])
            )

        payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        with open(tmp_manifest, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_manifest, mpath)
        _fsync_dir(pack_dir)
        total_elapsed = time.perf_counter() - start
    except BaseException:
        for p in (tmp_slots, tmp_manifest):
            with contextlib.suppress(OSError):
                os.unlink(p)
        raise

    summary = {
        "built": True,
        "reused": False,
        "pack_dir": pack_dir,
        "slots_path": spath,
        "manifest_path": mpath,
        "manifest": manifest,
        "elapsed_seconds": round(build_elapsed, 3),
        "elapsed_total_seconds": round(total_elapsed, 3),
        "read_bytes": read_bytes,
        "write_bytes": write_bytes,
        "read_mb_s": manifest["read_mb_s"],
        "write_mb_s": manifest["write_mb_s"],
        "file_sha256": manifest.get("file_sha256"),
        "timings": {
            "read_seconds": round(read_time, 3),
            "hash_seconds": round(hash_time, 3),
            "write_seconds": round(write_time, 3),
            "fsync_seconds": round(fsync_time, 3),
            "slots_publish_seconds": round(publish_time, 3),
            "total_seconds": round(total_elapsed, 3),
        },
    }
    if progress:
        print(
            f"[pack] built {spath}: {file_bytes:,} B in {build_elapsed:.2f}s "
            f"(read {manifest['read_mb_s']:.0f} MB/s, write "
            f"{manifest['write_mb_s']:.0f} MB/s); manifest {mpath}",
            file=sys.stderr,
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# In-place repair
# ---------------------------------------------------------------------------
def repair_slot(
    pack_dir: str | os.PathLike[str],
    manifest: dict[str, Any] | str | os.PathLike[str] | None,
    slot: int,
    model_dir: str | os.PathLike[str] | None = None,
) -> None:
    """Rewrite one slot in place from the source checkpoint tensors, fsynced.

    ``manifest`` is the dict from :func:`load_manifest` (a manifest path or
    ``None`` is also accepted).  ``model_dir`` defaults to
    ``manifest["model_path"]``.  The slot is read from the source checkpoint,
    its sha256 is checked against ``manifest["expert_sha256"][slot]`` before
    anything is written, then written with a single ``pwrite`` at
    ``slot * slot_stride`` on the existing ``slots.bin`` inode and fsynced;
    the written bytes are read back and re-hashed before returning.  Because
    the file is never renamed or truncated, an engine holding ``slots.bin``
    open sees the repaired bytes.  The caller must ensure the slot is not
    concurrently read/written by the engine (expert held out of use / quiesced).
    """
    pack_dir = os.path.abspath(os.fspath(pack_dir))
    if manifest is None:
        manifest = load_manifest(pack_dir)
    elif isinstance(manifest, (str, os.PathLike)):
        mpath = os.fspath(manifest)
        if os.path.isdir(mpath):
            manifest = load_manifest(mpath)
        else:
            manifest = load_manifest(os.path.dirname(os.path.abspath(mpath)))
    if not isinstance(manifest, dict):
        raise ExpertPackError("manifest must be a dict, a path, or None")

    if isinstance(slot, bool) or not isinstance(slot, int):
        raise ExpertPackError(f"slot must be an int, got {slot!r}")
    hashes = manifest.get("expert_sha256")
    if not isinstance(hashes, list) or not 0 <= slot < len(hashes):
        raise ExpertPackError(
            f"slot {slot} outside manifest expert_sha256 range "
            f"(len={len(hashes) if isinstance(hashes, list) else 'n/a'})"
        )
    if (
        manifest.get("slot_bytes") != SLOT_BYTES
        or manifest.get("slot_stride") != SLOT_STRIDE
    ):
        raise ExpertPackError(
            "manifest slot_bytes/slot_stride do not match this module's layout: "
            f"slot_bytes={manifest.get('slot_bytes')!r}, "
            f"slot_stride={manifest.get('slot_stride')!r}"
        )
    first = manifest.get("first_moe_layer", FIRST_MOE_LAYER)
    num_experts = manifest.get("num_experts", NUM_EXPERTS)
    if first != FIRST_MOE_LAYER or num_experts != NUM_EXPERTS:
        raise ExpertPackError(
            "manifest first_moe_layer/num_experts do not match this module's layout"
        )
    if not 0 <= slot < NUM_SLOTS:
        raise ExpertPackError(f"slot {slot} outside range 0..{NUM_SLOTS - 1}")
    layer, expert = slot_to_layer_expert(slot)

    src_model_dir = model_dir if model_dir is not None else manifest.get("model_path")
    if not src_model_dir:
        raise ExpertPackError(
            "repair_slot: no model_dir argument and manifest has no model_path"
        )
    src_model_dir = os.fspath(src_model_dir)
    if not os.path.isabs(src_model_dir):
        candidate = os.path.join(pack_dir, src_model_dir)
        if os.path.isdir(candidate):
            src_model_dir = candidate

    spath = os.path.join(pack_dir, manifest.get("slots_file") or SLOTS_FILE)
    offset = slot * SLOT_STRIDE
    expected_sha = hashes[slot]

    source = _ExpertSource(src_model_dir)
    try:
        gate, up, down = source.read_expert_slot(slot)
        data = bytearray()
        h = hashlib.sha256()
        for tensor in (gate, up, down):
            mv = _tensor_bytes(tensor)
            h.update(mv)
            data.extend(mv)
    finally:
        source.close()
    if len(data) != SLOT_BYTES:
        raise ExpertPackError(
            f"reconstructed slot {slot} has {len(data)} B, expected {SLOT_BYTES}"
        )
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha:
        raise ExpertPackError(
            f"repair_slot: source bytes for slot {slot} (layer {layer}, expert "
            f"{expert}) hash {actual_sha} != manifest {expected_sha}; refusing to write"
        )

    try:
        fd = os.open(spath, os.O_RDWR)
    except FileNotFoundError:
        raise ExpertPackError(f"slots file not found: {spath}") from None
    try:
        size = os.fstat(fd).st_size
        if size < offset + SLOT_BYTES:
            # A truncated slot file (short-read fault): extend only up to the
            # end of the slot being repaired.  Extending to the full pack size
            # would turn untouched trailing slots into silent zero experts;
            # extending to this slot's end lets the full-slot pwrite below
            # restore it while later slots still surface as short reads.
            os.ftruncate(fd, offset + SLOT_BYTES)
        mv = memoryview(data)
        written = 0
        while written < SLOT_BYTES:
            n = os.pwrite(fd, mv[written:], offset + written)
            if n <= 0:
                raise OSError(
                    f"short pwrite at slot {slot}: wrote {written}/{SLOT_BYTES} B"
                )
            written += n
        # Read back through the same inode and verify before declaring durability.
        readback = bytearray()
        pos = 0
        while pos < SLOT_BYTES:
            chunk = os.pread(fd, min(8 << 20, SLOT_BYTES - pos), offset + pos)
            if not chunk:
                raise OSError(f"short pread after repair at slot {slot}")
            readback.extend(chunk)
            pos += len(chunk)
        readback_sha = hashlib.sha256(readback).hexdigest()
        if readback_sha != expected_sha:
            raise ExpertPackError(
                f"repair_slot: readback hash {readback_sha} != manifest "
                f"{expected_sha} for slot {slot}"
            )
        os.fsync(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def pick_sample_slots(count: int) -> list[int]:
    """Deterministic sample: slot 0, slot NUM_SLOTS-1 and ``count - 2`` random."""
    count = max(0, min(int(count), NUM_SLOTS))
    if count == 0:
        return []
    slots = [0]
    if count > 1:
        slots.append(NUM_SLOTS - 1)
    if count > 2:
        middle = list(range(1, NUM_SLOTS - 1))
        rng = random.Random(SOURCE_SAMPLE_SEED)
        slots.extend(rng.sample(middle, count - 2))
    return sorted(set(slots))


def verify_pack(
    pack_dir: str | os.PathLike[str],
    model_dir: str | os.PathLike[str] | None = None,
    sample_slots: Iterable[int] | None = None,
    *,
    source_sample_size: int = DEFAULT_SOURCE_SAMPLES,
    progress: bool = True,
) -> dict[str, Any]:
    """Verify manifest, slot hashes, and (optionally) bytes against the source.

    * ``sample_slots is None`` (default): sequentially re-read all 1664 slots
      and compare each sha256 with ``manifest["expert_sha256"]`` (this is also
      where the whole-file sha256 is recomputed).  When ``model_dir`` is given,
      a deterministic sample of ``source_sample_size`` slots (slot 0, slot
      1663 and random slots) is additionally decoded and compared to the
      source tensors with ``torch.equal``.
    * ``sample_slots=[...]``: only hash/scan those slots; when ``model_dir`` is
      given every listed slot is source-compared.

    Returns a result dict with ``ok`` and pass/fail counts; it does not raise
    for verify failures (missing manifest/file yields ``ok=False`` + errors).
    """
    pack_dir = os.path.abspath(os.fspath(pack_dir))
    started = time.perf_counter()
    errors: list[str] = []
    result: dict[str, Any] = {"ok": False, "pack_dir": pack_dir}
    spath, mpath = slots_path(pack_dir), manifest_path(pack_dir)
    result["manifest_path"] = mpath
    result["slots_path"] = spath

    def _ret(ok: bool) -> dict[str, Any]:
        result["ok"] = bool(ok and not errors)
        result["errors"] = errors
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        if progress:
            print(
                f"[verify] ok={result['ok']} "
                f"scanned={result.get('slots_scanned', 0)} "
                f"hash_ok={result.get('slot_sha256_ok', 0)} "
                f"src_compared={result.get('source_compared', 0)} "
                f"src_equal={result.get('source_equal', 0)} "
                f"errors={len(errors)} in {result['elapsed_seconds']:.2f}s",
                file=sys.stderr,
                flush=True,
            )
        return result

    # 1. Manifest schema.
    try:
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        errors.append(f"cannot read manifest {mpath}: {e}")
        return _ret(False)
    errors.extend(validate_manifest(manifest))
    if errors:
        return _ret(False)
    result["manifest_valid"] = True
    result["manifest"] = manifest_summary(manifest)

    # 2. slots.bin geometry.
    try:
        actual_size = os.path.getsize(spath)
    except OSError as e:
        errors.append(f"cannot stat slots file {spath}: {e}")
        return _ret(False)
    expected_size = manifest["file_bytes"]
    result["file_bytes_expected"] = expected_size
    result["file_bytes_actual"] = actual_size
    file_size_ok = actual_size == expected_size == NUM_SLOTS * SLOT_STRIDE
    result["file_size_ok"] = file_size_ok
    if not file_size_ok:
        errors.append(
            f"slots.bin size {actual_size} != expected {expected_size} "
            f"({NUM_SLOTS} * {SLOT_STRIDE})"
        )
        return _ret(False)

    # 3. Source checkpoint identity (when supplied).
    source: _ExpertSource | None = None
    model_index_ok: bool | None = None
    if model_dir is not None:
        try:
            source = _ExpertSource(model_dir)
            result["model_dir"] = source.model_dir
            result["model_index_sha256_expected"] = manifest["model_index_sha256"]
            result["model_index_sha256_actual"] = source.index_sha256
            model_index_ok = source.index_sha256 == manifest["model_index_sha256"]
            result["model_index_ok"] = model_index_ok
            if not model_index_ok:
                errors.append(
                    "model.safetensors.index.json sha256 differs from manifest: "
                    f"{source.index_sha256} != {manifest['model_index_sha256']}"
                )
            if "config_sha256" in manifest:
                config_ok = source.config_sha256 == manifest["config_sha256"]
                result["config_ok"] = config_ok
                if not config_ok:
                    errors.append("config.json sha256 differs from manifest")
            if not model_index_ok:
                # Different checkpoint: do not compare bytes against it.
                source.close()
                source = None
        except (ExpertPackError, OSError) as e:
            errors.append(f"cannot use model_dir {model_dir}: {e}")
            source = None

    # 4. Which slots to scan and source-compare.
    if sample_slots is None:
        scan_all = True
        scan_slots = list(range(NUM_SLOTS))
        source_slots = pick_sample_slots(source_sample_size) if source else []
    else:
        scan_all = False
        scan_slots = sorted({int(s) for s in sample_slots})
        if not scan_slots:
            errors.append("sample_slots is empty")
            return _ret(False)
        for s in scan_slots:
            if not 0 <= s < NUM_SLOTS:
                errors.append(f"sample slot {s} outside range 0..{NUM_SLOTS - 1}")
                return _ret(False)
        source_slots = list(scan_slots) if source else []
    result["scan_mode"] = "full" if scan_all else "sampled"
    result["slots_scanned"] = len(scan_slots)

    # 5. Hash every scanned slot (chunked) and optionally the whole file.
    hash_ok = 0
    hash_failed: list[int] = []
    read_bytes = 0
    global_hasher = hashlib.sha256() if scan_all else None
    expected_hashes = manifest["expert_sha256"]
    scan_started = time.perf_counter()
    try:
        with open(spath, "rb", buffering=0) as f:
            if scan_all:
                for slot in range(NUM_SLOTS):
                    h = hashlib.sha256()
                    remaining = SLOT_BYTES
                    while remaining:
                        chunk = f.read(min(VERIFY_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise ExpertPackError(
                                f"short read in slots.bin at slot {slot} "
                                f"({SLOT_BYTES - remaining} of {SLOT_BYTES} B)"
                            )
                        h.update(chunk)
                        if global_hasher is not None:
                            global_hasher.update(chunk)
                        remaining -= len(chunk)
                        read_bytes += len(chunk)
                    if h.hexdigest() == expected_hashes[slot]:
                        hash_ok += 1
                    else:
                        hash_failed.append(slot)
                    if progress and (slot + 1) % 256 == 0:
                        rate = read_bytes / (time.perf_counter() - scan_started) / 1e6
                        print(
                            f"[verify] hash scan {slot + 1}/{NUM_SLOTS} slots, "
                            f"{read_bytes / 1e9:.2f} GB, {rate:.0f} MB/s",
                            file=sys.stderr,
                            flush=True,
                        )
            else:
                for slot in scan_slots:
                    f.seek(slot * SLOT_STRIDE)
                    h = hashlib.sha256()
                    remaining = SLOT_BYTES
                    while remaining:
                        chunk = f.read(min(VERIFY_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise ExpertPackError(
                                f"short read in slots.bin at slot {slot}"
                            )
                        h.update(chunk)
                        remaining -= len(chunk)
                        read_bytes += len(chunk)
                    if h.hexdigest() == expected_hashes[slot]:
                        hash_ok += 1
                    else:
                        hash_failed.append(slot)
    except (OSError, ExpertPackError) as e:
        errors.append(f"hash scan failed: {e}")
        return _ret(False)

    scan_seconds = time.perf_counter() - scan_started
    result["slot_sha256_ok"] = hash_ok
    result["slot_sha256_failed"] = hash_failed[:64]
    result["slot_sha256_failed_count"] = len(hash_failed)
    if hash_failed:
        errors.append(
            f"slot sha256 mismatch for {len(hash_failed)} slot(s): {hash_failed[:16]}"
        )
    result["slot_read_bytes"] = read_bytes
    result["slot_read_seconds"] = round(scan_seconds, 3)
    result["slot_read_mb_s"] = (
        round(read_bytes / scan_seconds / 1e6, 1) if scan_seconds > 0 else None
    )
    if global_hasher is not None:
        result["file_sha256"] = global_hasher.hexdigest()
        expected_file_sha = manifest.get("file_sha256")
        if expected_file_sha is not None:
            file_sha_ok = expected_file_sha == result["file_sha256"]
            result["file_sha256_manifest"] = expected_file_sha
            result["file_sha256_ok"] = file_sha_ok
            if not file_sha_ok:
                errors.append(
                    f"slots.bin sha256 {result['file_sha256']} != manifest "
                    f"file_sha256 {expected_file_sha}"
                )
        else:
            result["file_sha256_manifest"] = None

    # 6. Source tensor comparison with torch.equal on the selected slots.
    source_compared = 0
    source_equal = 0
    source_checks: list[dict[str, Any]] = []
    source_failed: list[dict[str, Any]] = []
    source_read_bytes = 0
    if source is not None and source_slots:
        try:
            with open(spath, "rb", buffering=0) as f:
                for slot in source_slots:
                    layer, expert = slot_to_layer_expert(slot)
                    f.seek(slot * SLOT_STRIDE)
                    raw = bytearray(_read_exact(f, SLOT_BYTES))
                    source_read_bytes += SLOT_BYTES
                    raw_sha = hashlib.sha256(raw).hexdigest()
                    gate, up, down = source.read_expert_slot(slot)
                    gate_b, up_b, down_b = (
                        _tensor_bytes(gate),
                        _tensor_bytes(up),
                        _tensor_bytes(down),
                    )
                    src_h = hashlib.sha256()
                    src_h.update(gate_b)
                    src_h.update(up_b)
                    src_h.update(down_b)
                    src_sha = src_h.hexdigest()

                    w13_ref = torch.cat([gate, up], dim=0)
                    w2_ref = down
                    got = torch.frombuffer(raw, dtype=torch.bfloat16)
                    w13_got = got[:_W13_ELEMS].reshape(W13_SHAPE)
                    w2_got = got[_W13_ELEMS:].reshape(W2_SHAPE)
                    w13_equal = bool(torch.equal(w13_got, w13_ref))
                    w2_equal = bool(torch.equal(w2_got, w2_ref))
                    flat_ref = torch.cat(
                        [gate.reshape(-1), up.reshape(-1), down.reshape(-1)]
                    )
                    flat_equal = bool(torch.equal(got, flat_ref))
                    manifest_hash = expected_hashes[slot]
                    sha_ok = raw_sha == manifest_hash
                    src_sha_ok = src_sha == manifest_hash
                    check = {
                        "slot": slot,
                        "layer": layer,
                        "expert": expert,
                        "w13_equal": w13_equal,
                        "w2_equal": w2_equal,
                        "flat_equal": flat_equal,
                        "slot_sha256_ok": sha_ok,
                        "source_sha256_ok": src_sha_ok,
                    }
                    source_checks.append(check)
                    source_compared += 1
                    if w13_equal and w2_equal and flat_equal and sha_ok and src_sha_ok:
                        source_equal += 1
                    else:
                        source_failed.append(check)
        except (OSError, ExpertPackError) as e:
            errors.append(f"source comparison failed: {e}")
    if source is not None:
        source.close()
    result["source_compared"] = source_compared
    result["source_equal"] = source_equal
    result["source_failed"] = source_failed[:16]
    result["source_checked_slots"] = source_slots
    result["source_checks"] = source_checks
    result["source_read_bytes"] = source_read_bytes
    if source_failed:
        errors.append(f"source comparison failed for {len(source_failed)} slot(s)")

    checks_ok = (
        file_size_ok
        and model_index_ok is not False
        and not hash_failed
        and not source_failed
        and hash_ok == len(scan_slots)
        and source_equal == source_compared
    )
    return _ret(checks_ok)


__all__ = [
    "NUM_LAYERS",
    "FIRST_MOE_LAYER",
    "NUM_MOE_LAYERS",
    "NUM_EXPERTS",
    "HIDDEN",
    "INTER",
    "W13_SHAPE",
    "W2_SHAPE",
    "W13_BYTES",
    "W2_BYTES",
    "SLOT_BYTES",
    "SLOT_STRIDE",
    "NUM_SLOTS",
    "DEFAULT_PACK_DIR",
    "FORMAT",
    "VERSION",
    "SLOTS_FILE",
    "MANIFEST_FILE",
    "SLOT_KEY_PREFIX",
    "SLOT_INDEX_RULE",
    "PACKING",
    "ExpertPackError",
    "expert_slot",
    "slot_to_layer_expert",
    "slot_key",
    "slot_offset",
    "all_slot_keys",
    "slots_path",
    "manifest_path",
    "load_manifest",
    "validate_manifest",
    "manifest_summary",
    "pick_sample_slots",
    "pack_experts",
    "repair_slot",
    "verify_pack",
]
