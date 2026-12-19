# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the C++ native KV slot engine and the native_ssd secondary tier.

Engine tests use 64 KiB page-aligned slots (one slot is one aligned transfer);
the tier manager tests reuse the 2 MiB-block helpers from test_fs_tier.
"""

import ctypes
import ctypes.util
import errno
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_offload.tiering.test_fs_tier import (
    _BLOCK_ELEMENTS,
    _make_offloading_spec,
    _page_aligned_rand_tensor,
    _page_aligned_zero_tensor,
    _parent_ctx,
    key,
    make_job,
)
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.tiering.base import StoreOutcome, TieringOffloadingMetrics
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.native_ssd.manager import (
    NativeSsdMetrics,
    NativeSsdTierManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

try:
    from vllm.fs_io_C import NativeKVEngine
except ImportError:  # pragma: no cover - only on unbuilt checkouts
    NativeKVEngine = None  # type: ignore[assignment,misc]

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or NativeKVEngine is None,
    reason="the native KV engine and RLIMIT_FSIZE tests require Linux",
)

_SLOT_BYTES = 64 * 1024
_ALIGN = 4096
_QWEN3_SLOT_BYTES = 7_340_032
_QWEN3_MODEL = "Qwen/Qwen3-0.6B"
_QWEN3_LAYERS = tuple(f"model.layers.{i}.self_attn.attn" for i in range(28))
_CTX = ReqContext(req_id="test")


# ---------------------------------------------------------------------------
# Engine helpers
# ---------------------------------------------------------------------------


def _fill_chunk(region: torch.Tensor, index: int, seed: int = 1) -> None:
    idx = torch.arange(region.shape[1], dtype=torch.int64)
    region[index] = ((idx * 37 + seed * 101 + (idx >> 8)) % 251).to(torch.uint8)


def _make_region(num_chunks: int, slot_bytes: int = _SLOT_BYTES) -> torch.Tensor:
    region = _page_aligned_zero_tensor(num_chunks, slot_bytes, torch.uint8)
    for i in range(num_chunks):
        _fill_chunk(region, i, seed=i + 1)
    return region


class _Slots:
    """A page-aligned DRAM region plus a NativeKVEngine over one slot file."""

    def __init__(
        self,
        tmp_path,
        *,
        num_slots: int = 4,
        num_chunks: int = 4,
        slot_bytes: int = _SLOT_BYTES,
        o_direct: bool | None = False,
        read_threads: int = 1,
        write_threads: int = 1,
        max_inflight_jobs: int = 8,
        alignment: int = _ALIGN,
        name: str = "slots.bin",
    ):
        self.region = _make_region(num_chunks, slot_bytes)
        self.slot_bytes = slot_bytes
        self.num_slots = num_slots
        self.stride = (slot_bytes + alignment - 1) // alignment * alignment
        self.path = Path(tmp_path) / name
        self.engine = NativeKVEngine(
            str(self.path),
            num_slots,
            slot_bytes,
            self.region.data_ptr(),
            num_chunks,
            slot_bytes,
            read_threads,
            write_threads,
            max_inflight_jobs,
            -1 if o_direct is None else int(bool(o_direct)),
            alignment,
        )

    def chunk(self, index: int) -> bytes:
        return self.region[index].numpy().tobytes()

    def store(self, keys, chunks, job_id: int = 1):
        assert self.engine.submit_store(job_id, keys, chunks) is True
        return self._finish()

    def load(self, keys, chunks, job_id: int = 2):
        assert self.engine.submit_load(job_id, keys, chunks) is True
        return self._finish()

    def _finish(self):
        assert self.engine.drain(5.0) is True
        return self.engine.poll_finished()


def _wait_for_jobs(engine, count: int = 1, timeout: float = 5.0):
    """Poll completed jobs while other directions stay paused."""
    results = []
    deadline = time.monotonic() + timeout
    while len(results) < count:
        results.extend(engine.poll_finished())
        if len(results) >= count:
            break
        assert time.monotonic() < deadline, "timed out waiting for engine jobs"
        time.sleep(0.001)
    return results


@contextmanager
def _file_size_limit(limit: int):
    """Lower RLIMIT_FSIZE for this process and ignore the SIGXFSZ signal."""
    import resource
    import signal

    old_soft, old_hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    old_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    if old_hard != resource.RLIM_INFINITY:
        limit = min(limit, int(old_hard))
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, old_hard))
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (old_soft, old_hard))
        signal.signal(signal.SIGXFSZ, old_handler)


class _Mallinfo2(ctypes.Structure):
    _fields_ = [
        ("arena", ctypes.c_size_t),
        ("ordblks", ctypes.c_size_t),
        ("smblks", ctypes.c_size_t),
        ("hblks", ctypes.c_size_t),
        ("hblkhd", ctypes.c_size_t),
        ("usmblks", ctypes.c_size_t),
        ("fsmblks", ctypes.c_size_t),
        ("uordblks", ctypes.c_size_t),
        ("fordblks", ctypes.c_size_t),
        ("keepcost", ctypes.c_size_t),
    ]


_LIBC = ctypes.CDLL(ctypes.util.find_library("c"))
_LIBC.mallinfo2.restype = _Mallinfo2


def _libc_heap_bytes_in_use() -> int:
    """Live glibc heap bytes, so leaked O_DIRECT scratch buffers are visible."""
    return _LIBC.mallinfo2().uordblks


def _slot_file_fds(path: Path) -> list[str]:
    target = str(path)
    found = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") == target:
                found.append(fd)
        except OSError:  # the fd disappeared while we listed it
            pass
    return found


# ---------------------------------------------------------------------------
# NativeKVEngine tests
# ---------------------------------------------------------------------------


def test_store_load_roundtrip_is_byte_exact_with_raw_slot_layout(tmp_path):
    slots = _Slots(tmp_path)
    assert slots.engine.lookup_many([]) == []
    assert slots.engine.lookup(b"k1") is False
    expected = {i: slots.chunk(i) for i in range(4)}

    [stored] = slots.store([b"k1", b"k2"], [2, 0], job_id=1)
    assert stored["is_load"] is False and stored["success"] is True
    assert list(stored["successful_keys"]) == [b"k1", b"k2"]
    assert stored["evicted_keys"] == []
    assert stored["transfer_bytes"] == 2 * slots.slot_bytes
    assert stored["transfer_time"] >= 0 and stored["queue_time"] >= 0
    assert 0 <= stored["finished_at"] <= time.monotonic()

    raw = slots.path.read_bytes()
    assert len(raw) == slots.num_slots * slots.stride
    offsets = []
    for chunk in (2, 0):
        offset = raw.find(expected[chunk])
        assert offset >= 0 and offset % slots.stride == 0
        assert raw[offset : offset + slots.slot_bytes] == expected[chunk]
        offsets.append(offset)
    assert len(set(offsets)) == 2
    assert slots.chunk(2) == expected[2]  # storing never modifies DRAM

    slots.region[3] = 0
    slots.region[1] = 0
    [loaded] = slots.load([b"k1", b"k2"], [3, 1], job_id=2)
    assert loaded["is_load"] is True and loaded["success"] is True
    assert list(loaded["successful_keys"]) == [b"k1", b"k2"]
    assert loaded["evicted_keys"] == []
    assert loaded["transfer_bytes"] == 2 * slots.slot_bytes
    assert slots.chunk(3) == expected[2]
    assert slots.chunk(1) == expected[0]
    assert slots.chunk(0) == expected[0] and slots.chunk(2) == expected[2]

    assert slots.engine.lookup_many([b"k1", b"missing", b"k2"]) == [True, False, True]
    stats = slots.engine.stats()
    assert stats["store_jobs"] == 1 and stats["load_jobs"] == 1
    assert stats["completed_jobs"] == 2 and stats["failed_jobs"] == 0
    assert stats["store_bytes"] == 2 * slots.slot_bytes
    assert stats["load_bytes"] == 2 * slots.slot_bytes
    assert stats["duplicate_writes"] == 0 and stats["evictions"] == 0
    assert stats["short_reads"] == 0 and stats["short_writes"] == 0
    assert stats["io_errors"] == 0 and stats["queue_rejections"] == 0
    assert stats["ready_slots"] == 2 and stats["writing_slots"] == 0
    assert stats["pinned_slots"] == 0 and stats["free_slots"] == slots.num_slots - 2
    assert stats["resident_bytes"] == 2 * slots.slot_bytes
    assert stats["capacity_bytes"] == slots.num_slots * slots.slot_bytes
    assert stats["slot_bytes"] == stats["slot_stride"] == slots.slot_bytes
    assert stats["lookups"] == 4 and stats["hits"] == 2 and stats["misses"] == 2
    assert stats["inflight_read_jobs"] == 0 and stats["inflight_write_jobs"] == 0
    assert stats["queued_read_jobs"] == 0 and stats["queued_write_jobs"] == 0
    assert stats["pending_read_jobs"] == 0 and stats["pending_write_jobs"] == 0

    [stored_empty] = slots.store([], [], job_id=3)
    assert stored_empty["is_load"] is False and stored_empty["success"] is True
    assert stored_empty["transfer_bytes"] == 0
    assert list(stored_empty["successful_keys"]) == []
    assert stored_empty["evicted_keys"] == []
    [loaded_empty] = slots.load([], [], job_id=4)
    assert loaded_empty["is_load"] is True and loaded_empty["success"] is True
    assert loaded_empty["transfer_bytes"] == 0
    assert list(loaded_empty["successful_keys"]) == []
    stats = slots.engine.stats()
    assert stats["store_jobs"] == 2 and stats["load_jobs"] == 2
    assert stats["completed_jobs"] == 4 and stats["failed_jobs"] == 0
    assert stats["store_bytes"] == stats["load_bytes"] == 2 * slots.slot_bytes


def test_invalid_chunks_and_mismatched_lengths_are_reported_without_raising(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2)
    [bad_store] = slots.store([b"k0"], [7], job_id=1)
    assert bad_store["is_load"] is False and bad_store["success"] is False
    assert bad_store["evicted_keys"] == [] and list(bad_store["successful_keys"]) == []
    assert bad_store["store_outcomes"] == ["failed"]
    assert bad_store["transfer_bytes"] == 0
    assert slots.engine.lookup(b"k0") is False
    stats = slots.engine.stats()
    assert stats["failed_jobs"] == 1 and stats["store_bytes"] == 0
    assert stats["ready_slots"] == 0 and stats["free_slots"] == 2

    [stored] = slots.store([b"k0"], [0], job_id=2)
    assert stored["success"] is True
    [bad_load] = slots.load([b"k0"], [-1], job_id=3)
    assert bad_load["is_load"] is True and bad_load["success"] is False
    assert bad_load["store_outcomes"] == []
    assert list(bad_load["successful_keys"]) == [] and bad_load["transfer_bytes"] == 0
    # An invalid chunk fails the job but does not invalidate the resident key.
    assert slots.engine.lookup(b"k0") is True
    stats = slots.engine.stats()
    assert stats["failed_jobs"] == 2 and stats["load_bytes"] == 0
    assert stats["ready_slots"] == 1 and stats["pinned_slots"] == 0

    with pytest.raises(ValueError, match="same length"):
        slots.engine.submit_store(4, [b"k0"], [])
    with pytest.raises(ValueError, match="same length"):
        slots.engine.submit_load(4, [], [0])


def test_capacity_evicts_lru_and_rejects_a_store_that_does_not_fit(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=4)
    assert slots.store([b"k1"], [0], job_id=1)[0]["evicted_keys"] == []
    assert slots.store([b"k2"], [1], job_id=2)[0]["evicted_keys"] == []
    stats = slots.engine.stats()
    assert stats["ready_slots"] == 2 and stats["free_slots"] == 0
    assert stats["resident_bytes"] == 2 * slots.slot_bytes

    [stored] = slots.store([b"k3"], [2], job_id=3)
    assert stored["success"] is True and list(stored["evicted_keys"]) == [b"k1"]
    assert slots.engine.lookup(b"k1") is False
    assert slots.engine.lookup_many([b"k2", b"k3"]) == [True, True]

    # A job whose new keys do not fit fails without evicting unrelated entries.
    [rejected] = slots.store([b"k4", b"k5", b"k6"], [0, 1, 2], job_id=4)
    assert rejected["success"] is False
    assert rejected["evicted_keys"] == [] and rejected["transfer_bytes"] == 0
    stats = slots.engine.stats()
    assert stats["failed_jobs"] == 1 and stats["evictions"] == 1
    assert slots.engine.lookup_many([b"k2", b"k3"]) == [True, True]
    assert stats["ready_slots"] == 2

    [replaced] = slots.store([b"k4", b"k5"], [0, 1], job_id=5)
    assert replaced["success"] is True
    assert list(replaced["evicted_keys"]) == [b"k2", b"k3"]  # LRU order
    stats = slots.engine.stats()
    assert stats["evictions"] == 3 and stats["ready_slots"] == 2
    assert slots.engine.lookup_many([b"k2", b"k3", b"k4", b"k5"]) == [
        False,
        False,
        True,
        True,
    ]
    raw = slots.path.read_bytes()
    assert raw.find(slots.chunk(0)) >= 0 and raw.find(slots.chunk(1)) >= 0
    assert raw.find(slots.chunk(2)) < 0 and raw.find(slots.chunk(3)) < 0


def test_lookup_does_not_refresh_ssd_lru_order(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=3)
    slots.store([b"k1"], [0], job_id=1)
    slots.store([b"k2"], [1], job_id=2)
    for _ in range(3):
        assert slots.engine.lookup(b"k1") is True
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [True, True]

    [stored] = slots.store([b"k3"], [2], job_id=3)
    assert list(stored["evicted_keys"]) == [b"k1"]  # k1 is still the LRU entry
    assert slots.engine.lookup_many([b"k1", b"k2", b"k3"]) == [False, True, True]
    stats = slots.engine.stats()
    assert stats["hits"] == 7 and stats["misses"] == 1


def test_successful_load_refreshes_ssd_lru_order(tmp_path):
    slots = _Slots(tmp_path, num_slots=3, num_chunks=4)
    for i, k in enumerate((b"k1", b"k2", b"k3")):
        slots.store([k], [i], job_id=i + 1)
    slots.region[3] = 0
    [loaded] = slots.load([b"k1"], [3], job_id=10)
    assert loaded["success"] is True and slots.chunk(3) == slots.chunk(0)

    _fill_chunk(slots.region, 3, seed=99)
    [stored] = slots.store([b"k4"], [3], job_id=11)
    assert list(stored["evicted_keys"]) == [b"k2"]  # k1 was refreshed by the load
    assert slots.engine.lookup_many([b"k1", b"k2", b"k3", b"k4"]) == [
        True,
        False,
        True,
        True,
    ]


def test_short_read_fails_load_invalidates_key_and_frees_slot(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=3, o_direct=False)
    slots.store([b"k1"], [0], job_id=1)
    slots.store([b"k2"], [1], job_id=2)
    os.truncate(slots.path, 0)
    slots.region[2] = 0

    [failed] = slots.load([b"k1"], [2], job_id=3)
    assert failed["is_load"] is True and failed["success"] is False
    assert list(failed["successful_keys"]) == [] and failed["transfer_bytes"] == 0
    stats = slots.engine.stats()
    assert stats["short_reads"] == 1 and stats["io_errors"] == 0
    assert stats["failed_jobs"] == 1 and stats["pinned_slots"] == 0
    assert slots.engine.lookup(b"k1") is False  # corrupt key is invalidated
    assert slots.engine.lookup(b"k2") is True  # other metadata entries are untouched
    assert stats["ready_slots"] == 1 and stats["free_slots"] == 1

    [stored] = slots.store([b"k3"], [2], job_id=4)
    assert stored["success"] is True and stored["evicted_keys"] == []
    assert slots.engine.lookup_many([b"k1", b"k2", b"k3"]) == [False, True, True]
    assert slots.engine.stats()["ready_slots"] == 2


def test_partial_load_failure_reports_successful_prefix(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=4, o_direct=False)
    slots.store([b"k1"], [0], job_id=1)
    slots.store([b"k2"], [1], job_id=2)
    expected_k1 = slots.chunk(0)
    raw = slots.path.read_bytes()
    k2_offset = raw.find(slots.chunk(1))
    assert raw.find(expected_k1) == 0 and k2_offset == slots.stride
    os.truncate(slots.path, k2_offset + 4096)  # slot 0 intact, slot 1 short
    slots.region[2] = 0
    slots.region[3] = 0

    [failed] = slots.load([b"k1", b"k2"], [2, 3], job_id=3)
    assert failed["is_load"] is True and failed["success"] is False
    assert list(failed["successful_keys"]) == [b"k1"]
    assert failed["transfer_bytes"] == slots.slot_bytes
    stats = slots.engine.stats()
    assert stats["short_reads"] == 1 and stats["failed_jobs"] == 1
    assert slots.chunk(2) == expected_k1
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [True, False]
    assert stats["ready_slots"] == 1 and stats["free_slots"] == 1
    assert stats["pinned_slots"] == 0

    _fill_chunk(slots.region, 3, seed=55)
    restored = slots.chunk(3)
    [stored] = slots.store([b"k2"], [3], job_id=4)  # reuses the freed tail slot
    assert stored["success"] is True and stored["evicted_keys"] == []
    assert slots.engine.stats()["ready_slots"] == 2
    slots.region[3] = 0
    [loaded] = slots.load([b"k2"], [3], job_id=5)
    assert loaded["success"] is True and slots.chunk(3) == restored


def test_failed_load_leaves_unread_keys_at_the_cold_end_of_lru(tmp_path):
    slots = _Slots(tmp_path, num_slots=3, num_chunks=6, o_direct=False)
    for i, k in enumerate((b"A", b"B", b"C")):
        slots.store([k], [i], job_id=i + 1)
    os.truncate(slots.path, slots.stride + 4096)  # A intact, B short, C gone

    [failed] = slots.load([b"A", b"B", b"C"], [3, 4, 5], job_id=10)
    assert failed["success"] is False
    assert list(failed["successful_keys"]) == [b"A"]
    assert failed["transfer_bytes"] == slots.slot_bytes
    assert slots.engine.lookup_many([b"A", b"B", b"C"]) == [True, False, True]
    stats = slots.engine.stats()
    assert stats["short_reads"] == 1 and stats["ready_slots"] == 2
    assert stats["free_slots"] == 1

    [stored_d] = slots.store([b"D"], [0], job_id=11)
    assert stored_d["evicted_keys"] == []  # uses the slot freed by B
    [stored_e] = slots.store([b"E"], [1], job_id=12)
    assert list(stored_e["evicted_keys"]) == [b"C"]  # C was never read: not refreshed
    assert slots.engine.lookup_many([b"A", b"C", b"D", b"E"]) == [
        True,
        False,
        True,
        True,
    ]


def test_duplicate_store_is_success_without_io(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=4)
    [first] = slots.store([b"k1"], [0], job_id=1)
    assert first["success"] is True
    original_file = slots.path.read_bytes()
    store_bytes = slots.engine.stats()["store_bytes"]

    [dup] = slots.store([b"k1"], [1], job_id=2)  # different source, same key
    assert dup["success"] is True and dup["transfer_bytes"] == 0
    assert list(dup["successful_keys"]) == [b"k1"] and dup["evicted_keys"] == []
    assert dup["store_outcomes"] == ["replica"]
    assert slots.path.read_bytes() == original_file  # the slot was not rewritten
    stats = slots.engine.stats()
    assert stats["duplicate_writes"] == 1
    assert stats["store_bytes"] == store_bytes and stats["ready_slots"] == 1

    slots.region[3] = 0
    [loaded] = slots.load([b"k1"], [3], job_id=3)
    assert loaded["success"] is True and slots.chunk(3) == slots.chunk(0)

    [mixed] = slots.store([b"k1", b"k2", b"k2"], [0, 1, 2], job_id=4)
    assert mixed["success"] is True
    assert mixed["transfer_bytes"] == slots.slot_bytes
    assert list(mixed["successful_keys"]) == [b"k1", b"k2", b"k2"]
    assert mixed["store_outcomes"] == ["replica", "published", "inflight_duplicate"]
    stats = slots.engine.stats()
    assert stats["duplicate_writes"] == 3
    assert stats["store_bytes"] == 2 * slots.slot_bytes
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [True, True]


def test_store_outcomes_report_published_replica_duplicate_and_rejections(tmp_path):
    slots = _Slots(tmp_path, num_slots=3, num_chunks=6)
    [first] = slots.store([b"k1"], [0], job_id=1)
    assert first["store_outcomes"] == ["published"]

    [replica] = slots.store([b"k1"], [1], job_id=2)
    assert replica["store_outcomes"] == ["replica"]
    assert replica["success"] is True and replica["transfer_bytes"] == 0
    assert list(replica["successful_keys"]) == [b"k1"]

    # A second occurrence of a key in the same job follows the first write.
    [same_job_dup] = slots.store([b"k2", b"k2"], [2, 3], job_id=3)
    assert same_job_dup["store_outcomes"] == ["published", "inflight_duplicate"]
    assert same_job_dup["success"] is True
    assert same_job_dup["transfer_bytes"] == slots.slot_bytes
    assert list(same_job_dup["successful_keys"]) == [b"k2", b"k2"]
    assert slots.engine.stats()["store_bytes"] == 2 * slots.slot_bytes

    [bad_chunk] = slots.store([b"k3", b"k4"], [0, 99], job_id=4)
    assert bad_chunk["store_outcomes"] == ["failed", "failed"]
    assert bad_chunk["success"] is False and bad_chunk["transfer_bytes"] == 0

    # Two ready slots and one free slot: four new keys do not fit.
    [too_big] = slots.store([b"k3", b"k4", b"k5", b"k6"], [0, 1, 2, 3], job_id=5)
    assert too_big["store_outcomes"] == ["failed"] * 4
    assert too_big["success"] is False and too_big["evicted_keys"] == []
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [True, True]


def test_duplicate_store_skips_key_whose_write_is_still_in_flight(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=4, max_inflight_jobs=2)
    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(1, [b"k1"], [0]) is True
    assert slots.engine.submit_store(2, [b"k1"], [1]) is True
    stats = slots.engine.stats()
    assert stats["duplicate_writes"] == 1
    assert stats["writing_slots"] == 1 and stats["ready_slots"] == 0
    assert stats["queued_write_jobs"] == 1 and stats["inflight_write_jobs"] == 2

    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    by_id = {r["job_id"]: r for r in slots.engine.poll_finished()}
    assert set(by_id) == {1, 2}
    assert by_id[1]["success"] is True
    assert by_id[1]["transfer_bytes"] == slots.slot_bytes
    assert by_id[1]["store_outcomes"] == ["published"]
    assert by_id[2]["success"] is True and by_id[2]["transfer_bytes"] == 0
    assert list(by_id[2]["successful_keys"]) == [b"k1"]
    assert by_id[2]["store_outcomes"] == ["inflight_duplicate"]
    stats = slots.engine.stats()
    assert stats["store_bytes"] == slots.slot_bytes and stats["ready_slots"] == 1
    slots.region[3] = 0
    [loaded] = slots.load([b"k1"], [3], job_id=3)
    assert loaded["success"] is True and slots.chunk(3) == slots.chunk(0)


def test_inflight_duplicate_waits_for_original_and_follows_its_publish_result(tmp_path):
    slots = _Slots(tmp_path, num_slots=4, num_chunks=6)
    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(1, [b"k1"], [0]) is True
    assert slots.engine.submit_store(2, [b"k1"], [1]) is True
    # The duplicate has no result yet: it is waiting for the original job.
    assert slots.engine.poll_finished() == []
    assert slots.engine.drain(0.0) is False
    stats = slots.engine.stats()
    assert stats["pending_write_jobs"] == 2 and stats["inflight_write_jobs"] == 2
    assert stats["writing_slots"] == 1 and stats["ready_slots"] == 0

    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    by_id = {r["job_id"]: r for r in slots.engine.poll_finished()}
    assert set(by_id) == {1, 2}
    assert by_id[1]["store_outcomes"] == ["published"]
    assert by_id[1]["success"] is True
    assert by_id[1]["transfer_bytes"] == slots.slot_bytes
    assert by_id[2]["store_outcomes"] == ["inflight_duplicate"]
    assert by_id[2]["success"] is True and by_id[2]["transfer_bytes"] == 0
    assert list(by_id[2]["successful_keys"]) == [b"k1"]
    assert slots.engine.stats()["store_bytes"] == slots.slot_bytes
    assert slots.engine.lookup(b"k1") is True

    # An in-flight duplicate of a job whose write is short fails with it.
    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(3, [b"k2"], [2]) is True
    assert slots.engine.submit_store(4, [b"k2"], [3]) is True
    with _file_size_limit(0):
        slots.engine.set_io_paused(False, False)
        assert slots.engine.drain(5.0) is True
    by_id = {r["job_id"]: r for r in slots.engine.poll_finished()}
    assert by_id[3]["store_outcomes"] == ["failed"]
    assert by_id[4]["store_outcomes"] == ["failed"]
    assert by_id[3]["success"] is False and by_id[4]["success"] is False
    assert by_id[4]["transfer_bytes"] == 0 and list(by_id[4]["successful_keys"]) == []
    assert slots.engine.lookup(b"k2") is False


def test_partial_short_write_and_inflight_duplicate_follow_per_key_results(tmp_path):
    slots = _Slots(tmp_path, num_slots=4, num_chunks=6)
    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(10, [b"a", b"b"], [0, 1]) is True
    assert slots.engine.submit_store(11, [b"a", b"b"], [2, 3]) is True
    with _file_size_limit(slots.slot_bytes):
        slots.engine.set_io_paused(False, False)
        assert slots.engine.drain(5.0) is True
    by_id = {r["job_id"]: r for r in slots.engine.poll_finished()}
    assert by_id[10]["store_outcomes"] == ["published", "failed"]
    assert by_id[10]["success"] is False
    assert list(by_id[10]["successful_keys"]) == [b"a"]
    assert by_id[11]["store_outcomes"] == ["inflight_duplicate", "failed"]
    assert by_id[11]["success"] is False
    assert list(by_id[11]["successful_keys"]) == [b"a"]
    assert by_id[11]["transfer_bytes"] == 0
    assert slots.engine.lookup_many([b"a", b"b"]) == [True, False]


def test_store_budget_rejects_until_polled(tmp_path):
    slots = _Slots(tmp_path, num_slots=4, num_chunks=4, max_inflight_jobs=2)
    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(1, [b"k1"], [0]) is True
    assert slots.engine.submit_store(2, [b"k2"], [1]) is True
    assert slots.engine.submit_store(3, [b"k3"], [2]) is False
    stats = slots.engine.stats()
    assert stats["queue_rejections"] == 1 and stats["store_jobs"] == 2
    assert stats["inflight_write_jobs"] == 2 and stats["queued_write_jobs"] == 2
    assert stats["pending_write_jobs"] == 2 and stats["writing_slots"] == 2

    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    # The budget counts submitted-but-unpolled jobs, not running ones.
    assert slots.engine.submit_store(4, [b"k3"], [2]) is False
    assert slots.engine.stats()["queue_rejections"] == 2
    results = slots.engine.poll_finished()
    assert {r["job_id"] for r in results} == {1, 2}
    assert all(r["success"] for r in results)
    stats = slots.engine.stats()
    assert stats["inflight_write_jobs"] == 0 and stats["queued_write_jobs"] == 0
    assert slots.engine.submit_store(5, [b"k3"], [2]) is True
    assert slots.engine.drain(5.0) is True
    [last] = slots.engine.poll_finished()
    assert last["job_id"] == 5 and last["success"] is True
    assert slots.engine.lookup_many([b"k1", b"k2", b"k3"]) == [True, True, True]
    stats = slots.engine.stats()
    assert stats["store_jobs"] == 3 and stats["completed_jobs"] == 3


def test_load_budget_rejects_until_polled(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2, max_inflight_jobs=1)
    slots.store([b"k1"], [0], job_id=1)
    slots.store([b"k2"], [1], job_id=2)
    slots.engine.set_io_paused(True, False)
    assert slots.engine.submit_load(10, [b"k1"], [0]) is True
    assert slots.engine.submit_load(11, [b"k2"], [1]) is False
    stats = slots.engine.stats()
    assert stats["queue_rejections"] == 1 and stats["load_jobs"] == 1
    assert stats["inflight_read_jobs"] == 1 and stats["queued_read_jobs"] == 1
    assert stats["pending_read_jobs"] == 1 and stats["pinned_slots"] == 1

    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    assert slots.engine.submit_load(12, [b"k1"], [0]) is False  # still unpolled
    assert slots.engine.stats()["queue_rejections"] == 2
    [done] = slots.engine.poll_finished()
    assert done["job_id"] == 10 and done["success"] is True
    assert slots.engine.submit_load(12, [b"k1"], [0]) is True
    assert slots.engine.drain(5.0) is True
    [done2] = slots.engine.poll_finished()
    assert done2["job_id"] == 12 and done2["success"] is True
    assert slots.engine.stats()["load_jobs"] == 2


def test_inflight_load_pins_slot_against_eviction(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=4)
    slots.store([b"k1"], [0], job_id=1)
    slots.store([b"k2"], [1], job_id=2)
    expected_k1 = slots.chunk(0)
    slots.engine.set_io_paused(True, False)
    assert slots.engine.submit_load(10, [b"k1"], [2]) is True
    stats = slots.engine.stats()
    assert stats["pinned_slots"] == 1 and stats["queued_read_jobs"] == 1
    assert stats["inflight_read_jobs"] == 1 and stats["ready_slots"] == 2

    # Only k1 is pinned: a two-slot store cannot fit and must not evict anything.
    assert slots.engine.submit_store(11, [b"k3", b"k4"], [0, 1]) is True
    [rejected] = slots.engine.poll_finished()
    assert rejected["job_id"] == 11 and rejected["success"] is False
    assert rejected["evicted_keys"] == []
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [True, True]
    assert slots.engine.stats()["failed_jobs"] == 1

    # A one-slot store evicts the unpinned k2, never the pinned k1.
    assert slots.engine.submit_store(12, [b"k3"], [0]) is True
    [stored] = _wait_for_jobs(slots.engine, count=1)
    assert stored["job_id"] == 12 and stored["success"] is True
    assert list(stored["evicted_keys"]) == [b"k2"]
    stats = slots.engine.stats()
    assert stats["evictions"] == 1 and stats["pinned_slots"] == 1
    assert slots.engine.lookup_many([b"k1", b"k2", b"k3"]) == [True, False, True]
    assert stats["queued_read_jobs"] == 1 and stats["load_bytes"] == 0

    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    [loaded] = slots.engine.poll_finished()
    assert loaded["job_id"] == 10 and loaded["success"] is True
    assert loaded["transfer_bytes"] == slots.slot_bytes
    assert slots.chunk(2) == expected_k1
    stats = slots.engine.stats()
    assert stats["pinned_slots"] == 0 and stats["ready_slots"] == 2
    assert stats["load_bytes"] == slots.slot_bytes

    # After the unpin, k1 is evictable; k3 is now the LRU entry.
    [evicted] = slots.store([b"k4"], [3], job_id=13)
    assert list(evicted["evicted_keys"]) == [b"k3"]
    assert slots.engine.lookup_many([b"k1", b"k3", b"k4"]) == [True, False, True]


def test_two_readers_keep_slot_pinned_until_last_unpins(tmp_path):
    slots = _Slots(tmp_path, num_slots=1, num_chunks=3, max_inflight_jobs=2)
    slots.store([b"k1"], [0], job_id=1)
    expected = slots.chunk(0)
    slots.region[1] = 0
    slots.region[2] = 0
    slots.engine.set_io_paused(True, False)
    assert slots.engine.submit_load(10, [b"k1"], [1]) is True
    assert slots.engine.submit_load(11, [b"k1"], [2]) is True
    stats = slots.engine.stats()
    assert stats["pinned_slots"] == 1 and stats["ready_slots"] == 1
    assert stats["queued_read_jobs"] == 2 and stats["inflight_read_jobs"] == 2

    assert slots.engine.submit_store(12, [b"k2"], [0]) is True
    [rejected] = slots.engine.poll_finished()
    assert rejected["job_id"] == 12 and rejected["success"] is False
    assert rejected["evicted_keys"] == []
    assert slots.engine.lookup(b"k1") is True
    assert slots.engine.stats()["pinned_slots"] == 1

    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    results = slots.engine.poll_finished()
    assert {r["job_id"] for r in results} == {10, 11}
    assert all(
        r["success"] and r["transfer_bytes"] == slots.slot_bytes for r in results
    )
    assert slots.chunk(1) == expected and slots.chunk(2) == expected
    stats = slots.engine.stats()
    assert stats["load_bytes"] == 2 * slots.slot_bytes
    assert stats["pinned_slots"] == 0 and stats["ready_slots"] == 1

    [stored] = slots.store([b"k2"], [0], job_id=13)
    assert stored["success"] is True and list(stored["evicted_keys"]) == [b"k1"]
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [False, True]


def test_short_write_fails_store_without_publishing_and_slot_is_reused(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=False)
    expected_k1 = slots.chunk(0)
    with _file_size_limit(4096):
        [failed] = slots.store([b"k1"], [0], job_id=1)
    assert failed["is_load"] is False and failed["success"] is False
    assert list(failed["successful_keys"]) == [] and failed["evicted_keys"] == []
    assert failed["store_outcomes"] == ["failed"]
    assert failed["transfer_bytes"] == 0
    stats = slots.engine.stats()
    assert stats["failed_jobs"] == 1 and stats["short_writes"] == 1
    assert stats["io_errors"] == 0 and stats["last_errno"] == errno.EFBIG
    assert stats["ready_slots"] == 0 and stats["writing_slots"] == 0
    assert stats["free_slots"] == 2 and stats["pinned_slots"] == 0
    assert slots.engine.lookup(b"k1") is False

    [stored] = slots.store([b"k1"], [0], job_id=2)  # limit restored: slot reusable
    assert stored["success"] is True and stored["evicted_keys"] == []
    assert slots.engine.lookup(b"k1") is True
    assert slots.engine.stats()["ready_slots"] == 1
    assert slots.path.read_bytes()[: slots.slot_bytes] == expected_k1

    [stored2] = slots.store([b"k2"], [1], job_id=3)
    assert stored2["success"] is True and stored2["evicted_keys"] == []
    assert slots.engine.stats()["ready_slots"] == 2


def test_short_write_partial_job_publishes_prefix_and_frees_tail_slot(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=False)
    with _file_size_limit(slots.slot_bytes):
        [failed] = slots.store([b"k1", b"k2"], [0, 1], job_id=1)
    assert failed["success"] is False
    assert list(failed["successful_keys"]) == [b"k1"]
    assert failed["store_outcomes"] == ["published", "failed"]
    assert failed["transfer_bytes"] == slots.slot_bytes
    stats = slots.engine.stats()
    assert stats["short_writes"] == 1 and stats["failed_jobs"] == 1
    assert stats["last_errno"] == errno.EFBIG
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [True, False]
    assert stats["ready_slots"] == 1 and stats["free_slots"] == 1
    assert stats["writing_slots"] == 0 and stats["pinned_slots"] == 0

    [restored] = slots.store([b"k2"], [1], job_id=2)  # reuses the freed tail slot
    assert restored["success"] is True and restored["evicted_keys"] == []
    assert restored["store_outcomes"] == ["published"]
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [True, True]
    raw = slots.path.read_bytes()
    assert raw[: slots.slot_bytes] == slots.chunk(0)
    assert raw[slots.slot_bytes : 2 * slots.slot_bytes] == slots.chunk(1)


def test_drain_waits_for_paused_work_and_leaves_completions_for_poll(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=False)
    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(1, [b"k1"], [0]) is True
    assert slots.engine.drain(0.0) is False
    stats = slots.engine.stats()
    assert stats["pending_write_jobs"] == 1 and stats["queued_write_jobs"] == 1
    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    stats = slots.engine.stats()
    assert stats["pending_write_jobs"] == 0 and stats["queued_write_jobs"] == 0
    assert stats["ready_slots"] == 1
    [done] = slots.engine.poll_finished()
    assert done["job_id"] == 1 and done["success"] is True
    assert slots.engine.drain(0.0) is True


def test_clear_index_drops_metadata_but_keeps_file_and_requires_drained_io(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=False)
    slots.store([b"k1"], [0], job_id=1)
    slots.store([b"k2"], [1], job_id=2)
    file_size = slots.path.stat().st_size
    slots.engine.clear_index()
    assert slots.engine.lookup_many([b"k1", b"k2"]) == [False, False]
    stats = slots.engine.stats()
    assert stats["ready_slots"] == 0 and stats["resident_bytes"] == 0
    assert stats["free_slots"] == 2
    assert stats["store_bytes"] == 2 * slots.slot_bytes
    assert slots.path.stat().st_size == file_size  # clear_index does not truncate

    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(3, [b"k3"], [0]) is True
    with pytest.raises(RuntimeError, match="drained"):
        slots.engine.clear_index()
    slots.engine.set_io_paused(False, False)
    assert slots.engine.drain(5.0) is True
    [done] = slots.engine.poll_finished()
    assert done["success"] is True and done["evicted_keys"] == []
    assert slots.engine.lookup_many([b"k1", b"k3"]) == [False, True]


def test_shutdown_is_idempotent_finishes_queued_work_and_rejects_submissions(tmp_path):
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2)
    expected = slots.chunk(0)
    slots.engine.set_io_paused(False, True)
    assert slots.engine.submit_store(1, [b"k1"], [0]) is True
    assert slots.engine.closed is False
    slots.engine.shutdown()
    assert slots.engine.closed is True
    assert slots.engine.stats()["closed"] is True
    results = slots.engine.poll_finished()
    assert len(results) == 1
    assert results[0]["job_id"] == 1 and results[0]["success"] is True
    assert list(results[0]["successful_keys"]) == [b"k1"]
    assert slots.path.read_bytes()[: slots.slot_bytes] == expected
    stats = slots.engine.stats()
    assert stats["pending_write_jobs"] == 0 and stats["ready_slots"] == 1
    assert slots.engine.lookup(b"k1") is True

    slots.engine.shutdown()  # idempotent
    assert slots.engine.drain(0.0) is True
    with pytest.raises(RuntimeError, match="shut down"):
        slots.engine.submit_store(2, [b"k2"], [1])
    with pytest.raises(RuntimeError, match="shut down"):
        slots.engine.submit_load(2, [b"k1"], [1])
    assert slots.engine.stats()["closed"] is True


def test_constructor_failure_wakes_workers_releases_lock_and_cleans_up(tmp_path):
    """A failed worker start must fail promptly, join and release resources.

    The failure is injected at the second of three worker starts, after the
    first worker already waits on the wakeup condition variable. Without a
    stop/wake before join, construction hangs forever and the slot file stays
    locked. O_DIRECT scratch buffers are tracked through glibc heap accounting.
    """
    path = tmp_path / "constructor_failure.bin"
    slot_bytes = _SLOT_BYTES
    region = _make_region(3, slot_bytes)

    def new_engine(*, fail_at: int | None = None):
        kwargs = {} if fail_at is None else {"test_fail_thread_start_at": fail_at}
        return NativeKVEngine(
            str(path),
            3,
            slot_bytes,
            region.data_ptr(),
            3,
            slot_bytes,
            1,
            2,
            8,
            1,
            _ALIGN,
            **kwargs,
        )

    # With O_DIRECT the engine allocates a scratch buffer per worker, which
    # glibc heap accounting makes visible; this also warms up one-time
    # libc/thread allocations so later deltas measure the engine's buffers.
    before_warm = _libc_heap_bytes_in_use()
    warm = new_engine()
    warm_delta = _libc_heap_bytes_in_use() - before_warm
    use_o_direct = warm.stats()["use_o_direct"]
    warm.shutdown()
    del warm
    if use_o_direct:
        assert warm_delta >= 2 * slot_bytes
    baseline = _libc_heap_bytes_in_use()

    failures: list[BaseException] = []

    def construct():
        try:
            new_engine(fail_at=1)
        except BaseException as exc:  # re-raised below
            failures.append(exc)

    thread = threading.Thread(target=construct, daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(timeout=10.0)
    elapsed = time.monotonic() - started

    assert not thread.is_alive(), "constructor hung after a worker failed to start"
    assert elapsed < 10.0
    assert len(failures) == 1 and isinstance(failures[0], RuntimeError)
    assert "injected worker thread start failure at index 1" in str(failures[0])

    # fd closed (flock released) and every scratch buffer freed; a leak of the
    # three O_DIRECT scratch buffers alone would exceed a slot.
    assert _slot_file_fds(path) == []
    if use_o_direct:
        assert _libc_heap_bytes_in_use() - baseline < slot_bytes

    # The same path can be reopened and a normal engine still shuts down.
    reopened = new_engine()
    try:
        assert reopened.stats()["num_slots"] == 3
        reopened.set_io_paused(False, True)
        assert reopened.submit_store(1, [b"k1"], [0]) is True
        reopened.shutdown()
        assert reopened.closed is True
        assert reopened.drain(0.0) is True
        [done] = reopened.poll_finished()
        assert done["job_id"] == 1 and done["success"] is True
        reopened.shutdown()  # still idempotent
    finally:
        reopened.shutdown()
    assert _slot_file_fds(path) == []
    if use_o_direct:
        assert _libc_heap_bytes_in_use() - baseline < slot_bytes

    # Normal shutdown releases the flock as well.
    final = new_engine()
    assert final.closed is False
    final.shutdown()
    assert _slot_file_fds(path) == []


def test_io_mode_records_buffered_and_auto_actual_mode(tmp_path):
    buffered = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=False, name="b.bin")
    stats = buffered.engine.stats()
    assert buffered.engine.io_mode == "buffered"
    assert stats["use_o_direct"] is False and stats["o_direct_requested"] == 0
    assert stats["o_direct_supported"] is False

    auto = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=None, name="a.bin")
    stats = auto.engine.stats()
    assert auto.engine.io_mode == ("o_direct" if stats["use_o_direct"] else "buffered")
    assert stats["o_direct_requested"] == -1
    if stats["use_o_direct"]:
        assert stats["slot_stride"] == auto.slot_bytes
        assert auto.slot_bytes % _ALIGN == 0
        assert stats["o_direct_supported"] is True
    expected = auto.chunk(0)
    auto.region[1] = 0
    [stored] = auto.store([b"k1"], [0], job_id=1)
    [loaded] = auto.load([b"k1"], [1], job_id=2)
    assert stored["success"] is True and loaded["success"] is True
    assert auto.chunk(1) == expected

    preferred = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=True, name="p.bin")
    stats = preferred.engine.stats()
    assert stats["o_direct_requested"] == 1
    assert preferred.engine.io_mode == (
        "o_direct" if stats["use_o_direct"] else "buffered"
    )
    if stats["use_o_direct"]:
        assert stats["o_direct_supported"] is True


def test_unaligned_slot_bytes_fall_back_to_buffered_with_padded_stride(tmp_path):
    misaligned = _SLOT_BYTES + 100
    slots = _Slots(
        tmp_path,
        num_slots=2,
        num_chunks=2,
        slot_bytes=misaligned,
        o_direct=True,
        name="misaligned.bin",
    )
    stats = slots.engine.stats()
    assert slots.stride == 69_632  # align_up(65636, 4096)
    assert stats["slot_stride"] == slots.stride
    assert stats["file_size_bytes"] == 2 * slots.stride
    assert stats["use_o_direct"] is False and stats["o_direct_supported"] is False
    assert stats["o_direct_requested"] == 1
    assert slots.engine.io_mode == "buffered"
    assert slots.path.stat().st_size == 2 * slots.stride

    expected = slots.chunk(1)
    [stored] = slots.store([b"k1"], [1], job_id=1)
    assert stored["success"] is True and stored["transfer_bytes"] == misaligned
    raw = slots.path.read_bytes()
    offset = raw.find(expected)
    assert offset >= 0 and offset % slots.stride == 0
    assert raw[offset : offset + misaligned] == expected

    slots.region[0] = 0
    [loaded] = slots.load([b"k1"], [0], job_id=2)
    assert loaded["success"] is True and slots.chunk(0) == expected


# ---------------------------------------------------------------------------
# Manager helpers
# ---------------------------------------------------------------------------


def _offloading_config(
    *,
    name: str = _QWEN3_MODEL,
    dtype: str = "bfloat16",
    layout: str | None = "LBNHC",
    layer_names: tuple[str, ...] = _QWEN3_LAYERS,
    tokens_per_block: int = 64,
    blocks_per_chunk: int = 1,
    world_size: int = 1,
    kv_bytes_per_block: int = _QWEN3_SLOT_BYTES,
    canonical_layout: bool = False,
    enable_kv_cache_events: bool = False,
) -> OffloadingConfig:
    return OffloadingConfig(
        groups=(
            OffloadingGroupConfig(
                tokens_per_block=tokens_per_block,
                layer_names=layer_names,
                group_id=0,
            ),
        ),
        worker_kv_bytes_per_block=kv_bytes_per_block,
        enable_kv_cache_events=enable_kv_cache_events,
        extra_config={
            "cpu_bytes_to_use": 4 * kv_bytes_per_block,
            "secondary_tiers": [],
        },
        engine_id="test-engine",
        model=OffloadingModelConfig(name=name, dtype=dtype, max_model_len=8704),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_block, blocks_per_chunk=blocks_per_chunk
        ),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=world_size,
            local_world_size=world_size,
            tp_size=world_size,
            pp_size=1,
            pcp_size=0,
            dcp_size=0,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        kv_cache_layout=layout,
        canonical_layout=canonical_layout,
    )


def _make_tier(tmp_path, tensor, *, spec=None, num_slots: int = 4, **tier_kwargs):
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    tier = NativeSsdTierManager(
        offloading_spec=spec if spec is not None else _make_offloading_spec(),
        parent_ctx=_parent_ctx(view),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=num_slots * block,
        n_read_threads=1,
        n_write_threads=1,
        use_o_direct=False,
        **tier_kwargs,
    )
    return tier, block


def _schedule_end(manager: TieringOffloadingManager) -> None:
    manager.on_schedule_end(
        ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
    )


def _settle(manager: TieringOffloadingManager, tier: NativeSsdTierManager) -> None:
    """Let submitted tier jobs finish, then let the manager reap the results."""
    _schedule_end(manager)
    assert tier.engine.drain(5.0) is True
    _schedule_end(manager)


def _make_managed_tier(
    tmp_path, manager_lock, *, spec=None, num_chunks: int = 4, **tier_kwargs
):
    tensor = _page_aligned_rand_tensor(num_chunks, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    mock_region = MagicMock()
    mock_region.create_kv_memoryview.return_value = view
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=num_chunks, mmap_region=mock_region
    )
    tier = NativeSsdTierManager(
        offloading_spec=spec if spec is not None else _make_offloading_spec(),
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=tier_kwargs.pop("ssd_bytes_to_use", 4 * block),
        n_read_threads=1,
        n_write_threads=1,
        use_o_direct=False,
        **tier_kwargs,
    )
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=[tier], lock=manager_lock
    )
    return manager, primary, tier, tensor, block


# ---------------------------------------------------------------------------
# NativeSsdTierManager construction, config and metrics
# ---------------------------------------------------------------------------


def test_factory_registers_native_ssd_and_declares_metrics():
    assert (
        SecondaryTierFactory.get_tier_class({"type": "native_ssd"})
        is NativeSsdTierManager
    )
    assert NativeSsdTierManager.medium is Medium.STORAGE
    assert NativeSsdTierManager.cache_hit_source is CacheHitSource.DISK
    assert NativeSsdTierManager.allows_deferred_primary is True

    definitions = NativeSsdTierManager.build_metric_definitions({})
    counters = (
        NativeSsdMetrics.READ_BYTES,
        NativeSsdMetrics.WRITE_BYTES,
        NativeSsdMetrics.LOOKUP_HITS,
        NativeSsdMetrics.LOOKUP_MISSES,
        NativeSsdMetrics.EVICTIONS,
        NativeSsdMetrics.QUEUE_REJECTIONS,
        NativeSsdMetrics.IO_ERRORS,
        NativeSsdMetrics.SHORT_READS,
        NativeSsdMetrics.SHORT_WRITES,
        NativeSsdMetrics.CANCELLED_READ_JOBS,
        NativeSsdMetrics.FAILED_JOBS,
        NativeSsdMetrics.DUPLICATE_WRITES,
    )
    gauges = (
        NativeSsdMetrics.RESIDENT_BYTES,
        NativeSsdMetrics.RESIDENT_SLOTS,
        NativeSsdMetrics.CAPACITY_BYTES,
        NativeSsdMetrics.INFLIGHT_READ_JOBS,
        NativeSsdMetrics.INFLIGHT_WRITE_JOBS,
    )
    for name in counters:
        assert isinstance(definitions[name], OffloadingCounterMetadata)
    for name in gauges:
        assert isinstance(definitions[name], OffloadingGaugeMetadata)
    assert all(name.startswith("vllm:kv_offload_native_ssd_") for name in definitions)
    assert all(metadata.documentation for metadata in definitions.values())

    tier_configs = [{"type": "native_ssd"}]
    spec_defs = TieringOffloadingSpec.build_metric_definitions(
        {"secondary_tiers": tier_configs}
    )
    for name, metadata in definitions.items():
        assert name in spec_defs and type(spec_defs[name]) is type(metadata)

    declared = TieringOffloadingSpec.config_info_keys({"secondary_tiers": tier_configs})
    assert "tier" in declared
    for name in NativeSsdTierManager.config_info_keys({}):
        assert name in declared


@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
def test_qwen3_0_6b_real_config_validates_and_reports_config_info(tmp_path, layout):
    spec = TieringOffloadingSpec(_offloading_config(layout=layout))
    tensor = _page_aligned_zero_tensor(4, _QWEN3_SLOT_BYTES, torch.uint8)
    tier = SecondaryTierFactory.create_secondary_tier(
        {
            "type": "native_ssd",
            "root_dir": str(tmp_path),
            "ssd_bytes_to_use": 4 * _QWEN3_SLOT_BYTES,
            "n_read_threads": 1,
            "n_write_threads": 1,
            "max_inflight_jobs": 4,
            "use_o_direct": False,
            "attention_backend": "FLASH_ATTN",
        },
        _parent_ctx(memoryview(tensor.numpy())),
        spec,
    )
    try:
        assert isinstance(tier, NativeSsdTierManager)
        assert tier.tier_type == "native_ssd" and tier.num_slots == 4
        assert tier.slot_file == str(tmp_path / "native_ssd.slots")
        assert os.path.getsize(tier.slot_file) == 4 * _QWEN3_SLOT_BYTES
        assert tier.io_mode == "buffered" and tier.engine.io_mode == "buffered"

        info = tier.layout_info
        assert info["validated_qwen3_0_6b"] is True
        assert info["model"] == _QWEN3_MODEL and info["dtype"] == "bfloat16"
        assert info["kv_cache_layout"] == layout
        assert info["tokens_per_block"] == 64 and info["blocks_per_chunk"] == 1
        assert info["bytes_per_chunk"] == _QWEN3_SLOT_BYTES
        assert info["num_kv_groups"] == 1 and info["num_layers"] == 28
        assert info["canonical_layout"] is False and info["world_size"] == 1
        assert info["layer_page_bytes"] == _QWEN3_SLOT_BYTES // 28
        assert info["kv_bytes_per_token"] == 4096
        assert info["num_slots"] == 4 and info["slot_stride"] == _QWEN3_SLOT_BYTES
        assert info["capacity_bytes"] == 4 * _QWEN3_SLOT_BYTES
        assert info["attention_backend"] == "FLASH_ATTN"
        assert info["slot_file"] == tier.slot_file

        record = json.loads((tmp_path / "native_ssd_config.json").read_text())
        assert record["engine_id"] == "test-engine"
        for field in (
            "model",
            "kv_cache_layout",
            "io_mode",
            "num_slots",
            "slot_bytes",
            "validated_qwen3_0_6b",
        ):
            assert record[field] == info[field]

        config_info = dict(tier.config_info())
        assert set(config_info) == set(NativeSsdTierManager.config_info_keys({}))
        assert config_info["native_ssd_io_mode"] == "buffered"
        assert config_info["native_ssd_num_slots"] == "4"
        assert config_info["native_ssd_slot_bytes"] == str(_QWEN3_SLOT_BYTES)
        assert config_info["native_ssd_blocks_per_chunk"] == "1"
        assert config_info["native_ssd_model"] == _QWEN3_MODEL
        assert config_info["native_ssd_kv_layout"] == layout
        assert config_info["native_ssd_attention_backend"] == "FLASH_ATTN"
        spec_keys = TieringOffloadingSpec.config_info_keys(
            {"secondary_tiers": [{"type": "native_ssd"}]}
        )
        assert set(config_info) <= set(spec_keys)
    finally:
        tier.shutdown()
        tier.shutdown()  # idempotent
    assert tier.engine.closed is True


def _invalid_qwen3_case(kind: str) -> tuple[OffloadingConfig, int]:
    if kind == "dtype":
        return _offloading_config(dtype="float32"), _QWEN3_SLOT_BYTES
    if kind == "layout":
        return _offloading_config(layout="NHD"), _QWEN3_SLOT_BYTES
    if kind == "layers":
        return _offloading_config(layer_names=_QWEN3_LAYERS[:-1]), _QWEN3_SLOT_BYTES
    if kind == "blocks_per_chunk":
        return _offloading_config(blocks_per_chunk=2), _QWEN3_SLOT_BYTES
    if kind == "world_size":
        return _offloading_config(world_size=2), _QWEN3_SLOT_BYTES
    if kind == "canonical_layout":
        return _offloading_config(canonical_layout=True), _QWEN3_SLOT_BYTES
    if kind == "bytes_per_chunk":
        half = _QWEN3_SLOT_BYTES // 2
        return _offloading_config(kv_bytes_per_block=half), half
    raise AssertionError(kind)


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("dtype", "BF16 KV"),
        ("layout", "LBNHC/LBHNC"),
        ("layers", "28 attention layers"),
        ("blocks_per_chunk", "one GPU block"),
        ("world_size", "single worker"),
        ("canonical_layout", "canonical_layout"),
        ("bytes_per_chunk", "layout mismatch"),
    ],
)
def test_qwen3_layout_validation_rejects_incompatible_fingerprints(
    tmp_path, kind, match
):
    config, block_bytes = _invalid_qwen3_case(kind)
    spec = TieringOffloadingSpec(config)
    tensor = _page_aligned_zero_tensor(4, block_bytes, torch.uint8)
    with pytest.raises(ValueError, match=match):
        NativeSsdTierManager(
            offloading_spec=spec,
            parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
            tier_type="native_ssd",
            root_dir=str(tmp_path / kind),
            ssd_bytes_to_use=2 * block_bytes,
            use_o_direct=False,
        )


def test_non_qwen_model_is_accepted_with_structural_validation(tmp_path):
    block = _BLOCK_ELEMENTS * 4
    spec = TieringOffloadingSpec(
        _offloading_config(
            name="test-model",
            dtype="float32",
            layout=None,
            layer_names=("layer0", "layer1", "layer2", "layer3"),
            tokens_per_block=16,
            kv_bytes_per_block=block,
        )
    )
    assert spec.kv_bytes_per_chunk == block and spec.num_chunks == 4
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    tier, block_bytes = _make_tier(tmp_path, tensor, spec=spec, num_slots=4)
    assert block_bytes == block
    expected = [tensor[i].numpy().tobytes() for i in (0, 1)]
    try:
        assert tier.layout_info["validated_qwen3_0_6b"] is False
        assert tier.layout_info["model"] == "test-model"
        assert tier.layout_info["bytes_per_chunk"] == block
        assert tier.num_slots == 4
        assert tier.config_info()["native_ssd_kv_layout"] == ""

        keys = [key(1), key(2)]
        tier.submit_store(make_job(1, keys, [0, 1]))
        assert tier.engine.drain(5.0) is True
        [stored] = list(tier.get_finished_jobs())
        assert stored.success is True
        assert [tier.lookup(k, _CTX) for k in keys] == [LookupResult.HIT] * 2

        tier.submit_load(make_job(2, keys, [2, 3], is_promotion=True))
        assert tier.engine.drain(5.0) is True
        [loaded] = list(tier.get_finished_jobs())
        assert loaded.success is True and loaded.successful_keys is None
        assert [tensor[2].numpy().tobytes(), tensor[3].numpy().tobytes()] == expected
        raw = Path(tier.slot_file).read_bytes()
        for payload in expected:
            offset = raw.find(payload)
            assert offset >= 0 and offset % block == 0
    finally:
        tier.shutdown()


@pytest.mark.parametrize("tokens_per_block", [16, 32, 64])
def test_qwen3_block_size_ablation_layouts_validate(tmp_path, tokens_per_block):
    """The Phase C 16/32/64-token block-size ablation stays on the validated
    Qwen3 layout: chunk bytes scale with tokens and the measured 8K reload
    threshold converts to 512/256/128 chunks."""
    slot_bytes = _QWEN3_SLOT_BYTES * tokens_per_block // 64
    spec = TieringOffloadingSpec(
        _offloading_config(
            tokens_per_block=tokens_per_block, kv_bytes_per_block=slot_bytes
        )
    )
    assert spec.kv_bytes_per_chunk == slot_bytes
    tensor = _page_aligned_zero_tensor(4, slot_bytes, torch.uint8)
    tier = NativeSsdTierManager(
        offloading_spec=spec,
        parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
        tier_type="native_ssd",
        root_dir=str(tmp_path / f"bs{tokens_per_block}"),
        ssd_bytes_to_use=4 * slot_bytes,
        n_read_threads=1,
        n_write_threads=1,
        use_o_direct=False,
    )
    try:
        info = tier.layout_info
        assert info["validated_qwen3_0_6b"] is True
        assert info["tokens_per_block"] == tokens_per_block
        assert info["bytes_per_chunk"] == slot_bytes
        assert info["layer_page_bytes"] == 4096 * tokens_per_block
        assert info["kv_bytes_per_token"] == 4096
        assert tier.min_reload_tokens == 5120
        assert tier.min_reload_chunks == 5120 // tokens_per_block
        assert info["min_reload_chunks"] == 5120 // tokens_per_block

        keys = [key(1), key(2)]
        tier.submit_store(make_job(1, keys, [0, 1]))
        assert tier.engine.drain(5.0) is True
        [stored] = list(tier.get_finished_jobs())
        assert stored.success is True
        assert stored.transfer_bytes == 2 * slot_bytes
        assert [tier.lookup(k, _CTX) for k in keys] == [LookupResult.HIT] * 2
    finally:
        tier.shutdown()


def test_manager_rejects_invalid_capacity_access_mode_and_root(tmp_path):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    spec = _make_offloading_spec()

    def make(**kwargs):
        return NativeSsdTierManager(
            offloading_spec=spec,
            parent_ctx=_parent_ctx(view),
            tier_type="native_ssd",
            root_dir=kwargs.pop("root_dir", str(tmp_path / "tier")),
            use_o_direct=False,
            n_read_threads=1,
            n_write_threads=1,
            **kwargs,
        )

    with pytest.raises(ValueError, match="access_mode must allow writes"):
        make(ssd_bytes_to_use=2 * block, access_mode="read")
    with pytest.raises(ValueError, match="Invalid access_mode"):
        make(ssd_bytes_to_use=2 * block, access_mode="both")
    with pytest.raises(ValueError, match="root_dir"):
        make(ssd_bytes_to_use=2 * block, root_dir="")
    with pytest.raises(ValueError, match="disagree"):
        make(num_slots=3, ssd_bytes_to_use=2 * block)
    with pytest.raises(ValueError, match="num_slots must be positive"):
        make(num_slots=0)
    with pytest.raises(ValueError, match="smaller than one"):
        make(ssd_bytes_to_use=block // 2)

    tier = make(ssd_bytes_to_use=2 * block + 4096)  # floors to whole slots
    try:
        assert tier.num_slots == 2
        assert tier.layout_info["capacity_bytes"] == 2 * block
    finally:
        tier.shutdown()
    tier = make(num_slots=2)
    try:
        assert tier.num_slots == 2
    finally:
        tier.shutdown()


def test_tier_emits_stored_and_evicted_events(tmp_path):
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    spec = _make_offloading_spec(enable_kv_cache_events=True)
    tier, block = _make_tier(
        tmp_path,
        tensor,
        spec=spec,
        num_slots=2,
        enable_kv_events=True,
        locality="LOCAL",
    )
    try:
        keys = [key(1), key(2)]
        ctx = ReqContext(
            req_id="writer", _offload_key_positions={keys[0]: 32, keys[1]: 64}
        )
        tier.submit_store(make_job(1, keys, [0, 1], req_context=ctx))
        assert tier.engine.drain(5.0) is True
        [stored] = list(tier.get_finished_jobs())
        assert stored.success is True
        events = list(tier.take_events())
        assert len(events) == 1
        event = events[0]
        assert event.keys == keys and event.medium is Medium.STORAGE
        assert event.removed is False and event.locality is Locality.LOCAL
        assert event.req_id == "writer" and event.positions == [32, 64]
        assert list(tier.take_events()) == []

        tier.submit_store(make_job(2, [key(3)], [2]))
        assert tier.engine.drain(5.0) is True
        [evicting] = list(tier.get_finished_jobs())
        assert evicting.success is True
        events = list(tier.take_events())
        assert len(events) == 2
        new_event, evicted_event = events
        assert new_event.keys == [key(3)] and new_event.removed is False
        assert new_event.req_id == _CTX.req_id and new_event.positions == [None]
        assert evicted_event.keys == [key(1)] and evicted_event.removed is True
        assert evicted_event.medium is Medium.STORAGE
        assert evicted_event.locality is Locality.LOCAL
        assert evicted_event.req_id is None
        assert tier.lookup(key(1), _CTX) is LookupResult.MISS
        assert tier.lookup(key(3), _CTX) is LookupResult.HIT
        assert tier.engine.stats()["evictions"] == 1
    finally:
        tier.shutdown()


def test_events_are_disabled_by_default_and_without_the_global_flag(tmp_path):
    tensor = _page_aligned_zero_tensor(4, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    cases = (
        ("default", _make_offloading_spec(), {}),
        ("tier_only", _make_offloading_spec(), {"enable_kv_events": True}),
    )
    for name, spec, kwargs in cases:
        tier = NativeSsdTierManager(
            offloading_spec=spec,
            parent_ctx=_parent_ctx(view),
            tier_type="native_ssd",
            root_dir=str(tmp_path / name),
            ssd_bytes_to_use=2 * block,
            n_read_threads=1,
            n_write_threads=1,
            use_o_direct=False,
            **kwargs,
        )
        try:
            assert tier.events is None
            tier.submit_store(make_job(1, [key(1)], [0]))
            assert tier.engine.drain(5.0) is True
            [result] = list(tier.get_finished_jobs())
            assert result.success is True
            assert list(tier.take_events()) == []
        finally:
            tier.shutdown()


def test_tier_metrics_report_deltas_and_gauges(tmp_path):
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    tier, block = _make_tier(
        tmp_path,
        tensor,
        spec=_make_offloading_spec(),
        num_slots=2,
        attention_backend="FLASH_ATTN",
    )
    try:
        assert tier.lookup(key(1), _CTX) is LookupResult.MISS
        assert tier.lookup(key(2), _CTX) is LookupResult.MISS
        tier.submit_store(make_job(1, [key(1), key(2)], [0, 1]))
        assert tier.engine.drain(5.0) is True
        assert [r.success for r in tier.get_finished_jobs()] == [True]
        assert tier.lookup(key(1), _CTX) is LookupResult.HIT
        assert tier.lookup(key(2), _CTX) is LookupResult.HIT

        stats = tier.get_stats()
        assert stats is not None
        values = stats.reduce()
        assert values[NativeSsdMetrics.LOOKUP_HITS] == 2
        assert values[NativeSsdMetrics.LOOKUP_MISSES] == 2
        assert values[NativeSsdMetrics.WRITE_BYTES] == 2 * block
        assert values[NativeSsdMetrics.READ_BYTES] == 0
        assert values[NativeSsdMetrics.EVICTIONS] == 0
        assert values[NativeSsdMetrics.DUPLICATE_WRITES] == 0
        assert values[NativeSsdMetrics.FAILED_JOBS] == 0
        assert values[NativeSsdMetrics.QUEUE_REJECTIONS] == 0
        assert values[NativeSsdMetrics.SHORT_READS] == 0
        assert values[NativeSsdMetrics.SHORT_WRITES] == 0
        assert values[NativeSsdMetrics.CANCELLED_READ_JOBS] == 0
        assert values[NativeSsdMetrics.RESIDENT_BYTES] == 2 * block
        assert values[NativeSsdMetrics.RESIDENT_SLOTS] == 2
        assert values[NativeSsdMetrics.CAPACITY_BYTES] == 2 * block
        assert values[NativeSsdMetrics.INFLIGHT_READ_JOBS] == 0
        assert values[NativeSsdMetrics.INFLIGHT_WRITE_JOBS] == 0

        tier.submit_load(make_job(2, [key(1)], [2], is_promotion=True))
        assert tier.engine.drain(5.0) is True
        [loaded] = list(tier.get_finished_jobs())
        assert loaded.success is True
        stats = tier.get_stats()
        assert stats is not None
        values = stats.reduce()
        assert values[NativeSsdMetrics.READ_BYTES] == block
        assert values[NativeSsdMetrics.WRITE_BYTES] == 0
        assert values[NativeSsdMetrics.LOOKUP_HITS] == 0
        assert values[NativeSsdMetrics.RESIDENT_SLOTS] == 2
        assert values[NativeSsdMetrics.RESIDENT_BYTES] == 2 * block

        # k1's load refreshed it, so k2 is now the LRU entry to evict.
        tier.submit_store(make_job(3, [key(3)], [0]))
        assert tier.engine.drain(5.0) is True
        [stored] = list(tier.get_finished_jobs())
        assert stored.success is True
        stats = tier.get_stats()
        assert stats is not None
        values = stats.reduce()
        assert values[NativeSsdMetrics.EVICTIONS] == 1
        assert values[NativeSsdMetrics.WRITE_BYTES] == block
        assert values[NativeSsdMetrics.RESIDENT_SLOTS] == 2
        assert values[NativeSsdMetrics.CAPACITY_BYTES] == 2 * block

        tier.submit_store(make_job(4, [key(3)], [1]))  # duplicate write
        assert tier.engine.drain(5.0) is True
        [dup] = list(tier.get_finished_jobs())
        assert dup.success is True
        stats = tier.get_stats()
        assert stats is not None
        values = stats.reduce()
        assert values[NativeSsdMetrics.DUPLICATE_WRITES] == 1
        assert values[NativeSsdMetrics.WRITE_BYTES] == 0
    finally:
        tier.shutdown()


def test_tier_partial_store_emits_stored_event_only_for_published_prefix(tmp_path):
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    spec = _make_offloading_spec(enable_kv_cache_events=True)
    tier, block = _make_tier(
        tmp_path,
        tensor,
        spec=spec,
        num_slots=4,
        enable_kv_events=True,
        locality="LOCAL",
    )
    try:
        keys = [key(1), key(2)]
        ctx = ReqContext(
            req_id="partial", _offload_key_positions={keys[0]: 32, keys[1]: 64}
        )
        # The second slot is beyond RLIMIT_FSIZE: the last block write is short.
        with _file_size_limit(block):
            tier.submit_store(make_job(1, keys, [0, 1], req_context=ctx))
            assert tier.engine.drain(5.0) is True
        [result] = list(tier.get_finished_jobs())
        assert result.success is False
        assert result.store_outcomes == (StoreOutcome.PUBLISHED, StoreOutcome.FAILED)
        assert result.transfer_bytes == block
        events = list(tier.take_events())
        assert len(events) == 1
        assert events[0].keys == [keys[0]] and events[0].removed is False
        assert events[0].positions == [32] and events[0].req_id == "partial"
        assert tier.lookup(keys[0], _CTX) is LookupResult.HIT
        assert tier.lookup(keys[1], _CTX) is LookupResult.MISS
        assert tier.engine.stats()["short_writes"] == 1
    finally:
        tier.shutdown()


def test_tier_replica_and_inflight_duplicate_store_outcomes_emit_no_event(tmp_path):
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    spec = _make_offloading_spec(enable_kv_cache_events=True)
    tier, block = _make_tier(
        tmp_path,
        tensor,
        spec=spec,
        num_slots=4,
        enable_kv_events=True,
        locality="LOCAL",
    )
    try:
        keys = [key(1), key(2), key(3)]
        ctx = ReqContext(
            req_id="writer",
            _offload_key_positions={keys[0]: 32, keys[1]: 64, keys[2]: 96},
        )
        tier.submit_store(make_job(1, keys[:2], [0, 1], req_context=ctx))
        assert tier.engine.drain(5.0) is True
        [seeded] = list(tier.get_finished_jobs())
        assert seeded.store_outcomes == (
            StoreOutcome.PUBLISHED,
            StoreOutcome.PUBLISHED,
        )
        assert [event.keys for event in tier.take_events()] == [keys[:2]]
        store_bytes = tier.engine.stats()["store_bytes"]

        # An already-READY replica writes nothing and announces nothing.
        tier.submit_store(make_job(2, [keys[0]], [2]))
        assert tier.engine.drain(5.0) is True
        [replica] = list(tier.get_finished_jobs())
        assert replica.success is True and replica.transfer_bytes == 0
        assert replica.store_outcomes == (StoreOutcome.REPLICA,)
        assert replica.transfer_time == 0.0 and replica.wait_time == 0.0
        assert list(tier.take_events()) == []
        assert tier.engine.stats()["store_bytes"] == store_bytes

        # An in-flight duplicate waits for the original and emits no event.
        tier.engine.set_io_paused(False, True)
        tier.submit_store(make_job(3, [keys[2]], [3], req_context=ctx))
        tier.submit_store(make_job(4, [keys[2]], [0], req_context=ctx))
        assert list(tier.get_finished_jobs()) == []
        assert tier.engine.drain(0.0) is False
        tier.engine.set_io_paused(False, False)
        assert tier.engine.drain(5.0) is True
        by_id = {res.job_id: res for res in tier.get_finished_jobs()}
        assert set(by_id) == {3, 4}
        assert by_id[3].success is True and by_id[3].transfer_bytes == block
        assert by_id[3].store_outcomes == (StoreOutcome.PUBLISHED,)
        assert by_id[3].transfer_time > 0.0 and by_id[3].wait_time == 0.0
        assert by_id[4].success is True and by_id[4].transfer_bytes == 0
        assert by_id[4].store_outcomes == (StoreOutcome.INFLIGHT_DUPLICATE,)
        assert by_id[4].transfer_time == 0.0 and by_id[4].wait_time > 0.0
        events = list(tier.take_events())
        assert [event.keys for event in events] == [[keys[2]]]
        assert events[0].removed is False and events[0].positions == [96]
        stats = tier.engine.stats()
        assert stats["store_bytes"] == store_bytes + block
        assert stats["duplicate_writes"] == 2
    finally:
        tier.engine.set_io_paused(False, False)
        tier.shutdown()


def test_tier_rejected_store_reports_failed_outcomes_without_event(tmp_path):
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    spec = _make_offloading_spec(enable_kv_cache_events=True)
    tier, block = _make_tier(
        tmp_path,
        tensor,
        spec=spec,
        num_slots=4,
        enable_kv_events=True,
        max_inflight_jobs=1,
    )
    try:
        keys = [key(1), key(2)]
        tier.engine.set_io_paused(False, True)
        tier.submit_store(make_job(1, [keys[0]], [0]))
        tier.submit_store(make_job(2, keys, [1, 2]))
        [rejected] = list(tier.get_finished_jobs())
        assert rejected.job_id == 2 and rejected.success is False
        assert rejected.transfer_bytes == 0
        assert rejected.store_outcomes == (StoreOutcome.FAILED, StoreOutcome.FAILED)
        assert tier.engine.stats()["queue_rejections"] == 1
        assert list(tier.take_events()) == []

        tier.engine.set_io_paused(False, False)
        assert tier.engine.drain(5.0) is True
        [accepted] = list(tier.get_finished_jobs())
        assert accepted.job_id == 1 and accepted.success is True
        assert accepted.store_outcomes == (StoreOutcome.PUBLISHED,)
        assert [event.keys for event in tier.take_events()] == [[keys[0]]]
    finally:
        tier.engine.set_io_paused(False, False)
        tier.shutdown()


# ---------------------------------------------------------------------------
# native_ssd inside TieringOffloadingManager
# ---------------------------------------------------------------------------


def test_cascade_and_promotion_roundtrip_through_tiering_manager(
    tmp_path, manager_lock
):
    spec = _make_offloading_spec(enable_kv_cache_events=True)
    manager, primary, tier, tensor, block = _make_managed_tier(
        tmp_path,
        manager_lock,
        spec=spec,
        enable_kv_events=True,
        locality="LOCAL",
    )
    keys = [key(1), key(2)]
    expected = [tensor[i].numpy().tobytes() for i in (0, 1)]
    req_ctx = ReqContext(
        req_id="cascade", _offload_key_positions={keys[0]: 64, keys[1]: 128}
    )
    try:
        manager.on_new_request(req_ctx)
        out = manager.prepare_store(keys, req_ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == keys
        assert [int(c) for c in out.store_spec.chunk_ids] == [0, 1]
        manager.complete_store(keys, req_ctx, trigger=StoreTrigger.ON_COMPUTE)
        _settle(manager, tier)

        assert [tier.lookup(k, req_ctx) for k in keys] == [LookupResult.HIT] * 2
        assert tier.engine.stats()["ready_slots"] == 2
        raw = Path(tier.slot_file).read_bytes()
        for payload in expected:
            offset = raw.find(payload)
            assert offset >= 0 and offset % block == 0
        events = [e for e in manager.take_events() if e.medium is Medium.STORAGE]
        assert len(events) == 1
        assert events[0].keys == keys and events[0].removed is False
        assert events[0].req_id == "cascade" and events[0].positions == [64, 128]
        assert not manager.has_pending_work()

        manager.on_request_finished(req_ctx)
        manager.reset_cache()
        manager.on_reset_flushed()
        assert primary.lookup(keys[0], req_ctx) is LookupResult.MISS
        assert tier.lookup(keys[0], req_ctx) is LookupResult.HIT

        reader = ReqContext(req_id="promote")
        manager.on_new_request(reader)
        assert [manager.lookup(k, reader) for k in keys] == [
            LookupResult.HIT_PENDING
        ] * 2
        _settle(manager, tier)
        assert [manager.lookup(k, reader) for k in keys] == [LookupResult.HIT] * 2

        sources = manager.commit_hits(keys, reader)
        assert sources == dict.fromkeys(keys, CacheHitSource.DISK)
        load_spec = manager.prepare_load(keys, reader)
        chunk_ids = [int(c) for c in load_spec.chunk_ids]
        assert [tensor[c].numpy().tobytes() for c in chunk_ids] == expected
        manager.complete_load(keys, reader)
        manager.on_request_finished(reader)
        assert not manager.has_pending_work()
        assert [e for e in manager.take_events() if e.medium is Medium.STORAGE] == []
    finally:
        manager.shutdown()
        tier.shutdown()


def test_partial_promotion_failure_keeps_prefix_and_recomputes_tail(
    tmp_path, manager_lock, monkeypatch
):
    manager, primary, tier, tensor, block = _make_managed_tier(tmp_path, manager_lock)
    keys = [key(1), key(2)]
    expected = {k: tensor[i].numpy().tobytes() for i, k in enumerate(keys)}
    recorded = []
    real_get_finished = tier.get_finished_jobs

    def recording_get_finished():
        results = list(real_get_finished())
        recorded.extend(results)
        return results

    try:
        tier.submit_store(make_job(1, keys, [0, 1]))
        assert tier.engine.drain(5.0) is True
        [seeded] = list(tier.get_finished_jobs())
        assert seeded.success is True
        raw = Path(tier.slot_file).read_bytes()
        tail_offset = raw.find(expected[keys[1]])
        assert tail_offset > 0 and tail_offset % block == 0
        os.truncate(tier.slot_file, tail_offset + 4096)  # head intact, tail short

        monkeypatch.setattr(tier, "get_finished_jobs", recording_get_finished)
        req_ctx = ReqContext(
            req_id="partial",
            _offload_key_positions={keys[0]: 64, keys[1]: 128},
        )
        manager.on_new_request(req_ctx)
        assert [manager.lookup(k, req_ctx) for k in keys] == [
            LookupResult.HIT_PENDING
        ] * 2
        _settle(manager, tier)

        assert len(recorded) == 1
        result = recorded[0]
        assert result.success is False
        assert result.successful_keys == (keys[0],)
        assert result.transfer_bytes == block

        assert manager.lookup(keys[0], req_ctx) is LookupResult.HIT
        assert manager.lookup(keys[1], req_ctx) is LookupResult.MISS
        assert tier.lookup(keys[1], req_ctx) is LookupResult.MISS
        stats = tier.engine.stats()
        assert stats["short_reads"] == 1 and stats["failed_jobs"] == 1
        assert stats["ready_slots"] == 1 and stats["pinned_slots"] == 0
        values = tier.get_stats().reduce()
        assert values[NativeSsdMetrics.SHORT_READS] == 1
        assert values[NativeSsdMetrics.SHORT_WRITES] == 0
        assert values[NativeSsdMetrics.CANCELLED_READ_JOBS] == 0
        assert not manager.has_pending_work()

        sources = manager.commit_hits([keys[0]], req_ctx)
        assert sources == {keys[0]: CacheHitSource.DISK}
        load_spec = manager.prepare_load([keys[0]], req_ctx)
        [head_chunk] = [int(c) for c in load_spec.chunk_ids]
        assert tensor[head_chunk].numpy().tobytes() == expected[keys[0]]
        manager.complete_load([keys[0]], req_ctx)

        # The failed tail key stays a MISS on re-lookup: no retry / livelock.
        load_jobs_before = tier.engine.stats()["load_jobs"]
        for _ in range(3):
            assert manager.lookup(keys[1], req_ctx) is LookupResult.MISS
        assert tier.engine.stats()["load_jobs"] == load_jobs_before == 1
        assert tier.engine.stats()["inflight_read_jobs"] == 0
        assert not manager.has_pending_work()

        # Recompute the tail: write new bytes into the primary tier, cascade them.
        out = manager.prepare_store([keys[1]], req_ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [keys[1]]
        [recomputed_chunk] = [int(c) for c in out.store_spec.chunk_ids]
        tensor[recomputed_chunk] = torch.arange(_BLOCK_ELEMENTS, dtype=torch.float32)
        recomputed = tensor[recomputed_chunk].numpy().tobytes()
        assert recomputed != expected[keys[1]]
        manager.complete_store([keys[1]], req_ctx, trigger=StoreTrigger.ON_COMPUTE)
        _settle(manager, tier)

        assert len(recorded) == 2 and recorded[1].success is True
        assert manager.lookup(keys[1], req_ctx) is LookupResult.HIT
        assert tier.lookup(keys[1], req_ctx) is LookupResult.HIT
        stats = tier.engine.stats()
        assert stats["ready_slots"] == 2 and stats["short_reads"] == 1
        raw = Path(tier.slot_file).read_bytes()
        offset = raw.find(recomputed)
        assert offset >= 0 and offset % block == 0
        assert manager.lookup(keys[0], req_ctx) is LookupResult.HIT

        manager.on_request_finished(req_ctx)
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()
        tier.shutdown()


def test_failed_promotion_invalidates_key_and_does_not_livelock(
    tmp_path, manager_lock, monkeypatch
):
    manager, primary, tier, tensor, block = _make_managed_tier(tmp_path, manager_lock)
    k = key(7)
    recorded = []
    real_get_finished = tier.get_finished_jobs

    def recording_get_finished():
        results = list(real_get_finished())
        recorded.extend(results)
        return results

    try:
        tier.submit_store(make_job(1, [k], [0]))
        assert tier.engine.drain(5.0) is True
        [seeded] = list(tier.get_finished_jobs())
        assert seeded.success is True
        os.truncate(tier.slot_file, 0)

        monkeypatch.setattr(tier, "get_finished_jobs", recording_get_finished)
        req_ctx = ReqContext(req_id="failed")
        manager.on_new_request(req_ctx)
        assert manager.lookup(k, req_ctx) is LookupResult.HIT_PENDING
        assert manager.primary_tier.lookup(k, req_ctx) is LookupResult.MISS
        _settle(manager, tier)

        assert len(recorded) == 1
        failed = recorded[0]
        assert failed.success is False and failed.successful_keys is None
        assert failed.transfer_bytes == 0
        assert manager.lookup(k, req_ctx) is LookupResult.MISS
        assert tier.lookup(k, req_ctx) is LookupResult.MISS
        stats = tier.engine.stats()
        assert stats["short_reads"] == 1 and stats["failed_jobs"] == 1
        assert stats["ready_slots"] == 0 and stats["pinned_slots"] == 0
        assert not manager.has_pending_work()

        load_jobs = stats["load_jobs"]
        for _ in range(3):
            assert manager.lookup(k, req_ctx) is LookupResult.MISS
            _schedule_end(manager)
        assert tier.engine.stats()["load_jobs"] == load_jobs == 1
        assert not manager.has_pending_work()

        # Recompute, cascade, and re-promote after a reset to show recovery.
        out = manager.prepare_store([k], req_ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k]
        [new_chunk] = [int(c) for c in out.store_spec.chunk_ids]
        tensor[new_chunk] = torch.arange(_BLOCK_ELEMENTS, dtype=torch.float32)
        recomputed = tensor[new_chunk].numpy().tobytes()
        manager.complete_store([k], req_ctx, trigger=StoreTrigger.ON_COMPUTE)
        _settle(manager, tier)
        assert len(recorded) == 2 and recorded[1].success is True
        assert manager.lookup(k, req_ctx) is LookupResult.HIT
        assert tier.lookup(k, req_ctx) is LookupResult.HIT

        manager.on_request_finished(req_ctx)
        manager.reset_cache()
        manager.on_reset_flushed()
        reader = ReqContext(req_id="recover")
        manager.on_new_request(reader)
        assert manager.lookup(k, reader) is LookupResult.HIT_PENDING
        _settle(manager, tier)
        assert len(recorded) == 3 and recorded[2].success is True
        assert recorded[2].successful_keys is None
        assert manager.lookup(k, reader) is LookupResult.HIT
        load_spec = manager.prepare_load([k], reader)
        [cid] = [int(c) for c in load_spec.chunk_ids]
        assert tensor[cid].numpy().tobytes() == recomputed
        manager.complete_load([k], reader)
        manager.on_request_finished(reader)
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()
        tier.shutdown()


# ---------------------------------------------------------------------------
# Completion timing contract: immediate jobs, dedupe waits, and accounting
# ---------------------------------------------------------------------------


def test_no_io_completions_report_zero_timings(tmp_path):
    """All seven immediate completion paths report zero timing fields.

    Empty batches, invalid chunks, insufficient capacity, an SSD miss and an
    all-READY replica never reach a worker; their completion record must say
    so instead of exposing uninitialised stack values.
    """
    slots = _Slots(tmp_path, num_slots=4, num_chunks=6, o_direct=False)
    engine = slots.engine
    try:
        assert engine.submit_store(1, [], []) is True
        assert engine.submit_load(2, [], []) is True
        assert engine.submit_store(3, [b"bad-store"], [99]) is True
        assert engine.submit_load(4, [b"bad-load"], [99]) is True
        assert (
            engine.submit_store(
                5, [f"too-many-{i}".encode() for i in range(5)], list(range(5))
            )
            is True
        )
        assert engine.submit_load(6, [b"absent-key"], [0]) is True
        assert engine.drain(5.0) is True
        immediate = engine.poll_finished()
        assert [f["job_id"] for f in immediate] == [1, 2, 3, 4, 5, 6]
        assert [f["success"] for f in immediate] == [
            True,
            True,
            False,
            False,
            False,
            False,
        ]

        # A real store populates the two READY keys, then the replica store is
        # the seventh no-I/O completion.
        assert engine.submit_store(7, [b"ready-a", b"ready-b"], [0, 1]) is True
        assert engine.drain(5.0) is True
        [seeded] = engine.poll_finished()
        assert (
            seeded["success"] is True
            and seeded["transfer_bytes"] == 2 * slots.slot_bytes
        )
        assert engine.submit_store(8, [b"ready-a", b"ready-b"], [0, 1]) is True
        assert engine.drain(5.0) is True
        immediate.extend(engine.poll_finished())
        assert [f["job_id"] for f in immediate] == [1, 2, 3, 4, 5, 6, 8]

        for fin in immediate:
            assert fin["transfer_bytes"] == 0
            for field in ("transfer_time", "queue_time", "wait_time"):
                assert fin[field] == 0.0, (fin, field)
            assert fin["finished_at"] > 0
        stats = engine.stats()
        assert stats["failed_jobs"] == 4
        assert stats["completed_jobs"] == 4
        assert stats["load_bytes"] == 0 and stats["store_bytes"] == 2 * slots.slot_bytes
    finally:
        engine.shutdown()


def test_inflight_duplicate_store_waits_without_io(tmp_path):
    """A dedupe follower reports wait_time, not transfer/queue time."""
    slots = _Slots(tmp_path, num_slots=2, num_chunks=2, o_direct=False)
    engine = slots.engine
    try:
        engine.set_io_paused(False, True)
        assert engine.submit_store(1, [b"k1"], [0]) is True
        assert engine.submit_store(2, [b"k1"], [0]) is True
        stats = engine.stats()
        assert stats["pending_write_jobs"] == 2 and stats["queued_write_jobs"] == 1
        # Hold the writer's I/O so the follower's wait is measurable.
        deadline = time.monotonic() + 0.05
        while time.monotonic() < deadline:
            time.sleep(0.001)
        assert engine.drain(0.0) is False
        engine.set_io_paused(False, False)
        assert engine.drain(5.0) is True
        by_id = {fin["job_id"]: fin for fin in engine.poll_finished()}
        assert set(by_id) == {1, 2}
        writer, follower = by_id[1], by_id[2]

        assert writer["success"] is True
        assert writer["transfer_bytes"] == slots.slot_bytes
        assert writer["store_outcomes"] == ["published"]
        assert writer["transfer_time"] > 0.0
        assert writer["wait_time"] == 0.0
        assert writer["queue_time"] >= 0.0

        assert follower["success"] is True
        assert follower["transfer_bytes"] == 0
        assert follower["store_outcomes"] == ["inflight_duplicate"]
        assert follower["transfer_time"] == 0.0
        assert follower["queue_time"] == 0.0
        assert follower["wait_time"] >= 0.02
        assert follower["finished_at"] >= writer["finished_at"]

        stats = engine.stats()
        assert stats["store_bytes"] == slots.slot_bytes
        assert stats["duplicate_writes"] == 1 and stats["failed_jobs"] == 0
        assert engine.lookup(b"k1") is True
    finally:
        engine.set_io_paused(False, False)
        engine.shutdown()


def test_tiering_summary_reconciles_with_native_engine_io_accounting(tmp_path):
    """Tiering totals equal native engine I/O bytes, outcomes, and failures.

    Covers a partial short write, mixed replica+publish, a pure replica, an
    in-flight duplicate pair, queue rejection, a successful promotion, a
    failed promotion (short read) and a final index reset.
    """
    import numpy as np

    from vllm.v1.kv_offload.tiering import metrics as tiering_metrics
    from vllm.v1.kv_offload.tiering.manager import JobMetadata, TieringTransferJob

    tensor = _page_aligned_rand_tensor(6, _BLOCK_ELEMENTS)
    tier, block = _make_tier(tmp_path, tensor, num_slots=4, max_inflight_jobs=2)
    tracker = tiering_metrics.TieringMetricsTracker(
        tier_types=["native_ssd"],
        num_primary_chunks=4,
        primary_chunk_size=block,
    )
    label = tracker.tier_label(0)
    recorded: list[tuple[str, object]] = []
    keys = [key(i) for i in range(1, 10)]

    def feed(kind: str, job_keys, chunk_ids, result) -> None:
        if kind == "promotion":
            ids = list(chunk_ids)

            def alloc_fn(k, _ctx, _ids=ids):
                tracker.on_promotion_allocated(0, len(_ids))
                return list(k), np.array(_ids, dtype=np.int32)

            transfer_job = TieringTransferJob(
                is_promotion=True,
                job_id=result.job_id,
                req_context=_CTX,
                keys=list(job_keys),
                alloc_fn=alloc_fn,
            )
        else:
            transfer_job = TieringTransferJob(
                is_promotion=False,
                job_id=result.job_id,
                req_context=_CTX,
                keys=list(job_keys),
                chunk_ids=np.array(chunk_ids, dtype=np.int32),
            )
        meta = JobMetadata(transfer_job, 0)
        tracker.on_job_registered(meta)
        transfer_job.materialize()
        tracker.on_job_finished(meta, result)
        recorded.append((kind, result))

    try:
        # 1) Partial short write: k0 is published before k1's write fails.
        with _file_size_limit(block):
            tier.submit_store(make_job(1, keys[:2], [0, 1]))
            assert tier.engine.drain(5.0) is True
        [partial] = list(tier.get_finished_jobs())
        assert partial.success is False and partial.transfer_bytes == block
        assert partial.store_outcomes == (
            StoreOutcome.PUBLISHED,
            StoreOutcome.FAILED,
        )
        assert partial.transfer_time is not None and partial.transfer_time > 0.0
        assert partial.wait_time == 0.0
        feed("cascade", keys[:2], [0, 1], partial)

        # 2) Same job again: k0 is a replica, k1 is newly published.
        tier.submit_store(make_job(2, keys[:2], [0, 1]))
        assert tier.engine.drain(5.0) is True
        [mixed] = list(tier.get_finished_jobs())
        assert mixed.success is True and mixed.transfer_bytes == block
        assert mixed.store_outcomes == (
            StoreOutcome.REPLICA,
            StoreOutcome.PUBLISHED,
        )
        feed("cascade", keys[:2], [0, 1], mixed)

        # 3) Pure replica: no bytes, no I/O time.
        tier.submit_store(make_job(3, [keys[0]], [2]))
        assert tier.engine.drain(5.0) is True
        [replica] = list(tier.get_finished_jobs())
        assert replica.success is True and replica.transfer_bytes == 0
        assert replica.transfer_time == 0.0 and replica.wait_time == 0.0
        assert replica.store_outcomes == (StoreOutcome.REPLICA,)
        feed("cascade", [keys[0]], [2], replica)

        # 4) In-flight duplicate: the writer publishes, the follower only waits.
        tier.engine.set_io_paused(False, True)
        tier.submit_store(make_job(4, [keys[2]], [3]))
        tier.submit_store(make_job(5, [keys[2]], [4]))
        deadline = time.monotonic() + 0.03
        while time.monotonic() < deadline:
            time.sleep(0.001)
        tier.engine.set_io_paused(False, False)
        assert tier.engine.drain(5.0) is True
        by_id = {r.job_id: r for r in tier.get_finished_jobs()}
        assert set(by_id) == {4, 5}
        assert by_id[4].store_outcomes == (StoreOutcome.PUBLISHED,)
        assert by_id[5].store_outcomes == (StoreOutcome.INFLIGHT_DUPLICATE,)
        assert by_id[5].transfer_time == 0.0 and by_id[5].wait_time > 0.0
        assert by_id[4].wait_time == 0.0
        feed("cascade", [keys[2]], [3], by_id[4])
        feed("cascade", [keys[2]], [3], by_id[5])

        # 5) Queue rejection (two writes in flight, a third offer is refused).
        tier.engine.set_io_paused(False, True)
        tier.submit_store(make_job(6, [keys[3]], [0]))
        tier.submit_store(make_job(7, [keys[4]], [1]))
        tier.submit_store(make_job(8, [keys[5]], [2]))
        [rejected] = list(tier.get_finished_jobs())
        assert rejected.job_id == 8 and rejected.success is False
        assert rejected.transfer_bytes == 0
        assert rejected.store_outcomes == (StoreOutcome.FAILED,)
        assert rejected.transfer_time is None and rejected.wait_time is None
        feed("cascade", [keys[5]], [2], rejected)
        tier.engine.set_io_paused(False, False)
        assert tier.engine.drain(5.0) is True
        for result in tier.get_finished_jobs():
            feed("cascade", [keys[3 if result.job_id == 6 else 4]], [0], result)

        # 6) Successful promotion of three keys (actual reads == reusable prefix).
        # k0 was the LRU victim of the k4 store, so promote k1..k3 instead.
        tier.submit_load(make_job(9, keys[1:4], [0, 1, 2], is_promotion=True))
        assert tier.engine.drain(5.0) is True
        [loaded] = list(tier.get_finished_jobs())
        assert loaded.success is True and loaded.transfer_bytes == 3 * block
        assert loaded.transfer_time is not None and loaded.transfer_time > 0.0
        assert loaded.wait_time == 0.0
        feed("promotion", keys[1:4], [0, 1, 2], loaded)

        # 7) Short-read promotion: the failed job still reports its time.
        os.truncate(tier.slot_file, 0)
        tier.submit_load(make_job(10, [keys[3]], [4], is_promotion=True))
        assert tier.engine.drain(5.0) is True
        [failed_load] = list(tier.get_finished_jobs())
        assert failed_load.success is False and failed_load.transfer_bytes == 0
        assert not failed_load.successful_keys
        assert failed_load.transfer_time is not None and failed_load.transfer_time > 0.0
        feed("promotion", [keys[3]], [4], failed_load)

        stats = tier.engine.stats()
        assert stats["store_bytes"] == 5 * block
        assert stats["load_bytes"] == 3 * block
        assert stats["failed_jobs"] == 2  # partial short write + short read
        assert stats["queue_rejections"] == 1

        tier_stats = tier.get_stats()
        assert tier_stats is not None
        reduced = tier_stats.reduce()
        assert reduced[NativeSsdMetrics.WRITE_BYTES] == stats["store_bytes"]
        assert reduced[NativeSsdMetrics.READ_BYTES] == stats["load_bytes"]
        assert reduced[NativeSsdMetrics.FAILED_JOBS] == stats["failed_jobs"]
        assert reduced[NativeSsdMetrics.QUEUE_REJECTIONS] == stats["queue_rejections"]

        stats_obj = tracker.take_stats()
        assert stats_obj is not None
        values = stats_obj.data["data"]
        store_results = [r for kind, r in recorded if kind == "cascade"]
        load_results = [r for kind, r in recorded if kind == "promotion"]
        assert (
            values[TieringOffloadingMetrics.WRITE_BYTES][label] == stats["store_bytes"]
        )
        assert values[TieringOffloadingMetrics.READ_BYTES][label] == stats["load_bytes"]
        assert values[TieringOffloadingMetrics.READ_REUSABLE_BYTES][label] == 3 * block
        assert values[TieringOffloadingMetrics.CASCADE_JOB_FAILURES][label] == 2
        assert values[TieringOffloadingMetrics.PROMOTION_JOB_FAILURES][label] == 1
        assert values[TieringOffloadingMetrics.WRITE_TIME][label] == pytest.approx(
            sum(r.transfer_time or 0.0 for r in store_results)
        )
        assert values[TieringOffloadingMetrics.WRITE_WAIT_TIME][label] == pytest.approx(
            sum(r.wait_time or 0.0 for r in store_results)
        )
        assert values[TieringOffloadingMetrics.READ_TIME][label] == pytest.approx(
            sum(r.transfer_time or 0.0 for r in load_results)
        )
        assert values[TieringOffloadingMetrics.WRITE_TIME][label] > 0.0
        assert values[TieringOffloadingMetrics.READ_TIME][label] > 0.0
        assert values[TieringOffloadingMetrics.WRITE_WAIT_TIME][label] > 0.0
        tracker.assert_idle()

        # 8) Reset drops only the index: byte/time counters stay monotonic.
        tier.engine.clear_index()
        after_reset = tier.engine.stats()
        assert after_reset["store_bytes"] == stats["store_bytes"]
        assert after_reset["load_bytes"] == stats["load_bytes"]
        assert after_reset["failed_jobs"] == stats["failed_jobs"]
    finally:
        tier.engine.set_io_paused(False, False)
        tier.shutdown()
