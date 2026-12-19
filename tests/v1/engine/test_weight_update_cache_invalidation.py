# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-update cache invalidation wiring through EngineCore and AsyncLLM.

``finish_weight_update`` must commit the new weights, run the existing KV
cache reset, invalidate caches that persist across resets, and only then apply
the weight version, with scheduling paused for the whole sequence. These tests
drive the real methods with lightweight fakes so no GPU or engine process is
needed.
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.entrypoints.rl.offline import RLOfflineMixin
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import CheckpointState
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore, WeightUpdateState
from vllm.v1.engine.core_client import AsyncMPClient, InprocClient, SyncMPClient
from vllm.v1.engine.llm_engine import LLMEngine


def _recording_core():
    """An EngineCore holding only what finish_weight_update touches.

    Records the scheduling pause transitions and the version publication
    alongside the worker RPC and cache cleanup so tests can pin their order.
    """
    core = object.__new__(EngineCore)
    core._weight_version = "default"
    core._checkpoint_state = CheckpointState.RUNNING
    core._checkpoint_error = None
    core._kv_cache_reclaimable = False
    core.model_executor = MagicMock()
    core.model_executor.is_sleeping = False
    core.scheduler = MagicMock()
    core.scheduler.pause_state = PauseState.UNPAUSED
    core.scheduler.has_requests.return_value = True
    calls: list[tuple] = []
    connector = MagicMock()

    def worker_rpc(method, *args, **kwargs):
        calls.append(("worker_rpc", method))
        return [None]

    def reset_prefix_cache(reset_running_requests=False, reset_connector=False):
        calls.append(("reset_prefix_cache", reset_running_requests, reset_connector))
        return True

    def invalidate():
        calls.append(("invalidate_persistent_cache",))

    def set_pause_state(state):
        calls.append(("pause_state", state))
        core.scheduler.pause_state = state

    set_weight_version = EngineCore.set_weight_version

    def record_set_weight_version(version):
        calls.append(("set_weight_version", version))
        set_weight_version(core, version)

    core.model_executor.collective_rpc.side_effect = worker_rpc
    core.scheduler.reset_prefix_cache.side_effect = reset_prefix_cache
    core.scheduler.set_pause_state.side_effect = set_pause_state
    connector.invalidate_persistent_cache.side_effect = invalidate
    core.scheduler.get_kv_connector.return_value = connector
    core.set_weight_version = record_set_weight_version  # type: ignore[method-assign]
    return core, connector, calls


def _expected_calls(weight_version):
    calls = [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("invalidate_persistent_cache",),
    ]
    if weight_version is not None:
        calls.append(("set_weight_version", weight_version))
    calls.append(("pause_state", PauseState.UNPAUSED))
    return calls


@pytest.mark.parametrize(
    ("weight_version", "expected_version"),
    [(None, "default"), ("step-2", "step-2")],
)
def test_engine_core_finish_weight_update_runs_in_order(
    weight_version, expected_version
):
    """Commit, reset the local caches, clear persistent tiers, then version."""
    core, connector, calls = _recording_core()

    core.finish_weight_update(weight_version)

    assert calls == _expected_calls(weight_version)
    connector.invalidate_persistent_cache.assert_called_once_with()
    assert core.get_weight_version() == expected_version
    assert core.scheduler.pause_state == PauseState.UNPAUSED
    assert not core.is_weight_update_protected()


def test_engine_core_finish_weight_update_without_connector():
    core, _, calls = _recording_core()
    core.scheduler.get_kv_connector.return_value = None

    core.finish_weight_update("v2")

    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("set_weight_version", "v2"),
        ("pause_state", PauseState.UNPAUSED),
    ]
    assert core.get_weight_version() == "v2"


def test_engine_core_finish_weight_update_marks_uncertain_commit():
    """A failed worker commit stays protected and requires a restart."""
    core, connector, calls = _recording_core()
    core.model_executor.collective_rpc.side_effect = RuntimeError("bad weights")

    with pytest.raises(RuntimeError, match="bad weights"):
        core.finish_weight_update("v2")

    assert calls == [("pause_state", PauseState.PAUSED_ALL)]
    core.scheduler.reset_prefix_cache.assert_not_called()
    connector.invalidate_persistent_cache.assert_not_called()
    assert core.get_weight_version() == "default"
    assert core._weight_update_state is WeightUpdateState.UNCERTAIN
    assert core.is_weight_update_protected()
    assert core.scheduler.pause_state == PauseState.PAUSED_ALL


def test_engine_core_finish_weight_update_aborts_if_reset_fails():
    """A failed reset keeps protection without invalidating tiers or version."""
    core, connector, calls = _recording_core()

    def failing_reset(reset_running_requests=False, reset_connector=False):
        calls.append(("reset_prefix_cache", reset_running_requests, reset_connector))
        return False

    core.scheduler.reset_prefix_cache.side_effect = failing_reset

    with pytest.raises(RuntimeError, match="reset the KV cache"):
        core.finish_weight_update("v2")

    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
    ]
    connector.invalidate_persistent_cache.assert_not_called()
    assert core.get_weight_version() == "default"
    assert core._weight_update_state is WeightUpdateState.CACHE_RESET
    assert core.is_weight_update_protected()
    assert core.scheduler.pause_state == PauseState.PAUSED_ALL


def test_engine_core_finish_weight_update_propagates_invalidation_failure():
    core, connector, calls = _recording_core()
    connector.invalidate_persistent_cache.side_effect = RuntimeError("index busy")

    with pytest.raises(RuntimeError, match="index busy"):
        core.finish_weight_update("v2")

    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
    ]
    assert core.get_weight_version() == "default"
    assert core._weight_update_state is WeightUpdateState.PERSISTENT_INVALIDATION
    assert core.is_weight_update_protected()
    assert core.scheduler.pause_state == PauseState.PAUSED_ALL


class _AsyncCoreClient:
    """Forwards AsyncLLM's call to the real EngineCore method."""

    def __init__(self, core):
        self.core = core
        self.calls: list[str | None] = []

    async def finish_weight_update_async(self, weight_version=None):
        self.calls.append(weight_version)
        self.core.finish_weight_update(weight_version)

    def shutdown(self, timeout=None):
        return None


@pytest.mark.parametrize(
    ("weight_version", "expected_version"),
    [(None, "default"), ("step-2", "step-2")],
)
def test_async_llm_finish_weight_update_routes_through_engine_core(
    weight_version, expected_version
):
    core, connector, calls = _recording_core()
    client = _AsyncCoreClient(core)
    llm = object.__new__(AsyncLLM)
    llm.engine_core = client

    asyncio.run(llm.finish_weight_update(weight_version))

    assert client.calls == [weight_version]
    assert calls == _expected_calls(weight_version)
    connector.invalidate_persistent_cache.assert_called_once_with()
    assert core.get_weight_version() == expected_version


class _SyncCoreClient:
    def __init__(self, core):
        self.core = core

    def finish_weight_update(self, weight_version=None):
        self.core.finish_weight_update(weight_version)


class _OfflineLLM(RLOfflineMixin):
    def __init__(self, llm_engine):
        self.llm_engine = llm_engine


@pytest.mark.parametrize(
    ("weight_version", "expected_version"),
    [(None, "default"), ("step-2", "step-2")],
)
def test_offline_rl_finish_weight_update_routes_through_engine_core(
    weight_version, expected_version
):
    """The offline RL mixin uses the same EngineCore path as AsyncLLM."""
    core, _, calls = _recording_core()
    engine = object.__new__(LLMEngine)
    engine.engine_core = _SyncCoreClient(core)
    llm = _OfflineLLM(engine)

    llm.finish_weight_update(weight_version)

    assert calls == _expected_calls(weight_version)
    assert core.get_weight_version() == expected_version


def test_core_clients_forward_finish_weight_update():
    """Both the in-process and multiprocess clients reach the EngineCore call."""
    inproc = object.__new__(InprocClient)
    inproc.engine_core = MagicMock()
    inproc.finish_weight_update("v2")
    inproc.engine_core.finish_weight_update.assert_called_once_with("v2")

    sync_mp = object.__new__(SyncMPClient)
    sync_mp.call_utility = MagicMock()
    sync_mp.finish_weight_update("v3")
    sync_mp.call_utility.assert_called_once_with("finish_weight_update", "v3")

    async_mp = object.__new__(AsyncMPClient)
    async_mp.call_utility_async = AsyncMock(return_value=None)
    asyncio.run(async_mp.finish_weight_update_async("v4"))
    async_mp.call_utility_async.assert_awaited_once_with("finish_weight_update", "v4")


def test_offloading_connector_forwards_persistent_invalidation():
    connector = object.__new__(OffloadingConnector)
    scheduler = MagicMock()
    connector.connector_scheduler = scheduler

    connector.invalidate_persistent_cache()

    scheduler.invalidate_persistent_cache.assert_called_once_with()


def test_connector_scheduler_invalidation_holds_lock_and_drops_old_events():
    """The connector adapter takes the manager lock and discards events queued
    for old-weight entries; an in-progress schedule step is rejected."""
    scheduler = object.__new__(OffloadingConnectorScheduler)
    lock = threading.Lock()
    locked_during_call: list[bool] = []
    manager = MagicMock()
    manager.lock = lock
    manager.invalidate_persistent_cache.side_effect = lambda: locked_during_call.append(
        lock.locked()
    )
    scheduler.manager = manager
    scheduler._current_batch_load_jobs = {}
    scheduler._current_batch_sync_loads = set()
    scheduler._current_batch_write_candidate_block_ids = set()
    scheduler._manager_results = SimpleNamespace(events=[object()], events_stale=False)

    scheduler.invalidate_persistent_cache()

    assert locked_during_call == [True]
    manager.invalidate_persistent_cache.assert_called_once_with()
    assert scheduler._manager_results.events == []
    assert scheduler._manager_results.events_stale is True

    scheduler._current_batch_load_jobs = {1: object()}
    with pytest.raises(AssertionError):
        scheduler.invalidate_persistent_cache()


def test_multi_connector_fans_out_persistent_invalidation():
    connector = object.__new__(MultiConnector)
    children = [MagicMock(), MagicMock()]
    connector._connectors = children

    connector.invalidate_persistent_cache()

    for child in children:
        child.invalidate_persistent_cache.assert_called_once_with()
