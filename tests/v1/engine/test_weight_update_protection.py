# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-update protection state machine and cleanup recovery.

The engine is protected (scheduling paused, steps skipped) before the worker
commit starts and stays protected until the old-weight caches are cleared, the
version is published and scheduling resumes. A cleanup failure keeps that
protection and is recovered by retrying only the failed cleanup stage. An
uncertain worker commit cannot be recovered; it requires a restart.
"""

import asyncio
from collections import deque
from http import HTTPStatus
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.entrypoints.rl.offline import RLOfflineMixin
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import CheckpointState
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore, EngineCoreProc, WeightUpdateState
from vllm.v1.engine.core_client import AsyncMPClient, InprocClient, SyncMPClient
from vllm.v1.engine.llm_engine import LLMEngine


def _core(*, reset_results=None, invalidate_errors=None):
    """A bare EngineCoreProc running the real state machine with scripted
    cleanup outcomes, recording every observable step in order."""
    core = object.__new__(EngineCoreProc)
    core._weight_version = "default"
    core._checkpoint_state = CheckpointState.RUNNING
    core._checkpoint_error = None
    core._kv_cache_reclaimable = False
    core.model_executor = MagicMock()
    core.model_executor.is_sleeping = False
    core.scheduler = MagicMock()
    core.scheduler.pause_state = PauseState.UNPAUSED
    core.scheduler.has_requests.return_value = True
    core.engines_running = False
    core.batch_queue = None
    core.deferred_step = None
    core.prefill_schedule_interval = 1
    calls: list[tuple] = []
    connector = MagicMock()
    resets = iter(reset_results or [])
    invalidations = iter(invalidate_errors or [])

    def worker_rpc(method, *args, **kwargs):
        calls.append(("worker_rpc", method))
        return [None]

    def reset_prefix_cache(reset_running_requests=False, reset_connector=False):
        calls.append(("reset_prefix_cache", reset_running_requests, reset_connector))
        result = next(resets, True)
        if isinstance(result, BaseException):
            raise result
        return result

    def invalidate():
        calls.append(("invalidate_persistent_cache",))
        error = next(invalidations, None)
        if error is not None:
            raise error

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


def _assert_protected(core):
    assert core.is_weight_update_protected()
    assert core.scheduler.pause_state == PauseState.PAUSED_ALL
    assert not core.is_inference_ready()


@pytest.mark.parametrize(
    ("reset_results", "match"),
    [
        pytest.param([False, True], "reset the KV cache", id="returns-false"),
        pytest.param([RuntimeError("reset failed"), True], "reset failed", id="raises"),
    ],
)
def test_reset_failure_keeps_protection_until_recovery_retries_it(reset_results, match):
    """A failed reset leaves the engine protected and the version unpublished;
    recovery retries the reset, then finishes invalidation, version and resume."""
    core, connector, calls = _core(reset_results=reset_results)

    with pytest.raises(RuntimeError, match=match):
        core.finish_weight_update("step-2")

    _assert_protected(core)
    assert core._weight_update_state is WeightUpdateState.CACHE_RESET
    assert core.get_weight_version() == "default"
    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
    ]
    connector.invalidate_persistent_cache.assert_not_called()

    core.recover_weight_update_cleanup()

    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("reset_prefix_cache", True, True),
        ("invalidate_persistent_cache",),
        ("set_weight_version", "step-2"),
        ("pause_state", PauseState.UNPAUSED),
    ]
    connector.invalidate_persistent_cache.assert_called_once_with()
    assert core.get_weight_version() == "step-2"
    assert core.scheduler.pause_state == PauseState.UNPAUSED
    assert not core.is_weight_update_protected()

    # Recovery is a no-op once everything is clean.
    core.recover_weight_update_cleanup()
    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("reset_prefix_cache", True, True),
        ("invalidate_persistent_cache",),
        ("set_weight_version", "step-2"),
        ("pause_state", PauseState.UNPAUSED),
    ]


def test_invalidation_failure_recovery_retries_only_invalidation():
    """After the reset succeeded, recovery must not reset the caches again."""
    core, connector, calls = _core(invalidate_errors=[RuntimeError("index busy")])

    with pytest.raises(RuntimeError, match="index busy"):
        core.finish_weight_update("step-2")

    _assert_protected(core)
    assert core._weight_update_state is WeightUpdateState.PERSISTENT_INVALIDATION
    assert core.get_weight_version() == "default"
    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("invalidate_persistent_cache",),
    ]

    core.recover_weight_update_cleanup()

    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("invalidate_persistent_cache",),
        ("invalidate_persistent_cache",),
        ("set_weight_version", "step-2"),
        ("pause_state", PauseState.UNPAUSED),
    ]
    assert calls.count(("reset_prefix_cache", True, True)) == 1
    assert connector.invalidate_persistent_cache.call_count == 2
    assert core.get_weight_version() == "step-2"
    assert core.scheduler.pause_state == PauseState.UNPAUSED
    assert not core.is_weight_update_protected()

    core.recover_weight_update_cleanup()
    assert calls.count(("invalidate_persistent_cache",)) == 2
    assert calls.count(("reset_prefix_cache", True, True)) == 1


def test_recovery_without_version_keeps_the_previous_version():
    """A no-version update still cleans up and resumes, without a new label."""
    core, connector, calls = _core(reset_results=[False, True])

    with pytest.raises(RuntimeError, match="reset the KV cache"):
        core.finish_weight_update()

    _assert_protected(core)
    core.recover_weight_update_cleanup()

    assert calls == [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("reset_prefix_cache", True, True),
        ("invalidate_persistent_cache",),
        ("pause_state", PauseState.UNPAUSED),
    ]
    assert core.get_weight_version() == "default"
    assert core.scheduler.pause_state == PauseState.UNPAUSED
    assert not core.is_weight_update_protected()


def test_recovery_after_clean_update_is_a_noop():
    core, connector, calls = _core()
    core.finish_weight_update("step-2")
    before = list(calls)

    core.recover_weight_update_cleanup()

    assert calls == before
    assert core.get_weight_version() == "step-2"
    assert connector.invalidate_persistent_cache.call_count == 1


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError("worker died"), id="raises"),
        pytest.param(TimeoutError("commit timed out"), id="timeout"),
    ],
)
def test_uncertain_commit_requires_a_restart(error):
    """A worker commit whose result is unknown never runs cleanup or recovery;
    protection stays and only an engine restart can resume scheduling."""
    core, connector, calls = _core()
    core.model_executor.collective_rpc.side_effect = error

    with pytest.raises(type(error), match=str(error)):
        core.finish_weight_update("step-2")

    _assert_protected(core)
    assert core._weight_update_state is WeightUpdateState.UNCERTAIN
    assert calls == [("pause_state", PauseState.PAUSED_ALL)]
    assert core.get_weight_version() == "default"
    core.scheduler.reset_prefix_cache.assert_not_called()
    connector.invalidate_persistent_cache.assert_not_called()

    with pytest.raises(RuntimeError, match="uncertain"):
        core.recover_weight_update_cleanup()
    with pytest.raises(RuntimeError, match="uncertain"):
        core.finish_weight_update("step-3")
    with pytest.raises(RuntimeError, match="uncertain"):
        core.resume_scheduler()
    with pytest.raises(RuntimeError, match="uncertain"):
        core.wake_up()

    assert calls == [("pause_state", PauseState.PAUSED_ALL)]
    _assert_protected(core)
    assert core.step() == ({}, False)
    core.scheduler.schedule.assert_not_called()


def test_scheduling_is_blocked_while_protected_and_resumes_after_recovery():
    """No new step may be scheduled while cleanup is pending; a successful
    recovery restores the paused scheduling state and steps run again."""
    core, _, calls = _core(reset_results=[False, True])
    assert core.has_work()

    with pytest.raises(RuntimeError, match="reset the KV cache"):
        core.finish_weight_update("step-2")

    assert not core.has_work()
    core.scheduler.schedule.side_effect = AssertionError("scheduled while protected")
    assert core.step() == ({}, False)
    core.scheduler.schedule.assert_not_called()
    for action in (core.resume_scheduler, core.pause_scheduler, core.wake_up):
        with pytest.raises(RuntimeError, match="protected"):
            action()
    _assert_protected(core)

    core.recover_weight_update_cleanup()

    assert not core.is_weight_update_protected()
    assert core.scheduler.pause_state == PauseState.UNPAUSED
    assert core.has_work()
    core.scheduler.schedule.side_effect = RuntimeError("scheduling resumed")
    with pytest.raises(RuntimeError, match="scheduling resumed"):
        core.step()
    assert core.is_inference_ready()


def test_batch_queue_step_skips_new_scheduling_while_protected():
    """The pipelined step path must not start a new batch while protected."""
    core, _, _ = _core(reset_results=[False, True])
    core.batch_queue = deque()
    core.batch_queue_size = 2
    core.deferred_step = None

    with pytest.raises(RuntimeError, match="reset the KV cache"):
        core.finish_weight_update("step-2")

    core.scheduler.should_schedule.return_value = True
    core.scheduler.schedule.side_effect = AssertionError("scheduled while protected")
    assert core.step_with_batch_queue() == (None, False)
    core.scheduler.schedule.assert_not_called()

    core.recover_weight_update_cleanup()
    core.scheduler.schedule.side_effect = RuntimeError("scheduling resumed")
    with pytest.raises(RuntimeError, match="scheduling resumed"):
        core.step_with_batch_queue()


@pytest.mark.parametrize(
    "prior_state", [PauseState.UNPAUSED, PauseState.PAUSED_NEW, PauseState.PAUSED_ALL]
)
def test_existing_pause_state_is_restored_after_a_successful_update(prior_state):
    """A user pause that was active before the update is not silently resumed;
    an unpaused engine is resumed once cleanup succeeds."""
    core, _, calls = _core()
    core.scheduler.pause_state = prior_state

    core.finish_weight_update("step-2")

    expected = [
        ("pause_state", PauseState.PAUSED_ALL),
        ("worker_rpc", "finish_weight_update"),
        ("reset_prefix_cache", True, True),
        ("invalidate_persistent_cache",),
        ("set_weight_version", "step-2"),
    ]
    if prior_state != PauseState.PAUSED_ALL:
        expected.append(("pause_state", prior_state))
    assert calls == expected
    assert core.scheduler.pause_state == prior_state
    assert not core.is_weight_update_protected()


def test_is_inference_ready_reflects_weight_update_protection():
    core, _, _ = _core(reset_results=[False, True])
    assert core.is_inference_ready()

    with pytest.raises(RuntimeError, match="reset the KV cache"):
        core.finish_weight_update("step-2")
    assert not core.is_inference_ready()

    core.recover_weight_update_cleanup()
    assert core.is_inference_ready()


class _AsyncCoreClient:
    def __init__(self):
        self.recovery_calls = 0

    async def recover_weight_update_cleanup_async(self):
        self.recovery_calls += 1

    def shutdown(self, timeout=None):
        return None


class _SyncCoreClient:
    def __init__(self):
        self.recovery_calls = 0

    def recover_weight_update_cleanup(self):
        self.recovery_calls += 1


class _OfflineLLM(RLOfflineMixin):
    def __init__(self, llm_engine):
        self.llm_engine = llm_engine


def test_async_llm_recovery_routes_to_engine_core():
    engine_core = _AsyncCoreClient()
    llm = object.__new__(AsyncLLM)
    llm.engine_core = engine_core

    asyncio.run(llm.recover_weight_update_cleanup())

    assert engine_core.recovery_calls == 1


def test_llm_engine_and_offline_rl_recovery_route_to_engine_core():
    engine_core = _SyncCoreClient()
    engine = object.__new__(LLMEngine)
    engine.engine_core = engine_core
    llm = _OfflineLLM(engine)

    llm.recover_weight_update_cleanup()

    assert engine_core.recovery_calls == 1
    engine.recover_weight_update_cleanup()
    assert engine_core.recovery_calls == 2


def test_core_clients_forward_recover_weight_update_cleanup():
    inproc = object.__new__(InprocClient)
    inproc.engine_core = MagicMock()
    inproc.recover_weight_update_cleanup()
    inproc.engine_core.recover_weight_update_cleanup.assert_called_once_with()

    sync_mp = object.__new__(SyncMPClient)
    sync_mp.call_utility = MagicMock()
    sync_mp.recover_weight_update_cleanup()
    sync_mp.call_utility.assert_called_once_with("recover_weight_update_cleanup")

    async_mp = object.__new__(AsyncMPClient)
    async_mp.call_utility_async = AsyncMock(return_value=None)
    asyncio.run(async_mp.recover_weight_update_cleanup_async())
    async_mp.call_utility_async.assert_awaited_once_with(
        "recover_weight_update_cleanup"
    )


def test_online_router_exposes_weight_update_cleanup_recovery():
    from vllm.entrypoints.rl.online import api_router

    client = MagicMock()
    client.recover_weight_update_cleanup = AsyncMock(return_value=None)
    request = MagicMock()
    request.app.state.engine_client = client

    response = asyncio.run(api_router.recover_weight_update_cleanup(request))

    client.recover_weight_update_cleanup.assert_awaited_once_with()
    assert response.status_code == HTTPStatus.OK.value

    client.recover_weight_update_cleanup.side_effect = RuntimeError("uncertain")
    failed = asyncio.run(api_router.recover_weight_update_cleanup(request))
    assert failed.status_code == HTTPStatus.INTERNAL_SERVER_ERROR.value
    assert b"uncertain" in failed.body
