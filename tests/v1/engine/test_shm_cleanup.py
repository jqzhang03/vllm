# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reclaim shared offload region files after EngineCore/worker processes exit."""

import os
import threading
import uuid
from contextlib import nullcontext, suppress
from types import SimpleNamespace

import pytest

from vllm.config import KVTransferConfig, ParallelConfig, VllmConfig
from vllm.utils.system_utils import get_mp_context
from vllm.v1.engine import utils as engine_utils
from vllm.v1.engine.utils import CoreEngineProcManager
from vllm.v1.kv_offload.cpu.shared_offload_region import engine_region_paths

pytestmark = pytest.mark.skipif(
    not os.path.isdir("/dev/shm"), reason="requires /dev/shm"
)


class _FakeProcess:
    """EngineCore stand-in that records its shutdown sequence."""

    def __init__(self, name: str, events: list[tuple]):
        self.name = name
        self.pid: int | None = None
        self._events = events
        self._alive = False
        self._exitcode: int | None = None
        self.exits_on_join = True
        self.on_terminate = None
        self.on_join = None

    @property
    def exitcode(self) -> int | None:
        return self._exitcode

    def start(self) -> None:
        self._alive = True
        self._events.append(("start", self.name))

    def is_alive(self) -> bool:
        return self._alive

    def terminate(self) -> None:
        self._events.append(("terminate", self.name))
        if self.on_terminate is not None:
            self.on_terminate(self)

    def join(self, timeout: float | None = None) -> None:
        self._events.append(("join", self.name))
        if self.on_join is not None:
            self.on_join(self)
        if self._alive and self.exits_on_join:
            self._alive = False
            self._exitcode = 0

    def mark_exited(self, exitcode: int = 0) -> None:
        self._alive = False
        self._exitcode = exitcode


def _make_vllm_config(engine_id: str | None, *, data_parallel_size: int = 1):
    return VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=data_parallel_size,
            data_parallel_size_local=data_parallel_size,
        ),
        kv_transfer_config=(
            None
            if engine_id is None
            else KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                engine_id=engine_id,
            )
        ),
    )


def _make_manager(
    monkeypatch: pytest.MonkeyPatch,
    vllm_config: VllmConfig,
    *,
    local_engine_count: int = 1,
    start_index: int = 0,
):
    events: list[tuple] = []
    procs: list[_FakeProcess] = []

    class _FakeContext:
        def Process(self, **kwargs):
            proc = _FakeProcess(kwargs["name"], events)
            procs.append(proc)
            return proc

    monkeypatch.setattr(engine_utils, "get_mp_context", lambda: _FakeContext())
    monkeypatch.setattr(
        engine_utils,
        "_configure_uniproc_startup_threads",
        lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        engine_utils.numa_utils,
        "configure_subprocess",
        lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        engine_utils,
        "set_assigned_physical_gpu_ids_for_dp_rank",
        lambda *args, **kwargs: None,
    )
    manager = CoreEngineProcManager(
        local_engine_count=local_engine_count,
        start_index=start_index,
        local_start_index=0,
        vllm_config=vllm_config,
        local_client=True,
        handshake_address="unused",
        executor_class=object,
        collect_stats=False,
    )
    return manager, procs, events


def _create_region_files(engine_id: str, segments: int = 2) -> list[str]:
    paths = engine_region_paths(engine_id)[:segments]
    for path in paths:
        with open(path, "wb") as f:
            f.write(b"stale")
    return paths


def _remove_files(paths: list[str]) -> None:
    for path in paths:
        with suppress(FileNotFoundError):
            os.unlink(path)


def _exit_nonzero() -> None:
    raise SystemExit(1)


def test_engine_region_ids_match_engine_core_dp_naming():
    """The manager names regions exactly like run_engine_core does."""
    from vllm.v1.engine.utils import _get_engine_region_ids

    dp_config = _make_vllm_config("instance-a", data_parallel_size=2)
    assert _get_engine_region_ids(dp_config, 2, 0) == [
        "instance-a_dp0",
        "instance-a_dp1",
    ]
    # A local slice starting at a non-zero global DP rank.
    assert _get_engine_region_ids(dp_config, 1, 1) == ["instance-a_dp1"]

    single_config = _make_vllm_config("instance-b")
    assert _get_engine_region_ids(single_config, 1, 0) == ["instance-b"]
    # A non-zero global rank is suffixed even when the configured DP size is 1.
    assert _get_engine_region_ids(single_config, 1, 1) == ["instance-b_dp1"]

    no_offload = _make_vllm_config(None)
    assert _get_engine_region_ids(no_offload, 1, 0) == []


def test_proc_manager_captures_the_owned_region_ids(monkeypatch):
    """__init__ keeps the engine ids this manager must reclaim on shutdown."""
    manager, procs, _ = _make_manager(
        monkeypatch,
        _make_vllm_config("instance-a", data_parallel_size=2),
        local_engine_count=2,
    )
    try:
        assert manager._engine_region_ids == ["instance-a_dp0", "instance-a_dp1"]
        assert len(procs) == 2
    finally:
        manager._finalizer.detach()


@pytest.mark.parametrize("timeout", [10, 0.05, 0])
def test_shutdown_reclaims_region_files_after_processes_exit(monkeypatch, timeout):
    """Region files are unlinked only once EngineCore processes have exited.

    timeout=10 is the graceful path; 0.05 lets the grace expire; 0 is the
    default immediate-kill path. All three end with SIGKILL for a process that
    does not exit on SIGTERM.
    """
    engine_id = f"shm-cleanup-{uuid.uuid4()}"
    other_id = f"{engine_id}-other"
    paths = _create_region_files(engine_id)
    other_paths = _create_region_files(other_id)
    killed: list[int] = []
    manager, procs, events = _make_manager(monkeypatch, _make_vllm_config(engine_id))
    proc = procs[0]
    proc.exits_on_join = False
    proc.pid = 123456

    def fake_kill_process_tree(pid: int) -> None:
        killed.append(pid)
        proc.mark_exited(-9)

    monkeypatch.setattr("vllm.v1.utils.kill_process_tree", fake_kill_process_tree)
    monkeypatch.delenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(
        engine_utils,
        "current_platform",
        SimpleNamespace(is_rocm=lambda: False),
    )
    seen_at_terminate: list[bool] = []
    proc.on_terminate = lambda _: seen_at_terminate.append(
        all(os.path.exists(path) for path in paths)
    )

    try:
        manager.shutdown(timeout=timeout)

        assert seen_at_terminate == [True]
        assert killed == [proc.pid]
        assert ("terminate", "EngineCore") in events
        assert not any(os.path.exists(path) for path in paths)
        # Another instance's region is not part of this manager's cleanup.
        assert all(os.path.exists(path) for path in other_paths)

        # A second shutdown is a no-op: the finalizer is already detached.
        events_before = list(events)
        manager.shutdown(timeout=timeout)
        assert events == events_before
    finally:
        _remove_files(paths)
        _remove_files(other_paths)


def test_env_cleanup_grace_lets_processes_exit_before_reclaim(monkeypatch):
    """VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS is the process cleanup deadline.

    With request shutdown_timeout=0 the manager hands the env grace to
    shutdown() (not the request-cancel deadline), so a process that exits on
    SIGTERM is never force-killed and its files are then reclaimed.
    """
    engine_id = f"shm-cleanup-{uuid.uuid4()}"
    paths = _create_region_files(engine_id)
    manager, procs, events = _make_manager(monkeypatch, _make_vllm_config(engine_id))
    proc = procs[0]
    proc.pid = 123456
    timeouts: list[float | None] = []
    real_shutdown = engine_utils.shutdown

    def spy_shutdown(procs, timeout=None):
        timeouts.append(timeout)
        real_shutdown(procs, timeout=timeout)

    monkeypatch.setattr(engine_utils, "shutdown", spy_shutdown)
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "10")
    killed: list[int] = []
    monkeypatch.setattr(
        "vllm.v1.utils.kill_process_tree",
        lambda pid: killed.append(pid),
    )
    seen_at_join: list[bool] = []
    proc.on_join = lambda _: seen_at_join.append(
        all(os.path.exists(path) for path in paths)
    )

    try:
        manager.shutdown(timeout=0)

        assert timeouts == [10.0]
        assert seen_at_join == [True]
        assert killed == []
        assert ("join", "EngineCore") in events
        assert not any(os.path.exists(path) for path in paths)
    finally:
        _remove_files(paths)


def test_monitor_engine_liveness_reclaims_after_unexpected_exit():
    """The dead-engine monitor's shutdown path also reclaims the region."""
    engine_id = f"shm-cleanup-{uuid.uuid4()}"
    paths = _create_region_files(engine_id)
    ctx = get_mp_context()
    proc = ctx.Process(target=_exit_nonzero, name="EngineCore")
    proc.start()
    try:
        manager = object.__new__(CoreEngineProcManager)
        manager.manager_stopped = threading.Event()
        manager.failed_proc_name = None
        manager.processes = [proc]
        manager._request_shutdown_timeout = 0
        manager._engine_region_ids = [engine_id]
        detached = []
        manager._finalizer = SimpleNamespace(
            detach=lambda: detached.append(True) or True
        )

        manager.monitor_engine_liveness()

        assert len(detached) == 1
        assert manager.failed_proc_name == "EngineCore"
        assert not any(os.path.exists(path) for path in paths)
    finally:
        proc.join(timeout=10)
        proc.close()
        _remove_files(paths)
