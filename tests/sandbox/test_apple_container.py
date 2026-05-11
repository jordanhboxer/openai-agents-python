from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from agents.sandbox.errors import ExecTimeoutError, ExecTransportError, MountConfigError

# The backend module is only importable on macOS. Tests that require it run on
# darwin only; cross-platform tests live alongside test_sandboxes_import.py.
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="Apple container sandbox is only available on macOS.",
)


def _apple_container_any() -> Any:
    """Return the ``apple_container`` module typed as ``Any``.

    Tests reach into private stdlib re-exports (``shutil``, ``asyncio``) for
    monkeypatching. Mypy strict mode flags these accesses as ``attr-defined``
    under the implicit-reexport rule, so we route through ``cast(Any, ...)``
    the same way ``tests/sandbox/test_runtime.py`` does for ``unix_local``.
    """

    from agents.sandbox.sandboxes import apple_container as apple_container_module

    return cast(Any, apple_container_module)


class _FakeProcess:
    """Minimal asyncio subprocess stand-in for tests that mock CLI invocations."""

    def __init__(self, *, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode

    async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr


def _patch_subprocess_exec(
    monkeypatch: pytest.MonkeyPatch,
    *responses: tuple[bytes, bytes, int],
) -> list[dict[str, Any]]:
    """Replace ``asyncio.create_subprocess_exec`` with a recorded fake.

    Each call pops the next ``(stdout, stderr, returncode)`` from *responses*;
    once exhausted the fake returns an empty success. The returned list captures
    the positional argv and keyword arguments of every invocation.
    """

    apple_container = _apple_container_any()
    queue = list(responses)
    captured: list[dict[str, Any]] = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured.append({"args": tuple(args), "kwargs": kwargs})
        if queue:
            stdout, stderr, returncode = queue.pop(0)
        else:
            stdout, stderr, returncode = (b"", b"", 0)
        return _FakeProcess(stdout=stdout, stderr=stderr, returncode=returncode)

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)
    return captured


def _patch_cli_present(
    monkeypatch: pytest.MonkeyPatch, path: str = "/opt/homebrew/bin/container"
) -> None:
    apple_container = _apple_container_any()
    monkeypatch.setattr(apple_container.shutil, "which", lambda _: path)


def test_apple_container_state_type_registered() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSessionState
    from agents.sandbox.session import SandboxSessionState

    assert SandboxSessionState._subclass_registry["apple_container"] is (
        AppleContainerSandboxSessionState
    )


def test_apple_container_options_type_registered() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxClientOptions
    from agents.sandbox.session import BaseSandboxClientOptions

    assert BaseSandboxClientOptions._subclass_registry["apple_container"] is (
        AppleContainerSandboxClientOptions
    )


def test_apple_container_options_positional_args() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxClientOptions

    options = AppleContainerSandboxClientOptions("python:3.12-slim", (8000,))

    assert options.image == "python:3.12-slim"
    assert options.exposed_ports == (8000,)
    assert options.type == "apple_container"
    assert options.cli == "container"
    assert options.cpus is None
    assert options.memory is None
    assert options.rosetta is False
    assert options.platform is None


def test_apple_container_options_keyword_args() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxClientOptions

    options = AppleContainerSandboxClientOptions(
        image="python:3.12-slim",
        cpus=2,
        memory="2G",
        rosetta=True,
        platform="linux/amd64",
    )

    assert options.cpus == 2
    assert options.memory == "2G"
    assert options.rosetta is True
    assert options.platform == "linux/amd64"


def test_resolve_apple_container_cli_returns_path_when_found(monkeypatch) -> None:
    apple_container = _apple_container_any()

    _patch_cli_present(monkeypatch)

    assert apple_container._resolve_apple_container_cli() == "/opt/homebrew/bin/container"


def test_resolve_apple_container_cli_raises_with_install_hint(monkeypatch) -> None:
    apple_container = _apple_container_any()

    monkeypatch.setattr(apple_container.shutil, "which", lambda _: None)

    with pytest.raises(apple_container.AppleContainerCliNotFoundError) as excinfo:
        apple_container._resolve_apple_container_cli("container")

    message = str(excinfo.value)
    assert "container" in message
    assert "brew install container" in message
    assert "container system start" in message


def test_resolve_apple_container_cli_honors_custom_binary(monkeypatch) -> None:
    apple_container = _apple_container_any()

    monkeypatch.setattr(apple_container.shutil, "which", lambda name: f"/usr/local/bin/{name}")

    assert apple_container._resolve_apple_container_cli("my-container") == (
        "/usr/local/bin/my-container"
    )


@pytest.mark.asyncio
async def test_client_create_surfaces_missing_cli_before_not_implemented(monkeypatch) -> None:
    apple_container = _apple_container_any()
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerCliNotFoundError,
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    monkeypatch.setattr(apple_container.shutil, "which", lambda _: None)

    client = AppleContainerSandboxClient()
    options = AppleContainerSandboxClientOptions(image="python:3.12-slim")

    with pytest.raises(AppleContainerCliNotFoundError):
        await client.create(options=options)


@pytest.mark.asyncio
async def test_client_create_provisions_and_starts_container(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
        AppleContainerSandboxSession,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),  # system status preflight
        (b"agents-sandbox-xyz\n", b"", 0),  # container create
        (b"", b"", 0),  # container start
    )

    client = AppleContainerSandboxClient()
    options = AppleContainerSandboxClientOptions(image="python:3.12-slim")

    session = await client.create(options=options)

    assert isinstance(session._inner, AppleContainerSandboxSession)
    state = session._inner.state
    assert state.image == "python:3.12-slim"
    assert state.container_id.startswith("agents-sandbox-")

    create_call = calls[1]
    assert create_call["args"][:5] == (
        "container",
        "create",
        "--name",
        state.container_id,
        "--init",
    )
    assert "python:3.12-slim" in create_call["args"]
    # The init command should keep the container alive so `exec` works.
    assert create_call["args"][-3:] == ("tail", "-f", "/dev/null")

    start_call = calls[2]
    assert start_call["args"] == ("container", "start", state.container_id)


@pytest.mark.asyncio
async def test_client_create_surfaces_system_not_running(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
        AppleContainerSystemNotRunningError,
    )

    _patch_cli_present(monkeypatch)
    _patch_subprocess_exec(
        monkeypatch,
        (b"", b"helper service unavailable\n", 1),
    )

    client = AppleContainerSandboxClient()
    options = AppleContainerSandboxClientOptions(image="python:3.12-slim")

    with pytest.raises(AppleContainerSystemNotRunningError, match="container system start"):
        await client.create(options=options)


@pytest.mark.asyncio
async def test_run_container_cli_executes_with_correct_argv(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import _run_container_cli

    calls = _patch_subprocess_exec(monkeypatch, (b"hello\n", b"", 0))

    result = await _run_container_cli("container", "system", "status")

    assert result.ok()
    assert result.stdout == b"hello\n"
    assert result.stderr == b""
    assert result.exit_code == 0
    assert calls[0]["args"] == ("container", "system", "status")
    assert calls[0]["kwargs"]["stdin"] is None


@pytest.mark.asyncio
async def test_run_container_cli_propagates_non_zero_exit(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import _run_container_cli

    _patch_subprocess_exec(monkeypatch, (b"", b"boom\n", 2))

    result = await _run_container_cli("container", "delete", "missing")

    assert not result.ok()
    assert result.exit_code == 2
    assert result.stderr == b"boom\n"


@pytest.mark.asyncio
async def test_run_container_cli_forwards_stdin_payload(monkeypatch) -> None:
    import asyncio as _asyncio

    apple_container = _apple_container_any()
    from agents.sandbox.sandboxes.apple_container import _run_container_cli

    captured_inputs: list[bytes | None] = []

    class _RecordingProcess(_FakeProcess):
        async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
            captured_inputs.append(input)
            return await super().communicate(input)

    captured_calls: list[dict[str, Any]] = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured_calls.append({"args": tuple(args), "kwargs": kwargs})
        return _RecordingProcess(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)

    result = await _run_container_cli("container", "exec", "-i", "abc", "cat", input=b"payload")

    assert result.ok()
    assert captured_inputs == [b"payload"]
    assert captured_calls[0]["kwargs"]["stdin"] is _asyncio.subprocess.PIPE


@pytest.mark.asyncio
async def test_assert_container_system_running_passes_when_status_ok(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import _assert_container_system_running

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(monkeypatch, (b"running\n", b"", 0))

    await _assert_container_system_running()

    assert calls[0]["args"] == ("/opt/homebrew/bin/container", "system", "status")


@pytest.mark.asyncio
async def test_assert_container_system_running_raises_when_status_fails(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSystemNotRunningError,
        _assert_container_system_running,
    )

    _patch_cli_present(monkeypatch)
    _patch_subprocess_exec(monkeypatch, (b"", b"service is not running\n", 1))

    with pytest.raises(AppleContainerSystemNotRunningError) as excinfo:
        await _assert_container_system_running()

    message = str(excinfo.value)
    assert "container system start" in message
    assert "service is not running" in message


@pytest.mark.asyncio
async def test_assert_container_system_running_propagates_missing_cli(monkeypatch) -> None:
    apple_container = _apple_container_any()
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerCliNotFoundError,
        _assert_container_system_running,
    )

    monkeypatch.setattr(apple_container.shutil, "which", lambda _: None)

    with pytest.raises(AppleContainerCliNotFoundError):
        await _assert_container_system_running()


@pytest.mark.asyncio
async def test_session_run_host_uses_state_cli_binary(monkeypatch) -> None:
    from agents.sandbox import Manifest
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxSession,
        AppleContainerSandboxSessionState,
    )
    from agents.sandbox.snapshot import NoopSnapshot

    calls = _patch_subprocess_exec(monkeypatch, (b"ok\n", b"", 0))

    state = AppleContainerSandboxSessionState(
        snapshot=NoopSnapshot(id="test"),
        manifest=Manifest(),
        image="python:3.12-slim",
        container_id="agents-test-1",
        cli="my-container",
    )
    session = AppleContainerSandboxSession(state=state)

    result = await session._run_host("inspect", "agents-test-1")

    assert result.ok()
    assert result.stdout == b"ok\n"
    assert calls[0]["args"] == ("my-container", "inspect", "agents-test-1")


def _make_session_state(
    *,
    container_id: str = "agents-test-1",
    cli: str = "container",
    image: str = "python:3.12-slim",
    exposed_ports: tuple[int, ...] = (),
) -> Any:
    from agents.sandbox import Manifest
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSessionState
    from agents.sandbox.snapshot import NoopSnapshot

    return AppleContainerSandboxSessionState(
        snapshot=NoopSnapshot(id="test"),
        manifest=Manifest(),
        image=image,
        container_id=container_id,
        cli=cli,
        exposed_ports=exposed_ports,
    )


@pytest.mark.asyncio
async def test_client_create_resource_flags_propagate(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),  # preflight
        (b"agents-sandbox-xyz\n", b"", 0),  # create
        (b"", b"", 0),  # start
    )

    options = AppleContainerSandboxClientOptions(
        image="python:3.12-slim",
        cpus=2,
        memory="2G",
        rosetta=True,
        platform="linux/amd64",
    )
    await AppleContainerSandboxClient().create(options=options)

    create_argv = calls[1]["args"]
    assert "--cpus" in create_argv and "2" in create_argv
    assert "--memory" in create_argv and "2G" in create_argv
    assert "--rosetta" in create_argv
    assert "--platform" in create_argv and "linux/amd64" in create_argv


@pytest.mark.asyncio
async def test_client_create_raises_on_create_failure(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerCommandError,
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),  # preflight
        (b"", b"image not found\n", 1),  # create fails
    )

    with pytest.raises(AppleContainerCommandError, match="image not found"):
        await AppleContainerSandboxClient().create(
            options=AppleContainerSandboxClientOptions(image="missing:latest")
        )


@pytest.mark.asyncio
async def test_client_create_raises_on_start_failure(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerCommandError,
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),  # preflight
        (b"ok\n", b"", 0),  # create
        (b"", b"network bind failed\n", 1),  # start fails
    )

    with pytest.raises(AppleContainerCommandError, match="network bind failed"):
        await AppleContainerSandboxClient().create(
            options=AppleContainerSandboxClientOptions(image="python:3.12-slim")
        )


@pytest.mark.asyncio
async def test_client_delete_runs_force_delete(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxSession,
    )
    from agents.sandbox.session import SandboxSession

    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"", b"", 0),  # stop (from shutdown)
        (b"", b"", 0),  # delete
    )

    state = _make_session_state(container_id="agents-test-delete")
    inner = AppleContainerSandboxSession(state=state)
    session = SandboxSession(inner)

    returned = await AppleContainerSandboxClient().delete(session)

    assert returned is session
    delete_call = next(
        c for c in calls if len(c["args"]) >= 2 and c["args"][1] == "delete"
    )
    assert delete_call["args"] == (
        "container",
        "delete",
        "--force",
        "agents-test-delete",
    )


@pytest.mark.asyncio
async def test_client_resume_reattaches_when_container_exists(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxSession,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),  # preflight
        (b'[{"status":"stopped"}]\n', b"", 0),  # inspect: container exists
    )

    state = _make_session_state(container_id="agents-test-resume")
    session = await AppleContainerSandboxClient().resume(state)

    inner = session._inner
    assert isinstance(inner, AppleContainerSandboxSession)
    assert inner._start_workspace_state_preserved is True
    # Only the preflight and the inspect call; no create issued.
    assert [c["args"][1] for c in calls if len(c["args"]) >= 2] == ["system", "inspect"]


@pytest.mark.asyncio
async def test_client_resume_recreates_when_container_missing(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxSession,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),  # preflight
        (b"[]\n", b"", 0),  # inspect: empty -> missing
        (b"", b"", 0),  # create
    )

    state = _make_session_state(container_id="agents-test-recreate")
    state.workspace_root_ready = True
    session = await AppleContainerSandboxClient().resume(state)

    inner = session._inner
    assert isinstance(inner, AppleContainerSandboxSession)
    # Recreation forces a workspace reapply on the next start.
    assert inner.state.workspace_root_ready is False
    assert inner._start_workspace_state_preserved is False
    create_call = next(
        c for c in calls if len(c["args"]) >= 2 and c["args"][1] == "create"
    )
    assert "agents-test-recreate" in create_call["args"]


@pytest.mark.asyncio
async def test_client_resume_rejects_foreign_state() -> None:
    from typing import Literal

    from agents.sandbox import Manifest
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxClient
    from agents.sandbox.session import SandboxSessionState
    from agents.sandbox.snapshot import NoopSnapshot

    class _OtherState(SandboxSessionState):
        type: Literal["other-backend"] = "other-backend"

    state = _OtherState(snapshot=NoopSnapshot(id="x"), manifest=Manifest())
    with pytest.raises(TypeError, match="AppleContainerSandboxSessionState"):
        await AppleContainerSandboxClient().resume(state)


@pytest.mark.asyncio
async def test_session_running_returns_true_for_status_running(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    _patch_subprocess_exec(monkeypatch, (b'[{"status":"running"}]\n', b"", 0))

    session = AppleContainerSandboxSession(state=_make_session_state())
    assert await session.running() is True


@pytest.mark.asyncio
async def test_session_running_returns_false_for_status_stopped(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    _patch_subprocess_exec(monkeypatch, (b'[{"status":"stopped"}]\n', b"", 0))

    session = AppleContainerSandboxSession(state=_make_session_state())
    assert await session.running() is False


@pytest.mark.asyncio
async def test_session_running_returns_false_when_inspect_fails(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    _patch_subprocess_exec(monkeypatch, (b"", b"not found\n", 1))

    session = AppleContainerSandboxSession(state=_make_session_state())
    assert await session.running() is False


@pytest.mark.asyncio
async def test_session_running_returns_false_for_empty_inspect_array(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    _patch_subprocess_exec(monkeypatch, (b"[]\n", b"", 0))

    session = AppleContainerSandboxSession(state=_make_session_state())
    assert await session.running() is False


@pytest.mark.asyncio
async def test_session_ensure_backend_started_is_idempotent(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    calls = _patch_subprocess_exec(
        monkeypatch,
        (b'[{"status":"running"}]\n', b"", 0),  # running() probe
    )

    session = AppleContainerSandboxSession(state=_make_session_state())
    await session._ensure_backend_started()

    # Only the inspect call was made; no `start` issued.
    assert [c["args"][1] for c in calls] == ["inspect"]


@pytest.mark.asyncio
async def test_session_ensure_backend_started_invokes_start_when_stopped(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    calls = _patch_subprocess_exec(
        monkeypatch,
        (b'[{"status":"stopped"}]\n', b"", 0),  # running() probe
        (b"", b"", 0),  # start
    )

    session = AppleContainerSandboxSession(state=_make_session_state())
    await session._ensure_backend_started()

    assert calls[1]["args"] == ("container", "start", "agents-test-1")


@pytest.mark.asyncio
async def test_session_ensure_backend_started_raises_on_start_failure(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerCommandError,
        AppleContainerSandboxSession,
    )

    _patch_subprocess_exec(
        monkeypatch,
        (b'[{"status":"stopped"}]\n', b"", 0),
        (b"", b"boot failed\n", 1),
    )

    session = AppleContainerSandboxSession(state=_make_session_state())
    with pytest.raises(AppleContainerCommandError, match="boot failed"):
        await session._ensure_backend_started()


@pytest.mark.asyncio
async def test_session_shutdown_backend_uses_grace_period(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    calls = _patch_subprocess_exec(monkeypatch, (b"", b"", 0))

    session = AppleContainerSandboxSession(state=_make_session_state())
    await session._shutdown_backend()

    assert calls[0]["args"] == ("container", "stop", "--time", "5", "agents-test-1")


@pytest.mark.asyncio
async def test_session_shutdown_backend_swallows_failures(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    _patch_subprocess_exec(monkeypatch, (b"", b"container gone\n", 1))

    session = AppleContainerSandboxSession(state=_make_session_state())
    # Should not raise even when the underlying CLI fails.
    await session._shutdown_backend()


@pytest.mark.asyncio
async def test_exec_internal_omits_workdir_during_bootstrap(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    calls = _patch_subprocess_exec(monkeypatch, (b"hello\n", b"", 0))

    session = AppleContainerSandboxSession(state=_make_session_state())
    # _workspace_root_ready defaults to False until `_after_start` runs.
    result = await session._exec_internal("sh", "-c", "echo hi")

    assert result.ok()
    assert result.stdout == b"hello\n"
    argv = calls[0]["args"]
    assert argv[:2] == ("container", "exec")
    assert "--workdir" not in argv
    assert argv[2] == "agents-test-1"
    assert argv[-3:] == ("sh", "-c", "echo hi")


@pytest.mark.asyncio
async def test_exec_internal_passes_workdir_after_start(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    calls = _patch_subprocess_exec(monkeypatch, (b"", b"", 0))

    session = AppleContainerSandboxSession(state=_make_session_state())
    await session._after_start()
    await session._exec_internal("ls")

    argv = calls[0]["args"]
    assert "--workdir" in argv
    workdir_value = argv[argv.index("--workdir") + 1]
    assert workdir_value == session.state.manifest.root


@pytest.mark.asyncio
async def test_exec_internal_propagates_exit_code_and_stderr(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    _patch_subprocess_exec(monkeypatch, (b"", b"boom\n", 42))

    session = AppleContainerSandboxSession(state=_make_session_state())
    result = await session._exec_internal("sh", "-c", "exit 42")

    assert not result.ok()
    assert result.exit_code == 42
    assert result.stderr == b"boom\n"


@pytest.mark.asyncio
async def test_exec_internal_raises_timeout_and_attempts_cleanup(monkeypatch) -> None:
    import asyncio as _asyncio

    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    apple_container = _apple_container_any()

    cleanup_calls: list[tuple[Any, ...]] = []
    kill_calls: list[bool] = []

    class _StuckProcess:
        returncode: int | None = None

        async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
            raise _asyncio.TimeoutError()

        def kill(self) -> None:
            kill_calls.append(True)
            self.returncode = -9

        async def wait(self) -> int:
            return -9

    class _CleanupProcess(_FakeProcess):
        pass

    async def fake_exec(*args: Any, **kwargs: Any) -> Any:
        # First call: the long-running exec we want to time out.
        if not cleanup_calls:
            cleanup_calls.append(args)
            return _StuckProcess()
        # Second call: the pkill cleanup invocation.
        cleanup_calls.append(args)
        return _CleanupProcess(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)
    # ``asyncio.wait_for`` is what raises TimeoutError; force it by making
    # the stuck process raise immediately so we don't burn real wall time.

    session = AppleContainerSandboxSession(state=_make_session_state())

    with pytest.raises(ExecTimeoutError) as excinfo:
        await session._exec_internal("sleep", "100", timeout=0.5)

    assert excinfo.value.timeout_s == 0.5
    assert kill_calls == [True]
    # Two CLI invocations: the original exec + the pkill cleanup.
    assert len(cleanup_calls) == 2
    assert cleanup_calls[1][:3] == ("container", "exec", "agents-test-1")
    pkill_argv = cleanup_calls[1]
    assert "pkill -f -- 'sleep 100'" in pkill_argv[-1]


@pytest.mark.asyncio
async def test_read_returns_stdout_as_bytesio(monkeypatch) -> None:
    import io

    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    # Stub validation so the helper-script preflight does not run.
    async def fake_validate(path, *, for_write=False):
        return Path(path)

    monkeypatch.setattr(session, "_validate_path_access", fake_validate)
    _patch_subprocess_exec(monkeypatch, (b"file contents\n", b"", 0))

    stream = await session.read(Path("/workspace/data.txt"))

    assert isinstance(stream, io.BytesIO)
    assert stream.read() == b"file contents\n"


@pytest.mark.asyncio
async def test_read_raises_workspace_read_not_found_on_nonzero_exit(monkeypatch) -> None:
    from agents.sandbox.errors import WorkspaceReadNotFoundError
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    async def fake_validate(path, *, for_write=False):
        return Path(path)

    monkeypatch.setattr(session, "_validate_path_access", fake_validate)
    _patch_subprocess_exec(monkeypatch, (b"", b"cat: no such file\n", 1))

    with pytest.raises(WorkspaceReadNotFoundError):
        await session.read(Path("/workspace/missing.txt"))


@pytest.mark.asyncio
async def test_write_pipes_payload_via_stdin(monkeypatch) -> None:
    import io

    apple_container = _apple_container_any()
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    async def fake_validate(path, *, for_write=False):
        return Path(path)

    monkeypatch.setattr(session, "_validate_path_access", fake_validate)

    captured_inputs: list[bytes | None] = []
    captured_calls: list[dict[str, Any]] = []

    class _RecordingProcess(_FakeProcess):
        async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
            captured_inputs.append(input)
            return await super().communicate(input)

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured_calls.append({"args": tuple(args), "kwargs": kwargs})
        return _RecordingProcess(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)

    payload = io.BytesIO(b"\x00\x01\x02 non-utf8 \xff\xfe")
    await session.write(Path("/workspace/sub/dir/file.bin"), payload)

    assert captured_inputs == [b"\x00\x01\x02 non-utf8 \xff\xfe"]
    argv = captured_calls[0]["args"]
    assert argv[:3] == ("container", "exec", "--interactive")
    assert "agents-test-1" in argv
    # Verify the sh wrapper creates the parent dir and pipes stdin to the target.
    assert any('mkdir -p "$(dirname "$1")" && cat > "$1"' in part for part in argv)
    assert argv[-1] == "/workspace/sub/dir/file.bin"


@pytest.mark.asyncio
async def test_write_propagates_user_via_user_flag(monkeypatch) -> None:
    import io

    apple_container = _apple_container_any()
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession
    from agents.sandbox.types import User

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    async def fake_validate(path, *, for_write=False):
        return Path(path)

    monkeypatch.setattr(session, "_validate_path_access", fake_validate)

    captured_calls: list[dict[str, Any]] = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured_calls.append({"args": tuple(args), "kwargs": kwargs})
        return _FakeProcess(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)

    await session.write(
        Path("/workspace/out.txt"),
        io.BytesIO(b"hi"),
        user=User(name="appuser"),
    )

    argv = captured_calls[0]["args"]
    user_idx = argv.index("--user")
    assert argv[user_idx + 1] == "appuser"


@pytest.mark.asyncio
async def test_write_raises_workspace_archive_write_error_on_failure(monkeypatch) -> None:
    import io

    from agents.sandbox.errors import WorkspaceArchiveWriteError
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    async def fake_validate(path, *, for_write=False):
        return Path(path)

    monkeypatch.setattr(session, "_validate_path_access", fake_validate)
    _patch_subprocess_exec(monkeypatch, (b"", b"disk full\n", 1))

    with pytest.raises(WorkspaceArchiveWriteError):
        await session.write(Path("/workspace/out.txt"), io.BytesIO(b"x"))


def _make_simple_tar(members: dict[str, bytes]) -> bytes:
    """Build a tar archive in-memory from a ``{name: bytes}`` mapping."""

    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, body in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return buf.getvalue()


@pytest.mark.asyncio
async def test_persist_workspace_emits_tar_argv_with_excludes(monkeypatch) -> None:
    import io

    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    archive_bytes = _make_simple_tar({"hello.txt": b"hi\n"})
    calls = _patch_subprocess_exec(monkeypatch, (archive_bytes, b"", 0))

    monkeypatch.setattr(
        session,
        "_persist_workspace_skip_relpaths",
        lambda: {Path("ephemeral/mount-a"), Path("cache")},
    )

    stream = await session.persist_workspace()

    assert isinstance(stream, io.BytesIO)
    assert stream.read() == archive_bytes
    argv = calls[0]["args"]
    assert argv[:2] == ("container", "exec")
    assert "tar" in argv and "-C" in argv and "-cf" in argv and "-" in argv
    # Excludes appear sorted so the argv is deterministic.
    excludes = [a for a in argv if a.startswith("--exclude=")]
    assert excludes == ["--exclude=./cache", "--exclude=./ephemeral/mount-a"]
    assert argv[-1] == "."


@pytest.mark.asyncio
async def test_persist_workspace_raises_workspace_archive_read_on_failure(monkeypatch) -> None:
    from agents.sandbox.errors import WorkspaceArchiveReadError
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    _patch_subprocess_exec(monkeypatch, (b"", b"tar: read error\n", 2))

    with pytest.raises(WorkspaceArchiveReadError):
        await session.persist_workspace()


@pytest.mark.asyncio
async def test_hydrate_workspace_pipes_archive_into_container(monkeypatch) -> None:
    import io

    apple_container = _apple_container_any()
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())

    archive_bytes = _make_simple_tar({"a.txt": b"alpha", "b.txt": b"beta"})

    captured_inputs: list[bytes | None] = []
    captured_calls: list[dict[str, Any]] = []

    class _RecordingProcess(_FakeProcess):
        async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
            captured_inputs.append(input)
            return await super().communicate(input)

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured_calls.append({"args": tuple(args), "kwargs": kwargs})
        return _RecordingProcess(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)

    await session.hydrate_workspace(io.BytesIO(archive_bytes))

    assert captured_inputs == [archive_bytes]
    argv = captured_calls[0]["args"]
    assert argv[:3] == ("container", "exec", "--interactive")
    assert any('tar -C "$1" -xf -' in part for part in argv)
    assert argv[-1] == session.state.manifest.root


@pytest.mark.asyncio
async def test_hydrate_workspace_rejects_path_traversal(monkeypatch) -> None:
    import io

    from agents.sandbox.errors import WorkspaceArchiveWriteError
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())

    # `../escape` is rejected by `validate_tarfile` so the CLI must never be
    # invoked. The fake exec asserts this by recording any call.
    calls = _patch_subprocess_exec(monkeypatch, (b"", b"", 0))
    malicious = _make_simple_tar({"../escape": b"x"})

    with pytest.raises(WorkspaceArchiveWriteError):
        await session.hydrate_workspace(io.BytesIO(malicious))
    assert calls == []


@pytest.mark.asyncio
async def test_hydrate_workspace_raises_on_malformed_tar(monkeypatch) -> None:
    import io

    from agents.sandbox.errors import WorkspaceArchiveWriteError
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    _patch_subprocess_exec(monkeypatch)

    with pytest.raises(WorkspaceArchiveWriteError):
        await session.hydrate_workspace(io.BytesIO(b"this is not a tar"))


@pytest.mark.asyncio
async def test_hydrate_workspace_propagates_cli_failure(monkeypatch) -> None:
    import io

    from agents.sandbox.errors import WorkspaceArchiveWriteError
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    _patch_subprocess_exec(monkeypatch, (b"", b"disk full\n", 1))

    archive_bytes = _make_simple_tar({"a.txt": b"alpha"})
    with pytest.raises(WorkspaceArchiveWriteError):
        await session.hydrate_workspace(io.BytesIO(archive_bytes))


@pytest.mark.asyncio
async def test_client_create_publishes_exposed_ports(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),
        (b"", b"", 0),
        (b"", b"", 0),
    )

    options = AppleContainerSandboxClientOptions(
        image="python:3.12-slim",
        exposed_ports=(8000, 9090),
    )
    session = await AppleContainerSandboxClient().create(options=options)

    create_argv = calls[1]["args"]
    publish_flags = [
        (create_argv[i], create_argv[i + 1])
        for i in range(len(create_argv) - 1)
        if create_argv[i] == "--publish"
    ]
    assert publish_flags == [
        ("--publish", "127.0.0.1:8000:8000/tcp"),
        ("--publish", "127.0.0.1:9090:9090/tcp"),
    ]
    assert session._inner.state.exposed_ports == (8000, 9090)


@pytest.mark.asyncio
async def test_resolve_exposed_port_returns_loopback_endpoint() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession
    from agents.sandbox.types import ExposedPortEndpoint

    session = AppleContainerSandboxSession(
        state=_make_session_state(exposed_ports=(8080,)),
    )
    endpoint = await session.resolve_exposed_port(8080)

    assert endpoint == ExposedPortEndpoint(host="127.0.0.1", port=8080, tls=False)


@pytest.mark.asyncio
async def test_resolve_exposed_port_raises_for_unconfigured_port() -> None:
    from agents.sandbox.errors import ExposedPortUnavailableError
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(
        state=_make_session_state(exposed_ports=(8080,)),
    )

    with pytest.raises(ExposedPortUnavailableError):
        await session.resolve_exposed_port(9999)


def _manifest_with_s3_files_mount() -> Any:
    """Build a manifest that needs CAP_SYS_ADMIN but not /dev/fuse."""

    from agents.sandbox import Manifest
    from agents.sandbox.entries.mounts import (
        InContainerMountStrategy,
        S3FilesMountPattern,
    )
    from agents.sandbox.entries.mounts.providers.s3_files import S3FilesMount

    mount = S3FilesMount(
        file_system_id="fs-12345",
        mount_strategy=InContainerMountStrategy(pattern=S3FilesMountPattern()),
    )
    return Manifest(entries={Path("data"): mount})


def _manifest_with_fuse_mount() -> Any:
    """Build a manifest that requires /dev/fuse access."""

    from agents.sandbox import Manifest
    from agents.sandbox.entries.mounts import (
        FuseMountPattern,
        InContainerMountStrategy,
    )
    from agents.sandbox.entries.mounts.providers.azure_blob import AzureBlobMount

    mount = AzureBlobMount(
        account="acct",
        container="ctr",
        mount_strategy=InContainerMountStrategy(pattern=FuseMountPattern()),
    )
    return Manifest(entries={Path("data"): mount})


@pytest.mark.asyncio
async def test_client_create_adds_sys_admin_for_nfs_style_mounts(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),
        (b"", b"", 0),
        (b"", b"", 0),
    )

    options = AppleContainerSandboxClientOptions(image="python:3.12-slim")
    manifest = _manifest_with_s3_files_mount()

    await AppleContainerSandboxClient().create(options=options, manifest=manifest)

    create_argv = calls[1]["args"]
    assert "--cap-add" in create_argv
    assert create_argv[create_argv.index("--cap-add") + 1] == "SYS_ADMIN"


@pytest.mark.asyncio
async def test_client_create_rejects_fuse_mounts_with_mount_config_error(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(monkeypatch, (b"running\n", b"", 0))

    options = AppleContainerSandboxClientOptions(image="python:3.12-slim")
    manifest = _manifest_with_fuse_mount()

    with pytest.raises(MountConfigError, match="/dev/fuse"):
        await AppleContainerSandboxClient().create(options=options, manifest=manifest)

    # The preflight ran but `container create` was never invoked.
    assert [c["args"][1] for c in calls if len(c["args"]) >= 2] == ["system"]


@pytest.mark.asyncio
async def test_client_create_omits_sys_admin_when_manifest_has_no_mounts(
    monkeypatch,
) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    calls = _patch_subprocess_exec(
        monkeypatch,
        (b"running\n", b"", 0),
        (b"", b"", 0),
        (b"", b"", 0),
    )

    await AppleContainerSandboxClient().create(
        options=AppleContainerSandboxClientOptions(image="python:3.12-slim")
    )

    create_argv = calls[1]["args"]
    assert "--cap-add" not in create_argv


class _FakePtyProcess:
    """Stand-in for ``asyncio.subprocess.Process`` in PTY tests.

    Stdout / stderr default to ``None`` so ``_pump_process_stream`` returns
    immediately; ``wait()`` resolves to the configured returncode so
    ``_watch_process_exit`` exits the pump-and-collect loop without blocking.
    """

    def __init__(self, *, returncode: int = 0, pid: int = 12345) -> None:
        self.returncode = returncode
        self.pid = pid
        self.stdout: Any = None
        self.stderr: Any = None
        self.killed = False

    async def wait(self) -> int:
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def _patch_pty_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], _FakePtyProcess]:
    apple_container = _apple_container_any()
    fake = _FakePtyProcess()
    captured: list[dict[str, Any]] = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakePtyProcess:
        captured.append({"args": tuple(args), "kwargs": kwargs})
        return fake

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)
    return captured, fake


def test_supports_pty_returns_true() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    assert session.supports_pty() is True


@pytest.mark.asyncio
async def test_pty_exec_start_tty_false_uses_pipes(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    calls, _ = _patch_pty_subprocess(monkeypatch)
    update = await session.pty_exec_start("echo", "hi", shell=False, tty=False)

    argv = calls[0]["args"]
    assert argv[:2] == ("container", "exec")
    assert "-i" in argv
    assert "-t" not in argv
    assert "--workdir" in argv
    workdir_idx = argv.index("--workdir")
    assert argv[workdir_idx + 1] == session.state.manifest.root
    assert argv[-3:] == ("agents-test-1", "echo", "hi")
    # tty=False uses pipes for stdout/stderr.
    kwargs = calls[0]["kwargs"]
    import asyncio as _asyncio

    assert kwargs["stdout"] is _asyncio.subprocess.PIPE
    assert kwargs["stderr"] is _asyncio.subprocess.PIPE
    # The fake process exits with returncode 0 immediately, so the entry
    # is reaped and process_id flips to None on the returned update.
    assert update.process_id is None
    assert update.exit_code == 0


@pytest.mark.asyncio
async def test_pty_exec_start_tty_true_passes_t_flag_and_opens_pty(monkeypatch) -> None:
    apple_container = _apple_container_any()
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    session._workspace_root_ready = True

    # Use a real pipe so reads-from-primary return EOF cleanly; the pump
    # task hits EBADF / b"" and exits without hanging the test.
    primary_fd, secondary_fd = os.pipe()
    monkeypatch.setattr(apple_container.os, "openpty", lambda: (primary_fd, secondary_fd))
    calls, _ = _patch_pty_subprocess(monkeypatch)
    # The session code closes secondary_fd after spawn; mocking
    # `os.read(primary_fd, ...)` to return b"" lets the pump loop exit
    # without a real subprocess writing to the secondary side.
    monkeypatch.setattr(apple_container.os, "read", lambda fd, size: b"")

    await session.pty_exec_start("echo", "hi", shell=False, tty=True)

    argv = calls[0]["args"]
    assert "-t" in argv
    kwargs = calls[0]["kwargs"]
    # tty=True uses the PTY slave as stdin/stdout/stderr.
    assert kwargs["stdin"] == secondary_fd
    assert kwargs["stdout"] == secondary_fd
    assert kwargs["stderr"] == secondary_fd
    # And `preexec_fn` is supplied so the child claims the controlling TTY.
    assert callable(kwargs["preexec_fn"])


@pytest.mark.asyncio
async def test_pty_write_stdin_raises_when_entry_is_not_tty(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())

    _patch_pty_subprocess(monkeypatch)
    update = await session.pty_exec_start("sh", "-c", "true", shell=False, tty=False)
    # tty=False path returns process_id=None after immediate exit; pre-stage an
    # entry directly so we can verify the stdin guard.
    from agents.sandbox.sandboxes.apple_container import _ApplePtyProcessEntry

    fake_entry = _ApplePtyProcessEntry(
        process=_FakePtyProcess(returncode=None),  # type: ignore[arg-type]
        tty=False,
        command_argv=("sh", "-c", "true"),
    )
    session._pty_processes[42] = fake_entry
    session._reserved_pty_process_ids.add(42)

    with pytest.raises(RuntimeError, match="stdin is not available"):
        await session.pty_write_stdin(session_id=42, chars="hello")

    assert update is not None  # silence unused-variable lint


@pytest.mark.asyncio
async def test_pty_terminate_all_on_empty_state_is_noop() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    session = AppleContainerSandboxSession(state=_make_session_state())
    # Should not raise.
    await session.pty_terminate_all()


@pytest.mark.asyncio
async def test_terminate_pty_entry_runs_pkill_against_in_container_argv(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxSession,
        _ApplePtyProcessEntry,
    )

    session = AppleContainerSandboxSession(state=_make_session_state())

    pkill_calls: list[list[str]] = []

    async def fake_kill(cmd_strs: list[str]) -> None:
        pkill_calls.append(cmd_strs)

    monkeypatch.setattr(session, "_kill_in_container_command", fake_kill)

    fake = _FakePtyProcess(returncode=None)  # still "running"
    entry = _ApplePtyProcessEntry(
        process=fake,  # type: ignore[arg-type]
        tty=False,
        command_argv=("sleep", "100"),
    )

    await session._terminate_pty_entry(entry)

    assert pkill_calls == [["sleep", "100"]]
    assert fake.killed is True


@pytest.mark.asyncio
async def test_runtime_helpers_includes_resolve_workspace_path() -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession
    from agents.sandbox.session.runtime_helpers import RESOLVE_WORKSPACE_PATH_HELPER

    session = AppleContainerSandboxSession(state=_make_session_state())
    helpers = session._runtime_helpers()

    assert RESOLVE_WORKSPACE_PATH_HELPER in helpers
    assert session._current_runtime_helper_cache_key() == "agents-test-1"


@pytest.mark.asyncio
async def test_exec_internal_wraps_oserror_as_transport_error(monkeypatch) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    apple_container = _apple_container_any()

    async def fake_exec(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("container binary vanished")

    monkeypatch.setattr(apple_container.asyncio, "create_subprocess_exec", fake_exec)

    session = AppleContainerSandboxSession(state=_make_session_state())
    with pytest.raises(ExecTransportError):
        await session._exec_internal("ls")
