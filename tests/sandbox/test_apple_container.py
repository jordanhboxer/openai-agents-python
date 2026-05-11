from __future__ import annotations

import sys
from typing import Any, cast

import pytest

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
async def test_client_create_falls_through_to_not_implemented_when_preflight_passes(
    monkeypatch,
) -> None:
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    _patch_cli_present(monkeypatch)
    _patch_subprocess_exec(monkeypatch, (b"running\n", b"", 0))

    client = AppleContainerSandboxClient()
    options = AppleContainerSandboxClientOptions(image="python:3.12-slim")

    with pytest.raises(NotImplementedError, match="being built up incrementally"):
        await client.create(options=options)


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
