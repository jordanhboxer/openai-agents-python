"""Live end-to-end tests for the Apple-`container` sandbox backend.

These tests drive the real `container` CLI on macOS 26+. They are opt-in
because they pull an image on first run, take a few seconds per test, and
require Apple's helper service to be running.

To run locally::

    AGENTS_APPLE_CONTAINER_LIVE_TESTS=1 uv run pytest \
        tests/sandbox/integration_tests/test_apple_container_live.py

CI does not set the environment variable, so these tests are skipped there.
The unit tests in `tests/sandbox/test_apple_container.py` cover the same
surface against monkeypatched subprocesses.
"""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import socket
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from agents.sandbox.session import SandboxSession

_LIVE_TESTS_ENV = "AGENTS_APPLE_CONTAINER_LIVE_TESTS"
_SMALL_IMAGE = "alpine:latest"

pytestmark = [
    pytest.mark.skipif(
        sys.platform != "darwin",
        reason="Apple container sandbox is only available on macOS.",
    ),
    pytest.mark.skipif(
        shutil.which("container") is None,
        reason="`container` CLI not on PATH; install from https://github.com/apple/container",
    ),
    pytest.mark.skipif(
        os.environ.get(_LIVE_TESTS_ENV) != "1",
        reason=(
            f"Set {_LIVE_TESTS_ENV}=1 to run live Apple-container tests "
            "(they pull an image and take several seconds)."
        ),
    ),
]


@pytest.fixture
async def live_session() -> AsyncIterator[SandboxSession]:
    """Provision a real Apple-container session and tear it down afterward.

    The session is entered via ``async with`` so the full lifecycle —
    workspace root apply, runtime-helper install, snapshot bookkeeping —
    runs end-to-end. Cleanup happens in the ``finally`` so a mid-test
    assertion failure does not strand a container.
    """

    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    client = AppleContainerSandboxClient()
    sandbox = await client.create(
        options=AppleContainerSandboxClientOptions(image=_SMALL_IMAGE),
    )
    try:
        async with sandbox:
            yield sandbox
    finally:
        await client.delete(sandbox)


@pytest.mark.asyncio
async def test_live_lifecycle_running_after_create(live_session: SandboxSession) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    inner = live_session._inner
    assert isinstance(inner, AppleContainerSandboxSession)
    assert await inner.running() is True


@pytest.mark.asyncio
async def test_live_exec_stdout_and_exit_code(live_session: SandboxSession) -> None:
    result = await live_session.exec("echo", "hello world", shell=False)
    assert result.exit_code == 0
    assert result.stdout == b"hello world\n"

    failure = await live_session.exec("sh", "-c", "exit 7", shell=False)
    assert failure.exit_code == 7


@pytest.mark.asyncio
async def test_live_exec_stderr_capture(live_session: SandboxSession) -> None:
    result = await live_session.exec("sh", "-c", "echo oops 1>&2", shell=False)
    assert result.exit_code == 0
    assert result.stdout == b""
    assert b"oops" in result.stderr


@pytest.mark.asyncio
async def test_live_file_io_round_trips_non_utf8_payload(
    live_session: SandboxSession,
) -> None:
    body = b"\x00\x01\x02 non-utf8 \xff\xfe\nand a second line\n"
    target = Path("/workspace/nested/dir/file.bin")

    await live_session.write(target, io.BytesIO(body))

    stream = await live_session.read(target)
    assert stream.read() == body


@pytest.mark.asyncio
async def test_live_read_missing_file_raises_workspace_read_not_found(
    live_session: SandboxSession,
) -> None:
    from agents.sandbox.errors import WorkspaceReadNotFoundError

    with pytest.raises(WorkspaceReadNotFoundError):
        await live_session.read(Path("/workspace/does-not-exist"))


@pytest.mark.asyncio
async def test_live_persist_and_hydrate_round_trip() -> None:
    """Verify a persist/hydrate round-trip across two real sessions.

    Uses its own pair of sessions because the fixture only owns one.
    """

    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    client = AppleContainerSandboxClient()
    options = AppleContainerSandboxClientOptions(image=_SMALL_IMAGE)

    files = {
        Path("/workspace/file_a.txt"): b"alpha\n",
        Path("/workspace/sub/file_b.bin"): b"\x00\x01\x02 binary \xff\xfe",
    }

    src = await client.create(options=options)
    dst = await client.create(options=options)
    try:
        async with src, dst:
            for path, body in files.items():
                await src.write(path, io.BytesIO(body))

            archive = await src.persist_workspace()
            archive_bytes = archive.read()
            assert len(archive_bytes) > 0
            await dst.hydrate_workspace(io.BytesIO(archive_bytes))

            for path, expected in files.items():
                stream = await dst.read(path)
                assert stream.read() == expected
    finally:
        await client.delete(src)
        await client.delete(dst)


@pytest.mark.asyncio
async def test_live_exposed_ports_bridge_to_loopback() -> None:
    """Publish a port and confirm host -> container TCP works."""

    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
        AppleContainerSandboxSession,
    )
    from agents.sandbox.types import ExposedPortEndpoint

    # A high port that's unlikely to clash with anything else on the host.
    port = 18765
    client = AppleContainerSandboxClient()
    sandbox = await client.create(
        options=AppleContainerSandboxClientOptions(
            image=_SMALL_IMAGE, exposed_ports=(port,)
        ),
    )
    try:
        async with sandbox:
            inner = sandbox._inner
            assert isinstance(inner, AppleContainerSandboxSession)

            endpoint = await inner.resolve_exposed_port(port)
            assert endpoint == ExposedPortEndpoint(
                host="127.0.0.1", port=port, tls=False
            )

            # Start a listener in the container so the host-side connect has
            # something to accept it. `--detach` returns immediately while
            # `nc -l -p <port>` keeps listening in the background.
            detach = await inner._run_host(
                "exec",
                "--detach",
                inner.state.container_id,
                "nc",
                "-l",
                "-p",
                str(port),
            )
            assert detach.ok(), f"nc launch failed: {detach.stderr!r}"
            # Give nc a moment to bind.
            await asyncio.sleep(0.5)

            loop = asyncio.get_running_loop()
            sock = await loop.run_in_executor(
                None,
                lambda: socket.create_connection(("127.0.0.1", port), timeout=3.0),
            )
            sock.close()
    finally:
        await client.delete(sandbox)


@pytest.mark.asyncio
async def test_live_pty_non_tty_captures_output(live_session: SandboxSession) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    inner = live_session._inner
    assert isinstance(inner, AppleContainerSandboxSession)
    assert inner.supports_pty() is True

    update = await inner.pty_exec_start(
        "echo", "live pty hello", shell=False, tty=False, yield_time_s=2.0
    )
    text = update.output.decode("utf-8", errors="replace")
    assert "live pty hello" in text
    assert update.exit_code == 0


@pytest.mark.asyncio
async def test_live_pty_tty_round_trips_through_cat(live_session: SandboxSession) -> None:
    from agents.sandbox.sandboxes.apple_container import AppleContainerSandboxSession

    inner = live_session._inner
    assert isinstance(inner, AppleContainerSandboxSession)

    # `cat` echoes stdin to stdout, so the PTY round-trip is easy to verify
    # without depending on shell-specific terminal handling.
    started = await inner.pty_exec_start("cat", shell=False, tty=True, yield_time_s=0.5)
    assert started.process_id is not None

    try:
        echoed = await inner.pty_write_stdin(
            session_id=started.process_id, chars="hello\n", yield_time_s=1.0
        )
        text = echoed.output.decode("utf-8", errors="replace")
        assert "hello" in text
    finally:
        await inner.pty_terminate_all()


@pytest.mark.asyncio
async def test_live_fuse_manifest_is_rejected_before_create() -> None:
    """FUSE-style mounts are not supportable; the error must fire before CLI exec."""

    from agents.sandbox.entries.mounts import (
        FuseMountPattern,
        InContainerMountStrategy,
    )
    from agents.sandbox.entries.mounts.providers.azure_blob import AzureBlobMount
    from agents.sandbox.errors import MountConfigError
    from agents.sandbox.manifest import Manifest
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    manifest = Manifest(
        entries={
            Path("data"): AzureBlobMount(
                account="acct",
                container="ctr",
                mount_strategy=InContainerMountStrategy(pattern=FuseMountPattern()),
            )
        }
    )

    client = AppleContainerSandboxClient()
    with pytest.raises(MountConfigError, match="/dev/fuse"):
        await client.create(
            manifest=manifest,
            options=AppleContainerSandboxClientOptions(image=_SMALL_IMAGE),
        )
