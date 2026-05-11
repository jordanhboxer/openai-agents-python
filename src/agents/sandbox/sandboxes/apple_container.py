import platform
import sys

# Apple's `container` CLI requires macOS 26+ on Apple Silicon. The project README
# (github.com/apple/container) states: "We do not support older versions of macOS
# and the `container` maintainers typically will not address issues that cannot be
# reproduced on macOS 26." Gate at import so callers get a clear error on first touch.
if sys.platform != "darwin":  # pragma: no cover
    raise ImportError(
        "AppleContainerSandbox is only supported on macOS (Apple Silicon). "
        "Use DockerSandboxClient, UnixLocalSandboxClient, or another sandbox backend."
    )

if (
    (_mac_ver := platform.mac_ver()[0])
    and (_major := _mac_ver.split(".", 1)[0]).isdigit()
    and int(_major) < 26
):  # pragma: no cover
    raise ImportError(
        f"AppleContainerSandbox requires macOS 26 or newer (detected macOS {_mac_ver}). "
        "Apple's `container` CLI does not support older releases. "
        "See https://github.com/apple/container for install instructions."
    )

import asyncio
import io
import shutil
from pathlib import Path
from typing import Literal

from ..manifest import Manifest
from ..session import SandboxSession, SandboxSessionState
from ..session.base_sandbox_session import BaseSandboxSession
from ..session.sandbox_client import BaseSandboxClient, BaseSandboxClientOptions
from ..snapshot import SnapshotBase, SnapshotSpec
from ..types import ExecResult, User


def _apple_container_install_hint() -> str:
    return (
        "Install Apple's `container` CLI from https://github.com/apple/container/releases "
        "or via Homebrew (`brew install container`), then run `container system start` "
        "once to initialize the helper service."
    )


class AppleContainerCliNotFoundError(RuntimeError):
    """Raised when Apple's ``container`` CLI is not available on PATH at runtime."""


class AppleContainerSystemNotRunningError(RuntimeError):
    """Raised when Apple's ``container`` helper service is not running."""


def _resolve_apple_container_cli(cli: str = "container") -> str:
    """Return the absolute path to *cli*, raising a clear error if it is missing."""

    resolved = shutil.which(cli)
    if resolved is None:
        raise AppleContainerCliNotFoundError(
            f"`{cli}` executable not found on PATH. {_apple_container_install_hint()}"
        )
    return resolved


async def _run_container_cli(
    cli: str,
    *args: str,
    input: bytes | None = None,
) -> ExecResult:
    """Invoke Apple's ``container`` CLI and capture its output.

    Returns an :class:`ExecResult`; non-zero exit codes are surfaced via ``ok()``
    rather than raised so callers can branch on the specific failure mode (for
    example treating ``stop`` on an already-stopped container as benign).
    """

    proc = await asyncio.create_subprocess_exec(
        cli,
        *args,
        stdin=asyncio.subprocess.PIPE if input is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate(input)
    return ExecResult(
        stdout=stdout or b"",
        stderr=stderr or b"",
        exit_code=proc.returncode if proc.returncode is not None else 0,
    )


async def _assert_container_system_running(cli: str = "container") -> None:
    """Ensure the ``container`` helper service is ready before invoking it.

    Verifies the CLI is on PATH, then runs ``<cli> system status``. Raises
    :class:`AppleContainerSystemNotRunningError` with the start instruction if
    the helper service is not up.
    """

    resolved = _resolve_apple_container_cli(cli)
    result = await _run_container_cli(resolved, "system", "status")
    if not result.ok():
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        suffix = f" Detail: {detail}" if detail else ""
        raise AppleContainerSystemNotRunningError(
            f"`{cli} system status` reported the helper service is not running. "
            f"Run `{cli} system start` once before creating sandbox sessions.{suffix}"
        )


class AppleContainerSandboxSessionState(SandboxSessionState):
    """Persisted state for an Apple ``container`` CLI sandbox session."""

    type: Literal["apple_container"] = "apple_container"
    image: str
    container_id: str
    cli: str = "container"


class AppleContainerSandboxClientOptions(BaseSandboxClientOptions):
    """User-facing options for :class:`AppleContainerSandboxClient`."""

    type: Literal["apple_container"] = "apple_container"
    image: str
    exposed_ports: tuple[int, ...] = ()
    cpus: int | None = None
    memory: str | None = None
    cli: str = "container"
    rosetta: bool = False
    platform: str | None = None

    def __init__(
        self,
        image: str,
        exposed_ports: tuple[int, ...] = (),
        *,
        type: Literal["apple_container"] = "apple_container",
        cpus: int | None = None,
        memory: str | None = None,
        cli: str = "container",
        rosetta: bool = False,
        platform: str | None = None,
    ) -> None:
        super().__init__(
            type=type,
            image=image,
            exposed_ports=exposed_ports,
            cpus=cpus,
            memory=memory,
            cli=cli,
            rosetta=rosetta,
            platform=platform,
        )


_NOT_IMPLEMENTED_MESSAGE = (
    "AppleContainerSandbox is being built up incrementally; this capability is not wired in yet."
)


class AppleContainerSandboxSession(BaseSandboxSession):
    """Sandbox session backed by Apple's ``container`` CLI.

    This scaffold registers the backend type so :class:`SandboxSessionState`
    serialization round-trips work. Lifecycle, execution, file I/O, workspace
    persistence, exposed ports, mounts, and PTY support are wired in later commits.
    """

    state: AppleContainerSandboxSessionState

    def __init__(self, *, state: AppleContainerSandboxSessionState) -> None:
        self.state = state

    async def _run_host(self, *args: str, input: bytes | None = None) -> ExecResult:
        """Run ``container`` on the host, scoped to this session's configured binary."""

        return await _run_container_cli(self.state.cli, *args, input=input)

    async def _exec_internal(
        self,
        *command: str | Path,
        timeout: float | None = None,
    ) -> ExecResult:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def read(self, path: Path, *, user: str | User | None = None) -> io.IOBase:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def write(
        self,
        path: Path,
        data: io.IOBase,
        *,
        user: str | User | None = None,
    ) -> None:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def running(self) -> bool:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def persist_workspace(self) -> io.IOBase:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


class AppleContainerSandboxClient(BaseSandboxClient[AppleContainerSandboxClientOptions]):
    """Sandbox client that provisions sessions via Apple's ``container`` CLI."""

    backend_id = "apple_container"
    supports_default_options = False

    async def create(
        self,
        *,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        manifest: Manifest | None = None,
        options: AppleContainerSandboxClientOptions,
    ) -> SandboxSession:
        # Surface install and service-startup issues before later commits provision
        # containers for real, so users get the actionable error early.
        await _assert_container_system_running(options.cli)
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def delete(self, session: SandboxSession) -> SandboxSession:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def resume(self, state: SandboxSessionState) -> SandboxSession:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return AppleContainerSandboxSessionState.model_validate(payload)
