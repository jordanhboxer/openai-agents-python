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


def _resolve_apple_container_cli(cli: str = "container") -> str:
    """Return the absolute path to *cli*, raising a clear error if it is missing."""

    resolved = shutil.which(cli)
    if resolved is None:
        raise AppleContainerCliNotFoundError(
            f"`{cli}` executable not found on PATH. {_apple_container_install_hint()}"
        )
    return resolved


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
        # Surface install issues before later commits invoke the CLI for real.
        _resolve_apple_container_cli(options.cli)
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def delete(self, session: SandboxSession) -> SandboxSession:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    async def resume(self, state: SandboxSessionState) -> SandboxSession:
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return AppleContainerSandboxSessionState.model_validate(payload)
