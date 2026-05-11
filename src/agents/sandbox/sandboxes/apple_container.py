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
import json
import shlex
import shutil
import tarfile
import uuid
from pathlib import Path
from typing import Any, Literal

from ..entries import Mount
from ..entries.mounts import (
    FuseMountPattern,
    InContainerMountStrategy,
    MountpointMountPattern,
    RcloneMountPattern,
    S3FilesMountPattern,
)
from ..errors import (
    ExecTimeoutError,
    ExecTransportError,
    MountConfigError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
)
from ..manifest import Manifest
from ..session import SandboxSession, SandboxSessionState
from ..session.base_sandbox_session import BaseSandboxSession
from ..session.runtime_helpers import RESOLVE_WORKSPACE_PATH_HELPER, RuntimeHelperScript
from ..session.sandbox_client import BaseSandboxClient, BaseSandboxClientOptions
from ..session.workspace_payloads import coerce_write_payload
from ..snapshot import SnapshotBase, SnapshotSpec, resolve_snapshot
from ..types import ExecResult, ExposedPortEndpoint, User
from ..util.tar_utils import UnsafeTarMemberError, validate_tarfile
from ..workspace_paths import posix_path_for_error, sandbox_path_str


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


class AppleContainerCommandError(RuntimeError):
    """Raised when a lifecycle subcommand (create/start/stop/delete) returns non-zero.

    The CLI's stderr is forwarded verbatim so the user sees the underlying reason
    (image fetch failures, invalid resource flags, permission issues, etc.).
    """

    def __init__(self, *, command: tuple[str, ...], result: ExecResult) -> None:
        self.command = command
        self.result = result
        stderr_text = result.stderr.decode("utf-8", errors="replace").strip()
        stdout_text = result.stdout.decode("utf-8", errors="replace").strip()
        detail = stderr_text or stdout_text or f"exit code {result.exit_code}"
        super().__init__(f"`container {' '.join(command)}` failed: {detail}")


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


def _coerce_exec_user(user: str | User | None) -> str | None:
    """Coerce ``user`` to the string form ``container exec --user`` expects."""

    if user is None:
        return None
    if isinstance(user, User):
        return user.name
    return user


# A trivial blocking command that keeps the container alive so we can
# `container exec` into it for the lifetime of the session. Mirrors the Docker
# backend's `entrypoint=["tail"], command=["-f", "/dev/null"]` and works on
# both GNU coreutils and BusyBox-derived images (e.g. Alpine).
_IDLE_INIT_COMMAND: tuple[str, ...] = ("tail", "-f", "/dev/null")

_CONTAINER_NAME_PREFIX = "agents-sandbox"


def _container_name_for_session(session_id: uuid.UUID) -> str:
    """Return a deterministic, CLI-valid container ID for *session_id*.

    Apple's ``container create`` validates the name; ``[A-Za-z0-9_-]+`` is safe.
    """

    return f"{_CONTAINER_NAME_PREFIX}-{session_id.hex}"


def _manifest_requires_fuse(manifest: Manifest | None) -> bool:
    """Return True when the manifest contains a mount pattern that needs ``/dev/fuse``.

    Apple's ``container`` CLI does not expose ``--device``, so we cannot grant
    the container access to ``/dev/fuse``. Detecting this early lets us reject
    with a clear error instead of failing inside the in-container mount call.
    """

    if manifest is None:
        return False
    for _path, artifact in manifest.iter_entries():
        if not isinstance(artifact, Mount):
            continue
        strategy = artifact.mount_strategy
        if not isinstance(strategy, InContainerMountStrategy):
            continue
        if isinstance(strategy.pattern, FuseMountPattern | MountpointMountPattern):
            return True
        if isinstance(strategy.pattern, RcloneMountPattern) and strategy.pattern.mode == "fuse":
            return True
    return False


def _manifest_requires_sys_admin(manifest: Manifest | None) -> bool:
    """Return True when the manifest needs ``CAP_SYS_ADMIN`` for non-FUSE mounts.

    Mirrors Docker's `_manifest_requires_sys_admin`: NFS and EFS-style mounts
    invoke kernel mount syscalls that require the capability even though they
    don't need ``/dev/fuse``.
    """

    if manifest is None:
        return False
    for _path, artifact in manifest.iter_entries():
        if not isinstance(artifact, Mount):
            continue
        strategy = artifact.mount_strategy
        if isinstance(strategy, InContainerMountStrategy):
            if isinstance(strategy.pattern, RcloneMountPattern) and strategy.pattern.mode == "nfs":
                return True
            if isinstance(strategy.pattern, S3FilesMountPattern):
                return True
    return False


def _build_create_argv(
    *,
    container_id: str,
    options: "AppleContainerSandboxClientOptions",
    manifest: Manifest | None = None,
) -> tuple[str, ...]:
    """Assemble the ``container create`` argv for an :class:`AppleContainerSandboxClientOptions`.

    Resource and platform flags are appended only when set so the CLI uses its
    own defaults otherwise. The image and init-process arguments are positional
    and must come last per ``container create`` syntax.

    Raises :class:`MountConfigError` when the manifest contains a mount pattern
    that this backend cannot honor (currently anything that requires
    ``/dev/fuse``, since Apple's CLI has no ``--device`` flag).
    """

    if _manifest_requires_fuse(manifest):
        raise MountConfigError(
            message=(
                "AppleContainerSandbox cannot expose /dev/fuse to the container "
                "(Apple's `container` CLI has no --device flag). FUSE-style mount "
                "patterns are not supported on this backend; use a non-FUSE "
                "Rclone mode, an NFS pattern, or run the sandbox on Docker."
            ),
            context={"backend": "apple_container"},
        )

    argv: list[str] = ["create", "--name", container_id, "--init"]
    if options.cpus is not None:
        argv.extend(["--cpus", str(options.cpus)])
    if options.memory is not None:
        argv.extend(["--memory", options.memory])
    if options.rosetta:
        argv.append("--rosetta")
    if options.platform is not None:
        argv.extend(["--platform", options.platform])
    # Bind each exposed port to the loopback interface so the host can reach it
    # without exposing the container externally. The container-side and host-
    # side ports are kept identical so `_resolve_exposed_port` can return a
    # deterministic endpoint without re-parsing CLI output.
    for port in options.exposed_ports:
        argv.extend(["--publish", f"127.0.0.1:{port}:{port}/tcp"])
    # NFS / EFS-style in-container mounts need CAP_SYS_ADMIN for their mount
    # syscalls; Apple's CLI doesn't take an apparmor flag (no equivalent of
    # `security_opt=["apparmor:unconfined"]`), so a single --cap-add is enough.
    if _manifest_requires_sys_admin(manifest):
        argv.extend(["--cap-add", "SYS_ADMIN"])
    argv.append(options.image)
    argv.extend(_IDLE_INIT_COMMAND)
    return tuple(argv)


async def _container_inspect(cli: str, container_id: str) -> list[dict[str, Any]] | None:
    """Return ``container inspect`` output as a list, or ``None`` when missing.

    Apple's ``container inspect`` filters its in-memory list by ID and prints a
    JSON array (empty if no match). A non-zero exit, malformed JSON, or empty
    array all map to ``None`` so callers can use a single "does it exist?" check.
    """

    result = await _run_container_cli(cli, "inspect", container_id)
    if not result.ok():
        return None
    try:
        payload = json.loads(result.stdout.decode("utf-8", errors="replace") or "null")
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, list) or not payload:
        return None
    return [entry for entry in payload if isinstance(entry, dict)]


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


class AppleContainerSandboxSession(BaseSandboxSession):
    """Sandbox session backed by Apple's ``container`` CLI.

    Lifecycle (``create``/``start``/``stop``/``delete``/``inspect``) and
    command execution (``container exec``) are wired up; file I/O, workspace
    persistence, exposed ports, mounts, and PTY support are wired in later commits.
    """

    state: AppleContainerSandboxSessionState
    _resume_workspace_probe_pending: bool
    _workspace_root_ready: bool

    def __init__(self, *, state: AppleContainerSandboxSessionState) -> None:
        self.state = state
        self._resume_workspace_probe_pending = False
        # Mirrors `DockerSandboxSession._workspace_root_ready`: bootstrap exec
        # calls run before the workspace root exists, so we omit `--workdir`
        # until `_after_start` flips this to True.
        self._workspace_root_ready = state.workspace_root_ready

    async def _run_host(self, *args: str, input: bytes | None = None) -> ExecResult:
        """Run ``container`` on the host, scoped to this session's configured binary."""

        return await _run_container_cli(self.state.cli, *args, input=input)

    async def _ensure_backend_started(self) -> None:
        # Skip the start call when the container is already running so resume()
        # paths and double-starts stay idempotent.
        if await self.running():
            return
        result = await self._run_host("start", self.state.container_id)
        if not result.ok():
            raise AppleContainerCommandError(
                command=("start", self.state.container_id),
                result=result,
            )

    async def _shutdown_backend(self) -> None:
        # Best-effort: a missing or already-stopped container should not block
        # shutdown. The 5s grace mirrors Apple's CLI default and Docker's.
        try:
            await self._run_host("stop", "--time", "5", self.state.container_id)
        except Exception:
            pass

    async def running(self) -> bool:
        entries = await _container_inspect(self.state.cli, self.state.container_id)
        if entries is None:
            return False
        status = entries[0].get("status")
        return status == "running"

    async def _after_start(self) -> None:
        self._workspace_root_ready = True
        self._resume_workspace_probe_pending = False

    def _mark_workspace_root_ready_from_probe(self) -> None:
        super()._mark_workspace_root_ready_from_probe()
        self._workspace_root_ready = True

    async def _resolve_exposed_port(self, port: int) -> ExposedPortEndpoint:
        # `create()` binds each port to `127.0.0.1:<port>:<port>/tcp`, so the
        # mapping is deterministic and there is no published-port table to
        # parse. The base session enforces "is this port configured?" before
        # calling this method, so we never reach here for an unknown port.
        return ExposedPortEndpoint(host="127.0.0.1", port=port, tls=False)

    def _runtime_helpers(self) -> tuple[RuntimeHelperScript, ...]:
        return (RESOLVE_WORKSPACE_PATH_HELPER,)

    def _current_runtime_helper_cache_key(self) -> object | None:
        return self.state.container_id

    async def _validate_path_access(
        self, path: Path | str, *, for_write: bool = False
    ) -> Path:
        return await self._validate_remote_path_access(path, for_write=for_write)

    async def _exec_internal(
        self,
        *command: str | Path,
        timeout: float | None = None,
    ) -> ExecResult:
        cmd_strs = [str(c) for c in command]
        argv: list[str] = ["exec"]
        if self._workspace_root_ready:
            argv.extend(["--workdir", self.state.manifest.root])
        argv.append(self.state.container_id)
        argv.extend(cmd_strs)

        try:
            proc = await asyncio.create_subprocess_exec(
                self.state.cli,
                *argv,
                stdin=None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as e:
            raise ExecTransportError(command=command, cause=e) from e

        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError as e:
            # Reap the host CLI process before raising so we don't leak it,
            # then best-effort kill any in-container child the CLI spawned.
            await self._terminate_exec_process(proc)
            await self._kill_in_container_command(cmd_strs)
            raise ExecTimeoutError(command=command, timeout_s=timeout, cause=e) from e

        return ExecResult(
            stdout=stdout or b"",
            stderr=stderr or b"",
            exit_code=proc.returncode if proc.returncode is not None else 0,
        )

    @staticmethod
    async def _terminate_exec_process(proc: asyncio.subprocess.Process) -> None:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        try:
            await proc.wait()
        except Exception:
            pass

    async def _kill_in_container_command(self, cmd_strs: list[str]) -> None:
        # `container exec` detaches the in-container process from the host CLI
        # process, so killing the CLI does not propagate. Use `pkill -f` matched
        # against the original argv to clean up. Silently ignored on failure
        # (BusyBox without procps, transient races, etc.).
        if not cmd_strs:
            return
        pattern = shlex.join(cmd_strs).replace("'", "'\\''")
        try:
            await _run_container_cli(
                self.state.cli,
                "exec",
                self.state.container_id,
                "sh",
                "-c",
                f"pkill -f -- '{pattern}' >/dev/null 2>&1 || true",
            )
        except Exception:
            pass

    async def read(self, path: Path, *, user: str | User | None = None) -> io.IOBase:
        workspace_path = await self._validate_path_access(path)
        workspace_path_arg = sandbox_path_str(workspace_path)
        result = await self.exec("cat", "--", workspace_path_arg, shell=False, user=user)
        if not result.ok():
            raise WorkspaceReadNotFoundError(
                path=path,
                context={
                    "command": ["cat", "--", workspace_path_arg],
                    "stdout": result.stdout.decode("utf-8", errors="replace"),
                    "stderr": result.stderr.decode("utf-8", errors="replace"),
                },
            )
        return io.BytesIO(result.stdout)

    async def write(
        self,
        path: Path,
        data: io.IOBase,
        *,
        user: str | User | None = None,
    ) -> None:
        # `coerce_write_payload` normalizes text streams to bytes and surfaces a
        # consistent stream API regardless of what the caller handed us.
        payload = coerce_write_payload(path=path, data=data)
        path = await self._validate_path_access(path, for_write=True)

        # Drain the payload into a bytes blob. The Apple `container` CLI does
        # not expose a streaming API the way docker-py does; piping through
        # `container exec -i` requires the whole body up front.
        chunks: list[bytes] = []
        while True:
            chunk = payload.stream.read(io.DEFAULT_BUFFER_SIZE)
            if not chunk:
                break
            chunks.append(chunk)
        body = b"".join(chunks)

        argv: list[str] = ["exec", "--interactive"]
        coerced_user = _coerce_exec_user(user)
        if coerced_user is not None:
            argv.extend(["--user", coerced_user])
        argv.extend(
            [
                self.state.container_id,
                "sh",
                "-c",
                # `mkdir -p "$(dirname "$1")"` keeps the destination parent
                # consistent with the SDK's documented behavior; `cat > "$1"`
                # writes the body atomically from the CLI's perspective.
                'mkdir -p "$(dirname "$1")" && cat > "$1"',
                "sh",
                sandbox_path_str(path),
            ]
        )

        result = await _run_container_cli(self.state.cli, *argv, input=body)
        if not result.ok():
            raise WorkspaceArchiveWriteError(
                path=path,
                context={
                    "command": argv,
                    "stdout": result.stdout.decode("utf-8", errors="replace"),
                    "stderr": result.stderr.decode("utf-8", errors="replace"),
                },
            )

    async def persist_workspace(self) -> io.IOBase:
        root = self._workspace_root_path()
        error_root = posix_path_for_error(root)
        skip = self._persist_workspace_skip_relpaths()

        # `container exec` captures stdout into a single byte string. That's
        # the same trade-off the Docker backend makes when it stages a copy
        # before archiving, except here the whole archive lands in host memory
        # rather than a temp file. For workspaces that outgrow that, we will
        # need to switch to a streaming pipe in a follow-up.
        argv: list[str] = [
            "exec",
            self.state.container_id,
            "tar",
            "-C",
            sandbox_path_str(root),
            "-cf",
            "-",
        ]
        # Ephemeral mount targets and other skip paths must not be archived;
        # passing them as `--exclude=./<rel>` matches the patterns BusyBox and
        # GNU tar both accept.
        for rel in sorted(skip):
            argv.append(f"--exclude=./{rel.as_posix()}")
        argv.append(".")

        result = await _run_container_cli(self.state.cli, *argv)
        if not result.ok():
            raise WorkspaceArchiveReadError(
                path=error_root,
                context={
                    "command": argv,
                    "stdout": result.stdout.decode("utf-8", errors="replace"),
                    "stderr": result.stderr.decode("utf-8", errors="replace"),
                },
            )
        return io.BytesIO(result.stdout)

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = self._workspace_root_path()
        error_root = posix_path_for_error(root)

        # Drain the incoming archive into bytes. Mirrors the Docker backend's
        # write-to-temp-file pattern; we keep it in memory because the Apple
        # CLI's stdin path doesn't let us stream while validating in parallel.
        body = self._drain_archive_to_bytes(data, error_root=error_root)

        # Validate before piping into the container so a malicious archive
        # cannot drop files outside the workspace root via `..` or absolute
        # symlinks. Failure must surface as `WorkspaceArchiveWriteError` so
        # callers' existing error handling fires.
        try:
            with tarfile.open(fileobj=io.BytesIO(body), mode="r:*") as tar:
                validate_tarfile(tar, allow_external_symlink_targets=False)
        except UnsafeTarMemberError as e:
            raise WorkspaceArchiveWriteError(
                path=error_root,
                context={"reason": e.reason, "member": e.member},
                cause=e,
            ) from e
        except (tarfile.TarError, OSError) as e:
            raise WorkspaceArchiveWriteError(path=error_root, cause=e) from e

        argv = [
            "exec",
            "--interactive",
            self.state.container_id,
            "sh",
            "-c",
            # `mkdir -p` guards against a freshly-recreated container where
            # the manifest root has not been re-applied yet, e.g. on resume
            # after the original container was pruned.
            'mkdir -p "$1" && tar -C "$1" -xf -',
            "sh",
            sandbox_path_str(root),
        ]
        result = await _run_container_cli(self.state.cli, *argv, input=body)
        if not result.ok():
            raise WorkspaceArchiveWriteError(
                path=error_root,
                context={
                    "command": argv,
                    "stdout": result.stdout.decode("utf-8", errors="replace"),
                    "stderr": result.stderr.decode("utf-8", errors="replace"),
                },
            )

    @staticmethod
    def _drain_archive_to_bytes(data: io.IOBase, *, error_root: Path) -> bytes:
        chunks: list[bytes] = []
        while True:
            chunk = data.read(io.DEFAULT_BUFFER_SIZE)
            if chunk in ("", b""):
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            if not isinstance(chunk, bytes | bytearray):
                raise WorkspaceArchiveWriteError(
                    path=error_root,
                    context={"reason": "non_bytes_tar_payload"},
                )
            chunks.append(bytes(chunk))
        return b"".join(chunks)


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
        await _assert_container_system_running(options.cli)
        manifest = manifest or Manifest()
        session_id = uuid.uuid4()
        container_id = _container_name_for_session(session_id)

        await self._run_create(
            options=options, container_id=container_id, manifest=manifest
        )
        await self._run_start(cli=options.cli, container_id=container_id)

        snapshot_instance = resolve_snapshot(snapshot, str(session_id))
        state = AppleContainerSandboxSessionState(
            session_id=session_id,
            snapshot=snapshot_instance,
            manifest=manifest,
            image=options.image,
            container_id=container_id,
            cli=options.cli,
            exposed_ports=options.exposed_ports,
        )
        inner = AppleContainerSandboxSession(state=state)
        return self._wrap_session(inner)

    async def delete(self, session: SandboxSession) -> SandboxSession:
        inner = session._inner
        if not isinstance(inner, AppleContainerSandboxSession):
            raise TypeError(
                "AppleContainerSandboxClient.delete expects an AppleContainerSandboxSession"
            )
        # Best-effort: surface the shutdown call but never block deletion on it.
        try:
            await inner.shutdown()
        except Exception:
            pass
        await _run_container_cli(
            inner.state.cli, "delete", "--force", inner.state.container_id
        )
        return session

    async def resume(self, state: SandboxSessionState) -> SandboxSession:
        if not isinstance(state, AppleContainerSandboxSessionState):
            raise TypeError(
                "AppleContainerSandboxClient.resume expects an AppleContainerSandboxSessionState"
            )
        await _assert_container_system_running(state.cli)
        existing = await _container_inspect(state.cli, state.container_id)
        reused = existing is not None
        if not reused:
            # The original container is gone; recreate with the same ID so any
            # downstream references (manifest, snapshot id, ...) stay stable.
            options = AppleContainerSandboxClientOptions(
                image=state.image,
                exposed_ports=state.exposed_ports,
                cli=state.cli,
            )
            await self._run_create(
                options=options,
                container_id=state.container_id,
                manifest=state.manifest,
            )
            state.workspace_root_ready = False

        inner = AppleContainerSandboxSession(state=state)
        inner._resume_workspace_probe_pending = True
        inner._set_start_state_preserved(reused)
        return self._wrap_session(inner)

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return AppleContainerSandboxSessionState.model_validate(payload)

    @staticmethod
    async def _run_create(
        *,
        options: AppleContainerSandboxClientOptions,
        container_id: str,
        manifest: Manifest | None = None,
    ) -> None:
        argv = _build_create_argv(
            container_id=container_id, options=options, manifest=manifest
        )
        result = await _run_container_cli(options.cli, *argv)
        if not result.ok():
            raise AppleContainerCommandError(command=argv, result=result)

    @staticmethod
    async def _run_start(*, cli: str, container_id: str) -> None:
        result = await _run_container_cli(cli, "start", container_id)
        if not result.ok():
            raise AppleContainerCommandError(
                command=("start", container_id),
                result=result,
            )
