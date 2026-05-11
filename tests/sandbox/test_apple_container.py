from __future__ import annotations

import sys

import pytest

# The backend module is only importable on macOS. Tests that require it run on
# darwin only; cross-platform tests live alongside test_sandboxes_import.py.
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="Apple container sandbox is only available on macOS.",
)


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
    from agents.sandbox.sandboxes import apple_container

    monkeypatch.setattr(apple_container.shutil, "which", lambda _: "/opt/homebrew/bin/container")

    assert apple_container._resolve_apple_container_cli() == "/opt/homebrew/bin/container"


def test_resolve_apple_container_cli_raises_with_install_hint(monkeypatch) -> None:
    from agents.sandbox.sandboxes import apple_container

    monkeypatch.setattr(apple_container.shutil, "which", lambda _: None)

    with pytest.raises(apple_container.AppleContainerCliNotFoundError) as excinfo:
        apple_container._resolve_apple_container_cli("container")

    message = str(excinfo.value)
    assert "container" in message
    assert "brew install container" in message
    assert "container system start" in message


def test_resolve_apple_container_cli_honors_custom_binary(monkeypatch) -> None:
    from agents.sandbox.sandboxes import apple_container

    monkeypatch.setattr(apple_container.shutil, "which", lambda name: f"/usr/local/bin/{name}")

    assert apple_container._resolve_apple_container_cli("my-container") == (
        "/usr/local/bin/my-container"
    )


@pytest.mark.asyncio
async def test_client_create_surfaces_missing_cli_before_not_implemented(monkeypatch) -> None:
    from agents.sandbox.sandboxes import apple_container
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
async def test_client_create_falls_through_to_not_implemented_when_cli_present(
    monkeypatch,
) -> None:
    from agents.sandbox.sandboxes import apple_container
    from agents.sandbox.sandboxes.apple_container import (
        AppleContainerSandboxClient,
        AppleContainerSandboxClientOptions,
    )

    monkeypatch.setattr(apple_container.shutil, "which", lambda _: "/opt/homebrew/bin/container")

    client = AppleContainerSandboxClient()
    options = AppleContainerSandboxClientOptions(image="python:3.12-slim")

    with pytest.raises(NotImplementedError, match="being built up incrementally"):
        await client.create(options=options)
