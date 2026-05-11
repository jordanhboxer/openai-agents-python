from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

import pytest


def _restore_module(name: str, original: ModuleType | None) -> None:
    sys.modules.pop(name, None)
    if original is not None:
        sys.modules[name] = original


def _restore_attr(obj: Any, name: str, original: object, existed: bool) -> None:
    if existed:
        setattr(obj, name, original)
    else:
        try:
            delattr(obj, name)
        except AttributeError:
            pass


def test_sandboxes_package_import_skips_unix_local_on_windows(monkeypatch) -> None:
    sandbox_package = importlib.import_module("agents.sandbox")
    original_sandboxes_module = sys.modules.pop("agents.sandbox.sandboxes", None)
    original_unix_local_module = sys.modules.pop("agents.sandbox.sandboxes.unix_local", None)
    original_sandboxes_attr = getattr(sandbox_package, "sandboxes", None)
    had_sandboxes_attr = hasattr(sandbox_package, "sandboxes")

    if had_sandboxes_attr:
        delattr(sandbox_package, "sandboxes")
    monkeypatch.setattr(sys, "platform", "win32")

    try:
        sandboxes = importlib.import_module("agents.sandbox.sandboxes")

        assert sandboxes.__name__ == "agents.sandbox.sandboxes"
        assert "UnixLocalSandboxClient" not in sandboxes.__all__
        assert "UnixLocalSandboxClient" not in sandboxes.__dict__
        assert "agents.sandbox.sandboxes.unix_local" not in sys.modules
    finally:
        _restore_module("agents.sandbox.sandboxes", original_sandboxes_module)
        _restore_module("agents.sandbox.sandboxes.unix_local", original_unix_local_module)
        _restore_attr(
            sandbox_package,
            "sandboxes",
            original_sandboxes_attr,
            had_sandboxes_attr,
        )


def test_unix_local_backend_import_raises_clear_error_on_windows(monkeypatch) -> None:
    parent = importlib.import_module("agents.sandbox.sandboxes")
    original_unix_local_module = sys.modules.pop("agents.sandbox.sandboxes.unix_local", None)
    original_unix_local_attr = getattr(parent, "unix_local", None)
    had_unix_local_attr = hasattr(parent, "unix_local")

    if had_unix_local_attr:
        delattr(parent, "unix_local")
    monkeypatch.setattr(sys, "platform", "win32")

    try:
        with pytest.raises(ImportError, match="not supported on Windows"):
            importlib.import_module("agents.sandbox.sandboxes.unix_local")
    finally:
        _restore_module("agents.sandbox.sandboxes.unix_local", original_unix_local_module)
        _restore_attr(
            parent,
            "unix_local",
            original_unix_local_attr,
            had_unix_local_attr,
        )


@pytest.mark.skipif(sys.platform == "win32", reason="Unix local sandbox is unavailable on Windows")
def test_sandboxes_package_exports_unix_local_on_supported_platforms() -> None:
    sandboxes = importlib.import_module("agents.sandbox.sandboxes")

    assert "UnixLocalSandboxClient" in sandboxes.__all__
    assert sandboxes.UnixLocalSandboxClient.__name__ == "UnixLocalSandboxClient"


def test_sandboxes_package_import_skips_apple_container_off_darwin(monkeypatch) -> None:
    sandbox_package = importlib.import_module("agents.sandbox")
    original_sandboxes_module = sys.modules.pop("agents.sandbox.sandboxes", None)
    original_apple_module = sys.modules.pop("agents.sandbox.sandboxes.apple_container", None)
    original_sandboxes_attr = getattr(sandbox_package, "sandboxes", None)
    had_sandboxes_attr = hasattr(sandbox_package, "sandboxes")

    if had_sandboxes_attr:
        delattr(sandbox_package, "sandboxes")
    monkeypatch.setattr(sys, "platform", "linux")

    try:
        sandboxes = importlib.import_module("agents.sandbox.sandboxes")

        assert "AppleContainerSandboxClient" not in sandboxes.__all__
        assert "AppleContainerSandboxClient" not in sandboxes.__dict__
        assert "agents.sandbox.sandboxes.apple_container" not in sys.modules
    finally:
        _restore_module("agents.sandbox.sandboxes", original_sandboxes_module)
        _restore_module("agents.sandbox.sandboxes.apple_container", original_apple_module)
        _restore_attr(
            sandbox_package,
            "sandboxes",
            original_sandboxes_attr,
            had_sandboxes_attr,
        )


def test_apple_container_backend_import_raises_clear_error_off_darwin(monkeypatch) -> None:
    parent = importlib.import_module("agents.sandbox.sandboxes")
    original_apple_module = sys.modules.pop("agents.sandbox.sandboxes.apple_container", None)
    original_apple_attr = getattr(parent, "apple_container", None)
    had_apple_attr = hasattr(parent, "apple_container")

    if had_apple_attr:
        delattr(parent, "apple_container")
    monkeypatch.setattr(sys, "platform", "linux")

    try:
        with pytest.raises(ImportError, match="only supported on macOS"):
            importlib.import_module("agents.sandbox.sandboxes.apple_container")
    finally:
        _restore_module("agents.sandbox.sandboxes.apple_container", original_apple_module)
        _restore_attr(
            parent,
            "apple_container",
            original_apple_attr,
            had_apple_attr,
        )


def test_apple_container_backend_import_raises_on_pre_macos_26(monkeypatch) -> None:
    import platform

    parent = importlib.import_module("agents.sandbox.sandboxes")
    original_apple_module = sys.modules.pop("agents.sandbox.sandboxes.apple_container", None)
    original_apple_attr = getattr(parent, "apple_container", None)
    had_apple_attr = hasattr(parent, "apple_container")

    if had_apple_attr:
        delattr(parent, "apple_container")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "mac_ver", lambda: ("15.4.0", ("", "", ""), "arm64"))

    try:
        with pytest.raises(ImportError, match="requires macOS 26 or newer"):
            importlib.import_module("agents.sandbox.sandboxes.apple_container")
    finally:
        _restore_module("agents.sandbox.sandboxes.apple_container", original_apple_module)
        _restore_attr(
            parent,
            "apple_container",
            original_apple_attr,
            had_apple_attr,
        )


def test_apple_container_backend_import_tolerates_unknown_mac_ver(monkeypatch) -> None:
    """If platform.mac_ver returns an empty string the gate should not block import."""

    import platform

    from agents.sandbox.session import BaseSandboxClientOptions, SandboxSessionState

    parent = importlib.import_module("agents.sandbox.sandboxes")
    original_apple_module = sys.modules.pop("agents.sandbox.sandboxes.apple_container", None)
    original_apple_attr = getattr(parent, "apple_container", None)
    had_apple_attr = hasattr(parent, "apple_container")
    original_state_cls = SandboxSessionState._subclass_registry.get("apple_container")
    original_options_cls = BaseSandboxClientOptions._subclass_registry.get("apple_container")

    if had_apple_attr:
        delattr(parent, "apple_container")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "mac_ver", lambda: ("", ("", "", ""), ""))

    try:
        module = importlib.import_module("agents.sandbox.sandboxes.apple_container")
        assert module.__name__ == "agents.sandbox.sandboxes.apple_container"
    finally:
        _restore_module("agents.sandbox.sandboxes.apple_container", original_apple_module)
        _restore_attr(
            parent,
            "apple_container",
            original_apple_attr,
            had_apple_attr,
        )
        # Importing the module again above replaced the registry entries with new
        # class objects. Restore the originals so later tests comparing identity work.
        if original_state_cls is not None:
            SandboxSessionState._subclass_registry["apple_container"] = original_state_cls
        if original_options_cls is not None:
            BaseSandboxClientOptions._subclass_registry["apple_container"] = original_options_cls


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="Apple container sandbox is only available on macOS.",
)
def test_sandboxes_package_exports_apple_container_on_darwin() -> None:
    sandboxes = importlib.import_module("agents.sandbox.sandboxes")

    assert "AppleContainerSandboxClient" in sandboxes.__all__
    assert sandboxes.AppleContainerSandboxClient.__name__ == "AppleContainerSandboxClient"
