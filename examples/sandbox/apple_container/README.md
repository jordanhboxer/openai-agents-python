# Apple-`container` sandbox examples

This directory contains examples that drive a `SandboxAgent` through
`AppleContainerSandboxClient`, which provisions sandbox sessions via Apple's
[`container`](https://github.com/apple/container) CLI on Apple Silicon.

## Prerequisites

1. **macOS 26 or newer on Apple Silicon.** The backend's import hook checks
   `platform.mac_ver()` and refuses to load on older releases.
2. **The `container` CLI installed.** Either grab a release from
   [github.com/apple/container](https://github.com/apple/container/releases)
   or use Homebrew:
   ```bash
   brew install container
   ```
3. **The helper service started once.** Apple's CLI runs a background daemon
   that owns the Linux VMs:
   ```bash
   container system start
   ```
4. **OpenAI API key.** Export `OPENAI_API_KEY` so the model call works:
   ```bash
   export OPENAI_API_KEY=...
   ```

## Running the example

From the repository root:

```bash
uv run python examples/sandbox/apple_container/apple_container_runner.py \
    --question "List the files under src/."
```

Flags:
- `--model` — pick a different OpenAI model (default: `gpt-5.5`).
- `--image` — override the OCI image (default: the SDK's
  `DEFAULT_PYTHON_SANDBOX_IMAGE`). Apple's `container create` pulls the image
  on first use, so the first run is slower while it warms its image cache.
- `--question` — change the prompt the agent receives.

## What it does

1. Builds a tiny text-only manifest (`README.md`, `src/app.py`, `docs/notes.md`).
2. Creates an `AppleContainerSandboxClient`, which talks to `container` on the
   host — no Docker daemon required.
3. Calls `client.create(...)`, which runs:
   ```text
   container create --name agents-sandbox-<uuid> --init <image> tail -f /dev/null
   container start agents-sandbox-<uuid>
   ```
   then starts the session lifecycle (manifest apply, runtime-helper install).
4. Hands the running session to `Runner.run_streamed(...)` so the agent can
   inspect the workspace via the workspace-shell tool.
5. Tears the container down via `client.delete(...)` once the run finishes.

## Troubleshooting

- **`AppleContainerCliNotFoundError`** — `container` is not on `PATH`. Install
  it and re-run.
- **`AppleContainerSystemNotRunningError`** — the helper service is not up.
  Run `container system start` once and retry.
- **`MountConfigError: AppleContainerSandbox cannot expose /dev/fuse`** — your
  manifest uses a FUSE-style mount pattern (Azure Blob, GCS, Mountpoint-S3,
  Rclone in `fuse` mode). Apple's CLI has no `--device` flag, so FUSE patterns
  are not supported on this backend. Switch to an NFS-mode Rclone pattern, an
  S3-files pattern, or run the sandbox on the Docker backend.
