---
name: google-colab-cli
description: Operate Google Colab environments via the `colab` CLI (`google-colab-cli`). Use when asked to create or manage CPU, GPU, or TPU Colab sessions, run Python or shell commands on a remote Colab VM, sync files, install packages, check compute-unit usage, or troubleshoot headless Colab CLI authentication.
---

# Google Colab CLI (`colab`)

Operate Google Colab environments via the `colab` CLI: provision CPU, GPU, or TPU sessions, run Python or shell commands on a remote Colab VM, sync files, and export session history as notebooks.

## Installation & Headless Keyring

If `colab` is not already installed, install it with `keyrings.alt` so OAuth2 tokens persist cleanly on headless Linux hosts:

```bash
uv tool install --with keyrings.alt google-colab-cli
mkdir -p ~/.config/python_keyring ~/.local/share/python_keyring
chmod 700 ~/.local/share/python_keyring
printf '[backend]\ndefault-keyring=keyrings.alt.file.PlaintextKeyring\n' > ~/.config/python_keyring/keyringrc.cfg
```

## Mental Model

- **A session is a live Jupyter kernel on a rented VM.** `colab new` allocates a billable VM; `colab stop` releases it. Sessions stay alive as long as the kernel is active.
- **Kernel state persists across `colab exec` calls in the same session.** Imports, variables, and functions survive between invocations; build up state incrementally instead of re-importing everything each call. Only `colab restart-kernel` or `colab stop` resets kernel state.
- **Default working directory is `/content`.** Prefer absolute paths (`/content/...`) for file operations.
- **`colab` is fire-and-forget.** Each command authenticates, performs one action, and exits.

## Authentication

- Default auth strategy is `--auth=oauth2`, storing tokens in the keyring under service `google-colab-cli`, username `oauth_token` (`~/.local/share/python_keyring/keyring_pass.cfg` with `PlaintextKeyring`).
- **Persisted remote-session auth**: If `COLAB_CLI_REFRESH_TOKEN` (or `COLAB_CLI_TOKEN_JSON`) is set in the environment, `~/.local/bin/colab-seed-auth` (installed by `.agents/environment.json` and triggered via `~/.bashrc`) seeds the keyring automatically so `colab` refreshes access tokens with zero interactive OAuth prompts.
- **Verify auth in one shot**: Run `colab usage` or `colab sessions` (read-only). On 401/403 or `invalid_grant`, check whether `COLAB_CLI_REFRESH_TOKEN` is set and minted for the installed `google-colab-cli` OAuth client (or provide full `COLAB_CLI_TOKEN_JSON`).
- **Do not confuse `colab auth` with CLI auth.** `colab auth` injects *VM-side* GCP credentials into a running kernel (interactive; requires a TTY) and does not fix CLI 401/403 errors.
- **Remote Antigravity sessions**: Never run `gcloud auth application-default login` in Antigravity remote sessions. Use `COLAB_CLI_REFRESH_TOKEN` / `COLAB_CLI_TOKEN_JSON` (saved via a `raw_secret` credential card if missing).

## Core Workflow

### Provision

- `colab new -s <name>` creates a CPU session. **Always pass `-s <name>`** so later commands target the session unambiguously.
- Add `--gpu <type>` (`T4`, `L4`, `G4`, `H100`, `A100`) or `--tpu <type>` (`v5e1`, `v6e1`) for accelerators.
- **Gotcha**: An unrecognized `--gpu` value silently falls back to `A100`. A `400` on `colab new` with an accelerator usually means missing entitlement/quota—fall back to `--gpu T4` or CPU.

### Execute

- **Local script**: `colab exec -s <name> -f <script.py>` executes a local script on the remote VM without manually uploading it first.
- **Piped code**: `echo "print(1)" | colab exec -s <name>` or `cat script.py | colab exec -s <name>`.
- **Notebooks**: `colab exec -s <name> -f nb.ipynb` runs each code cell and writes `<basename>_output.ipynb`.
- **Exit status**: `colab exec` propagates CPython exit codes (`sys.exit(0)` -> `0`, `sys.exit(N)` -> `N`, uncaught exception -> `1`). IPython `!cmd` shell escapes do **not** fail the kernel on non-zero exit—use `colab ssh -s <name> -- <cmd>` or `subprocess.run(..., check=True)` when exit codes matter.
- **Images/plots**: Pass `--output-image <path>` to save PNG/JPEG outputs to a known path.
- **One-shot shell commands**: `colab ssh -s <name> -- <cmd>` runs in `/content` and returns the remote exit code (quote a single argument for pipes/globs: `colab ssh -s <name> -- 'nvidia-smi | head -5'`; pass multiple args for exact argv). If SSH is unavailable (missing key or 429 concurrent SSH limit), fall back to `colab exec` with Python `subprocess.run(...)` or `%%bash`.
- **Avoid interactive commands from agents**: Never run `colab repl`, bare `colab ssh` without `-- <cmd>`, `colab auth`, or `colab drivemount` interactively—they require a TTY and will hang (and bare `colab ssh` with no saved session allocates a billable runtime).

### Ephemeral One-Shot Jobs (`colab run`)

- `colab run [--gpu T4] [--tpu v6e1] [--keep] [-s NAME] script.py [args...]` provisions a fresh VM, runs the script with `sys.argv` and `__name__ == "__main__"`, propagates exit codes, and tears down the VM automatically (unless `--keep`).
- CLI status chatter goes to `stderr` and script output goes to `stdout`, so `colab run job.py > out.txt` captures clean stdout.

### Files & Packages

- `colab upload -s <name> <local> <remote>` / `colab download -s <name> <remote> <local>`
- `colab ls -s <name> [path]` / `colab rm -s <name> <path>`
- `colab install -s <name> pkg1 pkg2` or `colab install -s <name> -r requirements.txt` (uses `uv pip install --system` with `pip` fallback)

### Inspect & Export

- `colab usage` — compute-unit balance, burn rate, and active assignments.
- `colab sessions` — list server-side assignments and prune stale local entries.
- `colab status [-s <name>]` — hardware, `IDLE`/`BUSY` state, and last execution.
- `colab log -s <name> [-n 20]` — recent structured events; `-o summary.ipynb` exports history (`.ipynb`, `.md`, `.txt`, `.jsonl`).
- `colab url -s <name>` — print a browser URL attaching the Colab web UI to the existing session.

## Safety & Recovery

- **Always run `colab stop -s <name>` when finished** (or `colab stop --all`)—idle VMs burn compute units. Prefer `colab run` for one-shot jobs so teardown is automatic.
- **Isolate parallel agent runs** with `--config /tmp/<job>.json` before the subcommand so session state files do not collide.
- **Session not found / 404 / 401 on `exec`**: The backend reclaimed the VM. Run `colab sessions` and recreate with `colab new -s <name>`.
- **Wedged kernel / timeout**: Run `colab restart-kernel -s <name>` to reset the kernel while keeping the VM, or `colab stop` + `colab new`.
