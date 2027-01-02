/**
 * Generates the self-contained Python snippet executed inside a freshly assigned
 * Google Colab T4 Jupyter kernel. The cell writes credentials to a 0600 JSON file,
 * spawns `/content/metamorph_bootstrap.py` detached in the background, and returns
 * immediately so the kernel WebSocket can close cleanly.
 */

interface ColabWorkerBootstrapOptions {
  readonly apiUrl: string;
  readonly workerSecret: string;
  readonly workerId: string;
  readonly repoUrl: string;
  readonly gitRef: string;
  readonly gitToken?: string | undefined;
  readonly hfToken?: string | undefined;
  readonly idleTimeoutS: number;
  readonly pollIntervalS?: number | undefined;
  readonly logLevel?: string | undefined;
}

const BOOTSTRAP_SCRIPT = String.raw`from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

CFG_PATH = Path("/content/metamorph_worker_env.json")
REPO_DIR = Path("/content/metamorph")
OFFLOAD_DIR = Path("/content/offload")


def report_bootstrap_error(cfg: dict, message: str) -> None:
    url = f"{cfg['api_url'].rstrip('/')}/internal/offline-worker/runtime-error"
    payload = json.dumps({
        "worker_id": cfg["worker_id"],
        "error_message": message[:1800],
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {cfg['worker_secret']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception as exc:
        print(f"[bootstrap] failed reporting runtime error: {exc}", flush=True)


def run_cmd(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[bootstrap] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def sync_repo(cfg: dict) -> None:
    git_env = os.environ.copy()
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    askpass_path: Path | None = None
    git_token = (cfg.get("git_token") or "").strip()
    if git_token:
        fd, raw_path = tempfile.mkstemp(prefix="mm-askpass-", suffix=".sh")
        askpass_path = Path(raw_path)
        os.write(
            fd,
            (
                "#!/bin/sh\n"
                "case \"$1\" in\n"
                "  *Username*) echo \"x-access-token\" ;;\n"
                "  *) echo \"$METAMORPH_GIT_TOKEN\" ;;\n"
                "esac\n"
            ).encode("utf-8"),
        )
        os.close(fd)
        os.chmod(askpass_path, stat.S_IRWXU)
        git_env["GIT_ASKPASS"] = str(askpass_path)
        git_env["METAMORPH_GIT_TOKEN"] = git_token

    try:
        repo_url = cfg["repo_url"]
        git_ref = cfg["git_ref"]
        if not (REPO_DIR / ".git").exists():
            if REPO_DIR.exists():
                shutil.rmtree(REPO_DIR)
            run_cmd(
                ["git", "clone", "--depth", "1", "--branch", git_ref, repo_url, str(REPO_DIR)],
                env=git_env,
            )
        else:
            run_cmd(["git", "fetch", "--depth", "1", "origin", git_ref], cwd=REPO_DIR, env=git_env)
            run_cmd(["git", "checkout", "-B", git_ref, "FETCH_HEAD"], cwd=REPO_DIR, env=git_env)

        run_cmd(
            ["git", "submodule", "update", "--init", "--depth", "1", "vendor/JoyAI-Video-Edit", "vendor/seed-vc"],
            cwd=REPO_DIR,
            env=git_env,
        )
    finally:
        if askpass_path is not None:
            askpass_path.unlink(missing_ok=True)


def install_engine() -> None:
    if shutil.which("uv") is None:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"])

    engine_dir = REPO_DIR / "apps" / "engine-py"
    run_cmd([
        "uv", "pip", "install", "--system", "--no-deps", "-e", str(engine_dir),
    ])
    run_cmd([
        "uv", "pip", "install", "--system",
        "cryptography",
        "fastapi",
        "httpx",
        "pydantic-settings",
        "pyjwt",
        "uvicorn",
        "loguru",
        "opencv-python-headless",
        "scipy",
        "soundfile",
        "munch",
        "pyyaml",
        "einops",
        "accelerate",
        "diffusers",
        "transformers",
        "huggingface-hub",
        "hf-xet",
        "safetensors",
        "sentencepiece",
        "silero-vad",
    ])
    run_cmd([
        "uv", "pip", "install", "--system", "--no-deps",
        "vocos @ git+https://github.com/langtech-bsc/vocos.git@matcha",
        "LavaSR @ git+https://github.com/ysharma3501/LavaSR.git",
    ])


def main() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    try:
        OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)
        sync_repo(cfg)
        install_engine()

        worker_env = os.environ.copy()
        worker_env["PYTHONPATH"] = f"{REPO_DIR / 'apps' / 'engine-py' / 'src'}:{worker_env.get('PYTHONPATH', '')}"
        worker_env["OFFLINE_FORCE_DISK_OFFLOAD"] = "1"
        worker_env["HF_HOME"] = "/content/.cache/huggingface"
        if cfg.get("hf_token"):
            worker_env["HF_TOKEN"] = cfg["hf_token"]

        worker_cmd = [
            sys.executable,
            "-m",
            "metamorph_engine.offline.worker",
            "--api-url", cfg["api_url"],
            "--worker-secret", cfg["worker_secret"],
            "--worker-id", cfg["worker_id"],
            "--backend", "gpu",
            "--offload-dir", str(OFFLOAD_DIR),
            "--poll-interval", str(cfg.get("poll_interval_s", 5)),
            "--idle-timeout-s", str(cfg["worker_idle_timeout_s"]),
            "--log-level", str(cfg.get("log_level", "info")),
        ]
        print("[bootstrap] launching metamorph_engine.offline.worker", flush=True)
        os.execvpe(sys.executable, worker_cmd, worker_env)
    except Exception as exc:
        msg = f"Colab T4 worker bootstrap failed: {exc}"
        print(f"[bootstrap] ERROR: {msg}", flush=True)
        report_bootstrap_error(cfg, msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
`;

export const buildColabBootstrapCode = (options: ColabWorkerBootstrapOptions): string => {
  const envPayload = {
    api_url: options.apiUrl.replace(/\/$/, ""),
    worker_secret: options.workerSecret,
    worker_id: options.workerId,
    repo_url: options.repoUrl,
    git_ref: options.gitRef,
    git_token: options.gitToken ?? "",
    hf_token: options.hfToken ?? "",
    poll_interval_s: options.pollIntervalS ?? 5,
    // Keep worker safety-net idle exit slightly longer than the API's authoritative unassign timer.
    worker_idle_timeout_s: Math.max(60, options.idleTimeoutS + 120),
    log_level: options.logLevel ?? "info",
  };
  const cfgB64 = Buffer.from(JSON.stringify(envPayload), "utf8").toString("base64");
  const scriptB64 = Buffer.from(BOOTSTRAP_SCRIPT, "utf8").toString("base64");

  return [
    "import base64, os, subprocess, sys",
    "from pathlib import Path",
    `cfg_path = Path("/content/metamorph_worker_env.json")`,
    `cfg_path.write_bytes(base64.b64decode(${JSON.stringify(cfgB64)}))`,
    `os.chmod(cfg_path, 0o600)`,
    `script_path = Path("/content/metamorph_bootstrap.py")`,
    `script_path.write_bytes(base64.b64decode(${JSON.stringify(scriptB64)}))`,
    `log_f = open("/content/metamorph-worker.log", "ab")`,
    `proc = subprocess.Popen([sys.executable, "-u", str(script_path)], stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)`,
    `print(f"METAMORPH_COLAB_WORKER_STARTED pid={proc.pid}")`,
  ].join("\n");
};
