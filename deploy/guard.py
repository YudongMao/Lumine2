"""Container entry point: enforce shared-host resource budgets and supervise only this container's child process group."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from checkpoint import FILES, GIB, REVISION

MODELS = Path(os.environ.get("MODEL_PATH", "/models"))
RUNTIME = Path("/runtime")
SERVER_DIR = Path("/workspace/server")
VENV_PYTHON = Path(os.environ.get("VENV_DIR", "/opt/venv")) / "bin" / "python"
DISK_RESERVE = 20 * GIB
GPU_RESERVE_MIB = 24 * 1024


def gpu_free() -> int:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
    ).strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, got {len(rows)}")
    return int(rows[0])


def ensure_budget(stage: str, initial: bool) -> None:
    free = gpu_free()
    threshold = GPU_RESERVE_MIB
    if initial:
        threshold = max(28 * 1024, threshold + (18 * 1024 if stage == "serve" else 0))
    if free < threshold:
        raise RuntimeError(f"GPU free {free} MiB < {threshold} MiB ({stage})")

    disk = shutil.disk_usage(RUNTIME).free
    if disk < DISK_RESERVE + 256 * 1024**2:
        raise RuntimeError(f"disk free {disk / GIB:.2f} GiB < 20 GiB reserve ({stage})")

    if initial:
        mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(mem["MemAvailable"].split()[0]) * 1024
        if available < 32 * GIB:
            raise RuntimeError(
                f"available host RAM {available / GIB:.1f} GiB is below the 32 GiB safety threshold"
            )
        print(
            f"{stage}: GPU free {free} MiB; disk free {disk / GIB:.2f} GiB; "
            f"host RAM available {available / GIB:.1f} GiB",
            flush=True,
        )


def ensure_runtime_dirs() -> None:
    for rel in (
        "home",
        "logs",
        "cache/xdg",
        "cache/huggingface",
        "cache/torch-extensions",
        "cache/triton",
        "cache/cuda",
        "cache/inductor",
        "cache/tmp",
    ):
        (RUNTIME / rel).mkdir(parents=True, exist_ok=True)


def stop(group: subprocess.Popen) -> None:
    if group.poll() is not None:
        return
    try:
        os.killpg(group.pid, signal.SIGTERM)
        group.wait(timeout=8)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(group.pid, signal.SIGKILL)
        group.wait()


def main(stage: str) -> int:
    if stage not in ("serve", "smoke"):
        raise SystemExit("use serve or smoke")

    ensure_runtime_dirs()
    ensure_budget(stage, initial=True)

    if stage == "serve":
        verified = MODELS / ".verified"
        if (
            not verified.is_file()
            or verified.read_text().strip() != REVISION
            or any(
                not (MODELS / key).is_file() or (MODELS / key).stat().st_size != size
                for key, (size, _) in FILES.items()
            )
        ):
            raise SystemExit("verify complete checkpoint before starting SASH (bash deploy/run.sh check-weights)")
        command = [
            "bash",
            str(SERVER_DIR / "start.sh"),
            "--reasoning",
            "--reasoning-history-rounds", "15",
            "--action-window-frames", "120",
            "--force-thinking-steps", "40",
            "--force-thinking-first-step",
            "--idle-reset-secs", "3600",
            "--log-file", str(RUNTIME / "logs" / "server.jsonl"),
        ]
    else:
        command = [str(VENV_PYTHON), "-m", "sash.check_install", "--smoke"]

    child = subprocess.Popen(command, start_new_session=True)

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    try:
        while True:
            try:
                return child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                ensure_budget(stage, initial=False)
    finally:
        stop(child)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
