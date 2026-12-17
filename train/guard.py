"""Training container guard: enforce shared-host resource limits and supervise only this child process group."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

RUNTIME = Path("/runtime/train")
GIB = 1024**3
INITIAL_DISK_RESERVE = 25 * GIB
LIVE_DISK_RESERVE = 20 * GIB
MIN_RAM_AVAILABLE = 32 * GIB
INITIAL_GPU_FREE_MIB = int(os.environ.get("TRAIN_MIN_GPU_FREE_MIB", str(60 * 1024)))
LIVE_GPU_HEADROOM_MIB = int(os.environ.get("TRAIN_LIVE_GPU_HEADROOM_MIB", str(4 * 1024)))


def gpu_free_mib() -> int:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
    ).strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, got {len(rows)}")
    return int(rows[0])


def ensure_runtime_dirs() -> None:
    for rel in (
        "home",
        "logs",
        "outputs",
        "merged",
        "cache/modelscope",
        "cache/huggingface",
        "cache/xdg",
        "cache/torch-extensions",
        "cache/triton",
        "cache/cuda",
        "cache/inductor",
        "cache/tmp",
    ):
        (RUNTIME / rel).mkdir(parents=True, exist_ok=True)


def ensure_budget(initial: bool) -> None:
    disk_free = shutil.disk_usage(RUNTIME).free
    disk_floor = INITIAL_DISK_RESERVE if initial else LIVE_DISK_RESERVE
    if disk_free < disk_floor:
        raise RuntimeError(
            f"disk free {disk_free / GIB:.2f} GiB < {disk_floor / GIB:.0f} GiB safety floor"
        )

    free_mib = gpu_free_mib()
    gpu_floor = INITIAL_GPU_FREE_MIB if initial else LIVE_GPU_HEADROOM_MIB
    if free_mib < gpu_floor:
        raise RuntimeError(
            f"GPU free {free_mib} MiB < {gpu_floor} MiB ({'startup' if initial else 'live'})"
        )

    if initial:
        mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        avail = int(mem["MemAvailable"].split()[0]) * 1024
        if avail < MIN_RAM_AVAILABLE:
            raise RuntimeError(
                f"host MemAvailable {avail / GIB:.1f} GiB < {MIN_RAM_AVAILABLE / GIB:.0f} GiB safety threshold"
            )
        print(
            f"[train-guard] GPU free {free_mib} MiB; disk free {disk_free / GIB:.2f} GiB; "
            f"host RAM available {avail / GIB:.1f} GiB",
            flush=True,
        )


def stop_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def main(argv: list[str]) -> int:
    if not argv:
        raise SystemExit("Usage: guard.py <command> [args...]")

    ensure_runtime_dirs()
    ensure_budget(initial=True)

    child = subprocess.Popen(argv, start_new_session=True)

    def handle_term(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_term)
    try:
        while True:
            try:
                return child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                ensure_budget(initial=False)
    finally:
        stop_group(child)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
