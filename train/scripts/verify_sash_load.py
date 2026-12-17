"""Verify that a merged BF16 checkpoint loads cleanly into SASH's SM90 engine (including ViT and MTP)."""

import os
from pathlib import Path
import sys

import torch


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: verify_sash_load.py <merged_model_dir>")
    model_dir = Path(sys.argv[1]).resolve()
    if not (model_dir / "config.json").is_file():
        raise SystemExit(f"No config.json in {model_dir}")

    # sash/engine.py reads MODEL_PATH at import time to derive geometry.
    os.environ["MODEL_PATH"] = str(model_dir)
    os.environ.setdefault("KV_CACHE_DTYPE", "fp8")
    os.environ.setdefault("TP_SIZE", "1")

    from sash import engine

    print(f"[verify-sash] Loading weights from {model_dir} ...", flush=True)
    w = engine.load_weights(str(model_dir))
    assert w.vit is not None, "ViT weights missing"
    assert w.mtp is not None and w.mtp.fc_fp8 is not None, "MTP weights missing"
    assert len(w.layers) == 32, f"Expected 32 layers, got {len(w.layers)}"
    alloc_gib = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"[OK] SASH engine.load_weights succeeded: layers={len(w.layers)}, "
        f"vit=loaded, mtp=loaded, cuda_allocated={alloc_gib:.2f} GiB",
        flush=True,
    )
    del w
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
