"""Merge an ms-swift LoRA adapter into a SASH-compatible BF16 checkpoint.

transformers==5.14.1's Qwen3_5ForConditionalGeneration ignores `^mtp.*` weights on
load, so `swift export --merge_lora` drops all 15 MTP tensors required by
`sash/engine.py`. This script merges the adapter, restores the exact `mtp.*`
tensors and companion files from the base checkpoint, updates the safetensors
index, and asserts 100% key/shape/dtype parity with the base checkpoint.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from safetensors import safe_open
from safetensors.torch import save_file

COMPANION_FILES = (
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
)


def inspect_safetensors_dir(model_dir: Path) -> dict[str, tuple[tuple[int, ...], str, int]]:
    """Return {tensor_name: (shape, dtype_str, nbytes)} across all *.safetensors."""
    meta: dict[str, tuple[tuple[int, ...], str, int]] = {}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No *.safetensors files found in {model_dir}")
    dtype_bytes = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4,
        "I64": 8, "U64": 8, "F64": 8,
    }
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if key in meta:
                    raise RuntimeError(f"Duplicate tensor key {key!r} across shards in {model_dir}")
                sl = sf.get_slice(key)
                shape = tuple(sl.get_shape())
                dtype = str(sl.get_dtype())
                numel = 1
                for dim in shape:
                    numel *= dim
                nbytes = numel * dtype_bytes.get(dtype, 2)
                meta[key] = (shape, dtype, nbytes)
    return meta


def load_mtp_tensors(base_dir: Path) -> dict:
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            if k.startswith("mtp."):
                shard_to_keys.setdefault(shard, []).append(k)
        tensors = {}
        for shard, keys in shard_to_keys.items():
            with safe_open(str(base_dir / shard), framework="pt", device="cpu") as sf:
                for k in keys:
                    tensors[k] = sf.get_tensor(k)
        return tensors

    tensors = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith("mtp."):
                    tensors[k] = sf.get_tensor(k)
    return tensors


def restore_mtp_and_index(base_dir: Path, out_dir: Path) -> int:
    existing = inspect_safetensors_dir(out_dir)
    mtp_tensors = load_mtp_tensors(base_dir)
    if not mtp_tensors:
        raise RuntimeError(f"Base checkpoint {base_dir} contains no mtp.* tensors")

    missing_mtp = {k: v for k, v in mtp_tensors.items() if k not in existing}
    if not missing_mtp:
        print(f"[merge] All {len(mtp_tensors)} mtp.* tensors already present.", flush=True)
        return 0

    mtp_shard_name = "model-mtp.safetensors"
    save_file(missing_mtp, str(out_dir / mtp_shard_name), metadata={"format": "pt"})
    mtp_bytes = sum(t.numel() * t.element_size() for t in missing_mtp.values())

    index_path = out_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.setdefault("weight_map", {})
        for k in sorted(missing_mtp):
            weight_map[k] = mtp_shard_name
        meta = index_data.setdefault("metadata", {})
        if "total_size" in meta:
            meta["total_size"] = int(meta["total_size"]) + mtp_bytes
        else:
            meta["total_size"] = sum(v[2] for v in existing.values()) + mtp_bytes
    else:
        single = out_dir / "model.safetensors"
        if not single.is_file():
            raise RuntimeError(f"Expected model.safetensors or index.json in {out_dir}")
        weight_map = {k: single.name for k in sorted(existing)}
        for k in sorted(missing_mtp):
            weight_map[k] = mtp_shard_name
        index_data = {
            "metadata": {"total_size": sum(v[2] for v in existing.values()) + mtp_bytes},
            "weight_map": weight_map,
        }
    index_path.write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")
    print(
        f"[merge] Restored {len(missing_mtp)} mtp.* tensors ({mtp_bytes / 1024**2:.1f} MiB) -> {mtp_shard_name}",
        flush=True,
    )
    return len(missing_mtp)


def restore_companions_and_config(base_dir: Path, out_dir: Path) -> None:
    # Always preserve the exact Lumine2 chat_template.jinja (add_non_thinking_prefix=False)
    for fname in COMPANION_FILES:
        src = base_dir / fname
        dst = out_dir / fname
        if src.is_file() and (fname == "chat_template.jinja" or not dst.is_file()):
            shutil.copy2(src, dst)

    base_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    out_cfg_path = out_dir / "config.json"
    out_cfg = json.loads(out_cfg_path.read_text(encoding="utf-8"))
    base_tc = base_cfg.get("text_config", {})
    out_tc = out_cfg.setdefault("text_config", {})
    for key in ("mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        if key in base_tc and key not in out_tc:
            out_tc[key] = base_tc[key]
    out_cfg_path.write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")


def verify_parity(base_dir: Path, out_dir: Path) -> None:
    base_meta = inspect_safetensors_dir(base_dir)
    out_meta = inspect_safetensors_dir(out_dir)

    missing = sorted(set(base_meta) - set(out_meta))
    extra = sorted(set(out_meta) - set(base_meta))
    if missing or extra:
        raise RuntimeError(
            f"Tensor key mismatch vs base checkpoint! missing={missing[:10]} (total {len(missing)}), "
            f"extra={extra[:10]} (total {len(extra)})"
        )

    mismatches = []
    for k in sorted(base_meta):
        b_shape, b_dtype, _ = base_meta[k]
        o_shape, o_dtype, _ = out_meta[k]
        if b_shape != o_shape or b_dtype != o_dtype:
            mismatches.append((k, (b_shape, b_dtype), (o_shape, o_dtype)))
    if mismatches:
        raise RuntimeError(f"Tensor shape/dtype mismatch (first 5): {mismatches[:5]}")

    for fname in ("config.json", *COMPANION_FILES):
        if not (out_dir / fname).is_file():
            raise RuntimeError(f"Missing required companion file in merged output: {fname}")

    mtp_count = sum(1 for k in out_meta if k.startswith("mtp."))
    total_gib = sum(v[2] for v in out_meta.values()) / (1024**3)
    print(
        f"[OK] SASH parity verified: {len(out_meta)} tensors (incl. {mtp_count} mtp.*), "
        f"{total_gib:.2f} GiB total, exact key/shape/dtype match with {base_dir}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(os.environ.get("MODEL_PATH", "/models")))
    parser.add_argument("--adapter", type=Path, required=True, help="Trained ms-swift LoRA checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="Target merged BF16 directory (must not be --base)")
    parser.add_argument("--force", action="store_true", help="Remove existing --output directory before exporting")
    args = parser.parse_args()

    base_dir = args.base.resolve()
    adapter_dir = args.adapter.resolve()
    out_dir = args.output.resolve()

    if out_dir == base_dir or base_dir in out_dir.parents:
        raise SystemExit(f"Refusing to write merged checkpoint into protected base path: {out_dir}")
    if not adapter_dir.is_dir():
        raise SystemExit(f"Adapter directory does not exist: {adapter_dir}")
    if out_dir.exists():
        if not args.force:
            raise SystemExit(f"Output directory already exists: {out_dir} (pass --force to replace)")
        shutil.rmtree(out_dir)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/opt/venv/bin/swift",
        "export",
        "--model", str(base_dir),
        "--model_type", "qwen3_5",
        "--template", "qwen3_5",
        "--adapters", str(adapter_dir),
        "--merge_lora", "true",
        "--torch_dtype", "bfloat16",
        "--safe_serialization", "true",
        "--output_dir", str(out_dir),
    ]
    print("[merge] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    restore_mtp_and_index(base_dir, out_dir)
    restore_companions_and_config(base_dir, out_dir)
    verify_parity(base_dir, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
