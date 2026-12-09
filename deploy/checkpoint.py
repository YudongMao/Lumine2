"""Fetch and verify the pinned LumineResearch/Lumine2 checkpoint without a second 18 GiB cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import http.client
import os
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request

REVISION = "64536d015fde3c5b519b05b314ada4c64beb646f"
# Hugging Face /api/models/LumineResearch/Lumine2/revision/<revision>?blobs=true
# Small files use their Git blob IDs; LFS files use the SHA-256 of their contents.
FILES = {
    "config.json": (2855, "aa7effec45b5cfe7a729c14b364766d129b8ca83"),
    "chat_template.jinja": (8106, "bc9f90c4f0c5f0e8d47db61474d0e2d5952dd98c"),
    "model.safetensors.index.json": (70357, "334a406b848fb6ecbc3a8286c71506d97f4e2e95"),
    "preprocessor_config.json": (390, "2ea84a437d448ff71b08df68fdd949d5cc4ebb64"),
    "processor_config.json": (1191, "33818c7f9e991ad735fd240209f4fa73e6c28c50"),
    "tokenizer_config.json": (1313, "209a6f89cc83989746f2f62c7c089e5a9f068115"),
    "tokenizer.json": (19990286, "bd6aa6dce11e0844755bdf84cc448b2e8eeb54c605e6b22eaceb565aacf96524"),
    "model-00001-of-00004.safetensors": (4911674496, "b31664ea80b74bef833009a542d0a29508d7126d60023ed552eb2edb4c568432"),
    "model-00002-of-00004.safetensors": (4954211152, "4ee9f9620faca49f55dca2c1d8ddba381564a1551e3cecebfa9136aa1777f7f9"),
    "model-00003-of-00004.safetensors": (4988356912, "f4d09e8feb6b9f48ea31aeb772d75243fba04efea0806b6e2b3b42b676ee2a84"),
    "model-00004-of-00004.safetensors": (4452061304, "96aade7bae4b664e662381a864336acf11cac2d7af452966e51ffdde3ff4c328"),
}
GIB = 1024**3
BLOCK = 4 * 1024**2


def valid(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as src:
        for block in iter(lambda: src.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest() == digest


def fetch(root, name, size, digest, endpoint):
    dest = root / name
    if dest.exists():
        if not valid(dest, size, digest):
            raise ValueError(f"{dest}: checksum mismatch in existing checkpoint")
        return
    part = root / (name + ".part")
    url = f"{endpoint}/LumineResearch/Lumine2/resolve/{REVISION}/{name}?download=true"
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        print(f"{name}: {offset:,}/{size:,} bytes (attempt {attempt+1})", flush=True)
        try:
            if offset < size:
                headers = {"User-Agent": "lumine2-deploy/1.0", "Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as src:
                    if src.status == 206:
                        if not src.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("unexpected HTTP Content-Range")
                    elif src.status == 200:
                        offset = 0  # CDN without range support: safely restart only this file.
                    else:
                        raise OSError(f"unexpected HTTP {src.status}")
                    written = offset
                    with part.open("ab" if offset else "wb") as out:
                        for block in iter(lambda: src.read(BLOCK), b""):
                            if written + len(block) > size:
                                raise ValueError(f"oversized response for {name}")
                            if shutil.disk_usage(root).free < 20 * GIB + len(block) + 128 * 1024**2:
                                raise ValueError("stopping download to preserve 20 GiB disk reserve")
                            out.write(block)
                            written += len(block)
            if valid(part, size, digest):
                part.replace(dest)
                return
            if part.exists() and part.stat().st_size >= size:
                part.unlink()
            raise OSError(f"incomplete or mismatching response for {name}")
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 3:
                raise
            print(f"{type(exc).__name__}: {exc}; retrying", flush=True)
            time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("/models"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    root = args.dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        if not endpoint.startswith("https://"):
            raise ValueError("use an HTTPS model endpoint")
        if not args.verify:
            present = sum(
                min(n, f.stat().st_size)
                for k, (n, _) in FILES.items()
                for f in [root / k if (root / k).is_file() else root / (k + ".part")]
                if f.is_file()
            )
            required = sum(n for n, _ in FILES.values()) - present + 20 * GIB
            if shutil.disk_usage(root).free < max(required, 45 * GIB if not present else 0):
                raise SystemExit("insufficient free disk for checkpoint and 20 GiB reserve")
        if args.verify:
            for name, (size, digest) in FILES.items():
                if not valid(root / name, size, digest):
                    raise SystemExit(f"missing/invalid checkpoint file: {name}")
        else:
            def download(name):
                size, digest = FILES[name]
                fetch(root, name, size, digest, endpoint)

            for name in FILES:
                if not name.endswith(".safetensors"):
                    download(name)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(download, (k for k in FILES if k.endswith(".safetensors"))))
        marker = root / ".verified.tmp"
        marker.write_text(REVISION + "\n")
        marker.replace(root / ".verified")
        print(f"Verified LumineResearch/Lumine2@{REVISION} ({len(FILES)} files).", flush=True)


if __name__ == "__main__":
    main()
