#!/usr/bin/env python3
"""Per-tensor symmetric int8 quantization for SGLang kv_cpu.pt, then tar+zstd."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def quantize_tensor(t: torch.Tensor) -> tuple[np.ndarray, np.float32]:
    x = t.float()
    amax = float(x.abs().max())
    if amax < 1e-8:
        scale = np.float32(1.0)
        q = np.zeros(t.shape, dtype=np.int8)
    else:
        scale = np.float32(amax / 127.0)
        q = torch.round(x / float(scale)).clamp(-127, 127).to(torch.int8).cpu().numpy()
    return q, scale


def walk_quantize(obj, meta: list[dict], arrays: dict[str, np.ndarray]) -> None:
    if torch.is_tensor(obj):
        q, scale = quantize_tensor(obj)
        idx = len(meta)
        name = f"t{idx:04d}"
        meta.append(
            {
                "name": name,
                "shape": list(obj.shape),
                "orig_dtype": str(obj.dtype),
            }
        )
        arrays[f"{name}_q"] = q
        arrays[f"{name}_scale"] = np.asarray(scale, dtype=np.float32)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            walk_quantize(item, meta, arrays)


def convert_one(src: Path, dst_dir: Path) -> tuple[int, int]:
    """Returns (raw_kv_bytes, quant_npz_bytes)."""
    obj = torch.load(src, map_location="cpu", weights_only=False)
    meta: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    walk_quantize(obj, meta, arrays)
    dst_dir.mkdir(parents=True, exist_ok=True)
    stem = src.parent.name
    meta_path = dst_dir / f"{stem}.meta.json"
    npz_path = dst_dir / f"{stem}.npz"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    np.savez(npz_path, **arrays)
    return src.stat().st_size, npz_path.stat().st_size + meta_path.stat().st_size


def main() -> int:
    src_root = Path(os.environ.get("SRC_ROOT", "/data/bundle_unpacked"))
    out_root = Path(os.environ.get("OUT_ROOT", "/data/kv_quant_int8"))
    limit = int(os.environ.get("LIMIT", "0"))

    files = sorted(src_root.glob("*/kv_cpu.pt"))
    if limit > 0:
        files = files[:limit]
    if not files:
        print("No kv_cpu.pt under", src_root, file=sys.stderr)
        return 1

    out_root.mkdir(parents=True, exist_ok=True)
    raw_total = 0
    quant_total = 0
    t0 = time.time()
    for i, src in enumerate(files, 1):
        raw_b, q_b = convert_one(src, out_root)
        raw_total += raw_b
        quant_total += q_b
        if i % 50 == 0 or i == len(files):
            elapsed = time.time() - t0
            print(
                f"progress {i}/{len(files)} raw={raw_total} quant={quant_total} "
                f"ratio={quant_total/max(raw_total,1):.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    # tar + zstd
    archive = out_root.parent / "kv_quant_int8.tar.zst"
    print("ZSTD_START", archive, flush=True)
    with subprocess.Popen(
        ["tar", "-C", str(out_root), "-cf", "-", "."],
        stdout=subprocess.PIPE,
    ) as tar_p:
        assert tar_p.stdout is not None
        subprocess.run(
            ["zstd", "-19", "-T0", "-f", "-o", str(archive)],
            stdin=tar_p.stdout,
            check=True,
        )
        tar_p.wait()
        if tar_p.returncode != 0:
            raise subprocess.CalledProcessError(tar_p.returncode, "tar")

    unpacked = int(
        subprocess.check_output(["du", "-sb", str(src_root)], text=True).split()[0]
    )
    quant_dir = int(subprocess.check_output(["du", "-sb", str(out_root)], text=True).split()[0])
    zst_size = archive.stat().st_size
    zip_path = out_root.parent / "kv_dump_bundle.zip"
    zip_size = zip_path.stat().st_size if zip_path.exists() else 0
    raw_zst = out_root.parent / "kv_dump_bundle.tar.zst"
    raw_zst_size = raw_zst.stat().st_size if raw_zst.exists() else 0

    print("=== SUMMARY ===")
    print(f"files_converted {len(files)}")
    print(f"kv_cpu_raw_bytes {raw_total}")
    print(f"quant_dir_bytes {quant_dir}")
    print(f"quant_vs_kv_cpu {quant_total/max(raw_total,1):.4f}")
    print(f"kv_quant_int8.tar.zst_bytes {zst_size}")
    print(f"zst_vs_unpacked {zst_size/unpacked:.4f}")
    print(f"kv_dump_bundle.tar.zst_bytes {raw_zst_size}")
    print(f"quant_zst_vs_raw_zst {zst_size/max(raw_zst_size,1):.4f}")
    if zip_size:
        print(f"zip_bytes {zip_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
