#!/usr/bin/env python3
"""Per-tensor symmetric int4 quantization (packed nibbles) for kv_cpu.pt."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

INT4_MAX = 7  # symmetric signed int4: [-7, 7]


def quantize_tensor_int4(t: torch.Tensor) -> tuple[np.ndarray, np.float32]:
    x = t.float()
    amax = float(x.abs().max())
    if amax < 1e-8:
        scale = np.float32(1.0)
        q = np.zeros(t.shape, dtype=np.int8)
    else:
        scale = np.float32(amax / float(INT4_MAX))
        q = (
            torch.round(x / float(scale))
            .clamp(-INT4_MAX, INT4_MAX)
            .to(torch.int8)
            .cpu()
            .numpy()
        )
    # map [-8,7] signed nibble -> [0,15] for packing
    flat = q.reshape(-1).astype(np.int16)
    nibbles = ((flat + 8) & 15).astype(np.uint8)
    if nibbles.size % 2 == 1:
        nibbles = np.concatenate([nibbles, np.zeros(1, dtype=np.uint8)])
    packed = (nibbles[0::2] << 4) | nibbles[1::2]
    return packed, scale


def walk_quantize(obj, meta: list[dict], arrays: dict[str, np.ndarray]) -> None:
    if torch.is_tensor(obj):
        packed, scale = quantize_tensor_int4(obj)
        idx = len(meta)
        name = f"t{idx:04d}"
        meta.append(
            {
                "name": name,
                "shape": list(obj.shape),
                "orig_dtype": str(obj.dtype),
                "quant": "int4_packed",
            }
        )
        arrays[f"{name}_q"] = packed
        arrays[f"{name}_scale"] = np.asarray(scale, dtype=np.float32)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            walk_quantize(item, meta, arrays)


def convert_one(src: Path, dst_dir: Path) -> tuple[int, int]:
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
    out_root = Path(os.environ.get("OUT_ROOT", "/data/kv_quant_int4"))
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

    print("=== QUANT DONE (run host zstd separately) ===")
    print(f"files_converted {len(files)}")
    print(f"kv_cpu_raw_bytes {raw_total}")
    print(f"quant_out_bytes {quant_total}")
    print(f"quant_vs_kv_cpu {quant_total/max(raw_total,1):.4f}")
    print(f"out_root {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
