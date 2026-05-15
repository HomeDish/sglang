"""
Dump logic: runs after extend/decode forward when SGLANG_KV_DUMP is truthy.

Env:
  SGLANG_KV_DUMP          1/true/yes to enable hooks (must be set before import side-effects).
  SGLANG_KV_DUMP_DIR      output directory (default /tmp/sglang_kv_dump).
  SGLANG_KV_DUMP_MODE     extend | decode | both (default extend).
  SGLANG_KV_DUMP_MAX_STEPS  max dumps per phase; use 0 for unlimited (dangerous for disk).
  SGLANG_KV_DUMP_MAX_INDICES max token indices per dump for get_cpu_copy (default 256).
  SGLANG_KV_DUMP_FULL     if 1, run get_cpu_copy (large); else metadata-only (default 0).

  SGLANG_KV_DUMP_BUNDLE       if 1, also append each stem into one zip (see BUNDLE_PATH).
  SGLANG_KV_DUMP_BUNDLE_PATH  default: <DIR>/kv_dump_bundle.zip
  SGLANG_KV_DUMP_BUNDLE_ONLY  if 1, only keep the zip (delete per-stem loose files after append).

When FULL=1, each stem normally produces:
  - {stem}_meta.json
  - {stem}_out_cache_loc.pt
  - {stem}_kv_cpu.pt

In bundle zip, entries are stored as: {stem}/meta.json, {stem}/out_cache_loc.pt, {stem}/kv_cpu.pt
(zip uses ZIP_STORED so you can compress the whole archive externally without double-compression penalty).
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import zipfile
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger("kv_dump")

_state: dict[str, int] = {"extend": 0, "decode": 0}


def _truthy(v: Optional[str]) -> bool:
    if v is None:
        return False
    return v.lower() in ("1", "true", "yes", "on")


def _mode_ok(phase: str) -> bool:
    mode = os.environ.get("SGLANG_KV_DUMP_MODE", "extend").lower().strip()
    if mode == "both":
        return True
    return mode == phase


def _token_count(fb: Any) -> int:
    if getattr(fb, "input_ids", None) is None:
        return int(getattr(fb, "batch_size", 1) or 1)
    return int(fb.input_ids.shape[0])


def _append_bundle(
    bundle_path: Path,
    stem: str,
    meta_path: Path,
    idx_path: Path,
    kv_path: Optional[Path],
) -> None:
    """Append stem artifacts into one zip. Uses a flock so concurrent writers stay ordered."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = bundle_path.with_suffix(bundle_path.suffix + ".lock")
    lock_path.touch(exist_ok=True)
    with open(lock_path, "a+b") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            with zipfile.ZipFile(
                bundle_path,
                "a",
                compression=zipfile.ZIP_STORED,
                allowZip64=True,
            ) as zf:
                zf.write(meta_path, arcname=f"{stem}/meta.json")
                zf.write(idx_path, arcname=f"{stem}/out_cache_loc.pt")
                if kv_path is not None and kv_path.exists():
                    zf.write(kv_path, arcname=f"{stem}/kv_cpu.pt")
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def maybe_dump_after_forward(model_runner: Any, forward_batch: Any, phase: str) -> None:
    if not _truthy(os.environ.get("SGLANG_KV_DUMP_FULL")):
        try:
            hb = Path(os.environ.get("SGLANG_KV_DUMP_DIR", "/tmp/sglang_kv_dump")) / "hook_heartbeat.log"
            hb.parent.mkdir(parents=True, exist_ok=True)
            with hb.open("a", encoding="utf-8") as f:
                f.write(f"enter {phase}\n")
        except Exception:
            pass
    if not _truthy(os.environ.get("SGLANG_KV_DUMP")):
        return
    if not _mode_ok(phase):
        return

    _ms_raw = os.environ.get("SGLANG_KV_DUMP_MAX_STEPS", "2").strip()
    max_steps = int(_ms_raw) if _ms_raw else 2
    _state[phase] += 1
    if max_steps > 0 and _state[phase] > max_steps:
        return

    out_dir = Path(os.environ.get("SGLANG_KV_DUMP_DIR", "/tmp/sglang_kv_dump"))
    out_dir.mkdir(parents=True, exist_ok=True)

    nt = _token_count(forward_batch)
    loc = forward_batch.out_cache_loc
    if loc is None or loc.numel() == 0:
        logger.info("kv_dump: skip phase=%s (no out_cache_loc)", phase)
        return

    cap = int(os.environ.get("SGLANG_KV_DUMP_MAX_INDICES", "256"))
    idx = loc[:nt].detach().contiguous()
    if idx.numel() > cap:
        idx = idx[:cap]

    meta = {
        "phase": phase,
        "step": _state[phase],
        "token_count": nt,
        "index_shape": list(idx.shape),
        "index_dtype": str(idx.dtype),
        "seq_lens_sum": getattr(forward_batch, "seq_lens_sum", None),
        "batch_size": getattr(forward_batch, "batch_size", None),
        "kv_cpu_format": "torch.save(pool.get_cpu_copy(idx)) when SGLANG_KV_DUMP_FULL=1",
    }

    stem = f"{phase}_{_state[phase]:08d}"
    meta_path = out_dir / f"{stem}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    idx_path = out_dir / f"{stem}_out_cache_loc.pt"
    torch.save(idx.cpu(), idx_path)

    pool = getattr(model_runner, "token_to_kv_pool", None)
    full = _truthy(os.environ.get("SGLANG_KV_DUMP_FULL"))
    kv_path_out: Optional[Path] = None
    kv_written = False
    if full and pool is not None and hasattr(pool, "get_cpu_copy"):
        kv_path_out = out_dir / f"{stem}_kv_cpu.pt"
        try:
            kv_cpu = pool.get_cpu_copy(idx)
            torch.save(kv_cpu, kv_path_out)
            kv_written = True
        except Exception as e:
            logger.exception("kv_dump: get_cpu_copy failed: %s", e)
            kv_path_out = None
    elif not full:
        logger.info(
            "kv_dump: wrote %s (metadata + indices only; set SGLANG_KV_DUMP_FULL=1 for tensors)",
            stem,
        )
    elif pool is None:
        logger.info("kv_dump: no token_to_kv_pool on runner")
    else:
        logger.info("kv_dump: pool has no get_cpu_copy; skipped tensor dump")

    bundle = _truthy(os.environ.get("SGLANG_KV_DUMP_BUNDLE"))
    if bundle:
        bundle_path = Path(
            os.environ.get(
                "SGLANG_KV_DUMP_BUNDLE_PATH",
                str(out_dir / "kv_dump_bundle.zip"),
            )
        )
        try:
            _append_bundle(
                bundle_path,
                stem,
                meta_path,
                idx_path,
                kv_path_out if kv_written else None,
            )
        except Exception:
            logger.exception("kv_dump: bundle append failed for stem=%s", stem)
        if _truthy(os.environ.get("SGLANG_KV_DUMP_BUNDLE_ONLY", "0")):
            try:
                meta_path.unlink(missing_ok=True)
                idx_path.unlink(missing_ok=True)
                if kv_written and kv_path_out is not None:
                    kv_path_out.unlink(missing_ok=True)
            except OSError:
                logger.exception("kv_dump: failed to remove loose files for stem=%s", stem)
