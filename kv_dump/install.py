"""
Install hook on ModelRunner._forward_raw (covers cuda graph replay + eager).
"""

from __future__ import annotations

import functools
import logging
import os
import sys
from typing import Any, Callable, Optional

logger = logging.getLogger("kv_dump")

_orig_raw: Optional[Callable[..., Any]] = None
_patched = False


def install() -> None:
    global _orig_raw, _patched
    if _patched:
        return

    from sglang.srt.model_executor import model_runner as mr

    cls = mr.ModelRunner
    _orig_raw = cls._forward_raw

    @functools.wraps(_orig_raw)
    def _wrap_raw(self, *args: Any, **kwargs: Any):
        print("[kv_dump] _forward_raw enter", os.getpid(), flush=True, file=sys.stderr)
        out = _orig_raw(self, *args, **kwargs)
        fb = args[0] if args else kwargs.get("forward_batch")
        if fb is not None:
            phase = "extend"
            mode = getattr(fb, "forward_mode", None)
            if mode is not None:
                try:
                    if mode.is_decode():
                        phase = "decode"
                except Exception:
                    phase = "extend"
            from kv_dump.writer import maybe_dump_after_forward

            maybe_dump_after_forward(self, fb, phase)
        return out

    cls._forward_raw = _wrap_raw
    _patched = True
    logger.warning(
        "kv_dump: patched ModelRunner._forward_raw (SGLANG_KV_DUMP=%s)",
        os.environ.get("SGLANG_KV_DUMP", ""),
    )
