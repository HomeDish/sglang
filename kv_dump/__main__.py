"""
Entry: python -m kv_dump -- same argv as `python -m sglang.launch_server`.

Call after installing hooks when SGLANG_KV_DUMP is enabled.
"""

from __future__ import annotations

import os
import sys
import warnings


def main() -> None:
    if os.environ.get("SGLANG_KV_DUMP", "").lower() in ("1", "true", "yes", "on"):
        from kv_dump.install import install

        install()

    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    from sglang.srt.utils.common import suppress_noisy_warnings

    suppress_noisy_warnings()

    warnings.warn(
        "'python -m kv_dump' wraps sglang.launch_server with optional KV hooks.\n"
        "  Prefer: SGLANG_KV_DUMP=1 python -m kv_dump --model-path ...",
        UserWarning,
        stacklevel=1,
    )

    load_plugins()
    server_args = prepare_server_args(sys.argv[1:])

    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
