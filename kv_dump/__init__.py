"""Optional KV-cache dump hooks for SGLang (monkeypatch, off by default)."""


def install():
    from kv_dump.install import install as _install

    return _install()


__all__ = ["install"]
