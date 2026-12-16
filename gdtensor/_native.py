"""On-demand C++17 C-API accelerator loader for gdtensor.

Zero external build dependencies: compiles ``gdtensor/_csrc/fast_ops.cpp``
once against Python's own ``<Python.h>`` headers using the system C++ compiler
and falls back transparently to pure Python if disabled or unavailable.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

_LOADED: Optional[ModuleType] = None
_TRIED_LOAD = False
_BOUND_CONN = False


def _cache_dir() -> Path:
    custom = os.environ.get("GDTENSOR_CPP_CACHE_DIR")
    if custom:
        path = Path(custom)
        path.mkdir(parents=True, exist_ok=True)
        return path
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    candidate = base / "gdtensor"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / f"gdtensor_cpp_{os.getuid()}"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _find_cxx() -> Optional[str]:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        found = shutil.which(env_cxx)
        if found:
            return found
    for name in ("c++", "g++", "clang++"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _try_load(so_path: Path) -> Optional[ModuleType]:
    if not so_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_gdtensor_cpp", str(so_path))
    if spec is None or spec.loader is None:
        return None
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except OSError:
        return None


def _compile_so(cxx: str, inc_dir: str, src_path: Path, so_path: Path) -> None:
    tmp_so = so_path.parent / f".tmp_{os.getpid()}_{so_path.name}"
    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-shared",
        "-fPIC",
        "-DPY_SSIZE_T_CLEAN",
        f"-I{inc_dir}",
    ]
    if sys.platform == "darwin":
        cmd.extend(["-undefined", "dynamic_lookup"])
    else:
        cmd.append("-fvisibility=hidden")
    cmd.extend([str(src_path), "-o", str(tmp_so)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        if os.environ.get("GDTENSOR_REQUIRE_CPP") == "1":
            raise RuntimeError(
                f"gdtensor C++ compilation failed:\n{proc.stderr}\n{proc.stdout}"
            )
        return
    os.replace(tmp_so, so_path)


def _ensure_compiled(
    cxx: str, inc_dir: str, src_path: Path, so_path: Path
) -> Optional[ModuleType]:
    if _try_load(so_path) is None:
        _compile_so(cxx, inc_dir, src_path, so_path)
    return _try_load(so_path)


def _build_with_lock(
    cxx: str, inc_dir: str, src_path: Path, cache: Path, abi: str, filename: str
) -> Optional[ModuleType]:
    so_path = cache / filename
    lock_path = cache / f".lock_{abi}"
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            return _ensure_compiled(cxx, inc_dir, src_path, so_path)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _build_and_load() -> Optional[ModuleType]:
    if os.environ.get("GDTENSOR_DISABLE_CPP") == "1":
        return None
    src_path = Path(__file__).resolve().parent / "_csrc" / "fast_ops.cpp"
    if not src_path.is_file():
        return None
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
    abi = (
        f"py{sys.version_info.major}{sys.version_info.minor}"
        f"_{sys.platform}_{os.uname().machine}_{digest}"
    )
    filename = f"_gdtensor_cpp_{abi}{ext_suffix}"

    prebuilt = Path(__file__).resolve().parent / "internal" / filename
    loaded = _try_load(prebuilt)
    if loaded is not None:
        return loaded

    cache = _cache_dir()
    loaded = _try_load(cache / filename)
    if loaded is not None:
        return loaded

    cxx = _find_cxx()
    inc_dir = sysconfig.get_paths().get("include", "")
    has_header = bool(inc_dir) and Path(inc_dir, "Python.h").is_file()
    if cxx is None or not has_header:
        if os.environ.get("GDTENSOR_REQUIRE_CPP") == "1":
            raise RuntimeError(
                f"Cannot build gdtensor C++ extension: cxx={cxx!r}, Python.h={has_header}"
            )
        return None
    return _build_with_lock(cxx, inc_dir, src_path, cache, abi, filename)


def get_cpp() -> Optional[Any]:
    """Return compiled C++ accelerator module, or None if unavailable."""
    global _LOADED, _TRIED_LOAD
    if not _TRIED_LOAD:
        _TRIED_LOAD = True
        _LOADED = _build_and_load()
    return _LOADED


def bind_conn_types(
    ownership_cls: Any, fail_cls: Any, invalid_cls: Any, not_found_cls: Any
) -> Optional[Any]:
    """Bind gdtensor_conn helper and exception types to the C++ extension."""
    global _BOUND_CONN
    from .internal._native import bind_core_types

    mod = bind_core_types()
    if mod is None:
        return None
    if not _BOUND_CONN:
        mod.bind_types(
            {
                "Ownership": ownership_cls,
                "ConnFail": fail_cls,
                "ConnInvalidArgumentError": invalid_cls,
                "ConnNotFoundError": not_found_cls,
            }
        )
        _BOUND_CONN = True
    return mod
