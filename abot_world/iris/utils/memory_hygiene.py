"""Process-wide CPU RAM hygiene for Iris (Docker/WSL friendly).

Every way Iris starts (PLAY.bat -> docker compose, a plain ``docker run``, or
``python web_client/app.py`` typed inside the container) goes through
``prepare_process()`` so the same safe defaults always apply:

* ``MALLOC_ARENA_MAX=2``   - glibc otherwise keeps up to 8 x CPU-count malloc arenas
  (256 on a 32-thread CPU). Freed checkpoint/loader buffers stay parked in them, so
  RSS never drops after loading. Set in the environment for child processes and,
  because glibc reads the variable only at start-up, also applied live with
  ``mallopt(M_ARENA_MAX)``.
* ``TORCHINDUCTOR_COMPILE_THREADS=4`` - torch._inductor sizes its compile-worker pool
  from the CPU count (32 on this PC -> ``compile_worker --workers=32``). Each worker is
  a full Python+torch process; 32 of them cost several GB of RAM for no benefit here.

``trim_cpu_memory()`` is called between every pipeline-loading stage, after a
world reset and at the end of each session: ``gc.collect()`` + ``malloc_trim(0)``
(hands freed heap pages back to the OS) + ``torch.cuda.empty_cache()``.

``install_exit_cleanup()`` makes SIGTERM (``docker stop``) / SIGINT run the
normal shutdown path and shut down the inductor compile workers, so nothing is
left behind holding RAM or VRAM.

This module must stay importable without torch (it is imported before torch).
"""
from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import gc
import os
import signal
import sys
import threading

DEFAULT_ENV = {
    # Keep glibc from parking freed memory in dozens of per-thread arenas.
    "MALLOC_ARENA_MAX": "2",
    # Cap torch._inductor's compile-worker pool (default = CPU count = 32).
    "TORCHINDUCTOR_COMPILE_THREADS": "4",
}

_M_ARENA_MAX = -8  # glibc mallopt() parameter number for M_ARENA_MAX

_libc = None
_libc_checked = False
_prepared = False
_exit_installed = False
_exit_lock = threading.Lock()
_cleanup_done = False


def _get_libc():
    """Return glibc (for malloc_trim / mallopt) or None on non-glibc platforms."""
    global _libc, _libc_checked
    if _libc_checked:
        return _libc
    _libc_checked = True
    if not sys.platform.startswith("linux"):
        return None
    for name in ("libc.so.6", ctypes.util.find_library("c")):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "malloc_trim"):
                _libc = lib
                break
        except OSError:
            continue
    return _libc


def configure_process_env(environ=None) -> dict:
    """Set the RAM-safe defaults without overriding values the user already set.

    Returns the variables that were applied by this call.
    """
    environ = os.environ if environ is None else environ
    applied = {}
    for key, value in DEFAULT_ENV.items():
        if not str(environ.get(key, "")).strip():
            environ[key] = value
            applied[key] = value
    return applied


def apply_malloc_tuning(environ=None) -> bool:
    """Apply MALLOC_ARENA_MAX to the running process via mallopt (glibc only)."""
    environ = os.environ if environ is None else environ
    lib = _get_libc()
    if lib is None or not hasattr(lib, "mallopt"):
        return False
    try:
        arenas = int(environ.get("MALLOC_ARENA_MAX") or DEFAULT_ENV["MALLOC_ARENA_MAX"])
    except ValueError:
        return False
    try:
        return bool(lib.mallopt(_M_ARENA_MAX, arenas))
    except Exception:
        return False


def prepare_process(environ=None) -> dict:
    """Run once at start-up, before torch is imported. Safe to call many times."""
    global _prepared
    applied = configure_process_env(environ)
    if not _prepared:
        _prepared = True
        apply_malloc_tuning(environ)
    return applied


def malloc_trim() -> bool:
    """Return free heap pages to the OS (glibc ``malloc_trim(0)``)."""
    lib = _get_libc()
    if lib is None:
        return False
    try:
        return bool(lib.malloc_trim(0))
    except Exception:
        return False


def trim_cpu_memory(cuda: bool = True) -> None:
    """gc.collect + malloc_trim(0) (+ torch.cuda.empty_cache if torch is loaded)."""
    gc.collect()
    malloc_trim()
    if cuda:
        torch = sys.modules.get("torch")  # never import torch from here
        if torch is not None:
            try:
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def _read_kib(path: str, keys) -> dict:
    out = {}
    try:
        with open(path, "r", encoding="ascii", errors="ignore") as fh:
            for line in fh:
                name, _, rest = line.partition(":")
                if name in keys:
                    out[name] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return out


def memory_stats() -> dict:
    """Process RSS/swap and machine RAM/swap in MiB (Linux; empty dict elsewhere)."""
    proc = _read_kib("/proc/self/status", ("VmRSS", "VmSwap", "VmHWM"))
    host = _read_kib("/proc/meminfo", ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"))
    if not proc and not host:
        return {}
    mib = lambda k: round(k / 1024)  # noqa: E731
    stats = {
        "rss_mib": mib(proc.get("VmRSS", 0)),
        "peak_rss_mib": mib(proc.get("VmHWM", 0)),
        "swap_mib": mib(proc.get("VmSwap", 0)),
    }
    if host:
        stats["host_avail_mib"] = mib(host.get("MemAvailable", 0))
        stats["host_swap_used_mib"] = mib(host.get("SwapTotal", 0) - host.get("SwapFree", 0))
    return stats


def log_memory(stage: str) -> dict:
    stats = memory_stats()
    if stats:
        line = (f"[MEM] {stage}: rss={stats['rss_mib']} MiB (peak {stats['peak_rss_mib']}), "
                f"proc swap={stats['swap_mib']} MiB")
        if "host_avail_mib" in stats:
            line += (f", machine free={stats['host_avail_mib']} MiB, "
                     f"machine swap used={stats['host_swap_used_mib']} MiB")
        print(line, flush=True)
    return stats


def release_stage(stage: str, cuda: bool = True) -> dict:
    """Trim memory after a loading stage and log where RAM stands."""
    trim_cpu_memory(cuda=cuda)
    return log_memory(stage)


def _shutdown_compile_workers() -> None:
    mod = sys.modules.get("torch._inductor.async_compile")
    fn = getattr(mod, "shutdown_compile_workers", None) if mod is not None else None
    if fn is not None:
        try:
            fn()
        except Exception:
            pass


def run_exit_cleanup() -> None:
    """Idempotent: stop inductor compile workers and trim memory."""
    global _cleanup_done
    with _exit_lock:
        if _cleanup_done:
            return
        _cleanup_done = True
    _shutdown_compile_workers()
    try:
        trim_cpu_memory(cuda=True)
    except Exception:
        pass


def _make_signal_handler(previous):
    def _handler(signum, frame):
        run_exit_cleanup()
        if callable(previous) and previous not in (signal.SIG_IGN, signal.SIG_DFL):
            return previous(signum, frame)
        # Turn SIGTERM (docker stop) into the same graceful path as Ctrl+C so the
        # app's ``finally`` shutdown (flush saves, stop threads) always runs.
        raise KeyboardInterrupt
    return _handler


def install_exit_cleanup() -> bool:
    """Register atexit + SIGTERM/SIGINT cleanup once (main thread only)."""
    global _exit_installed
    if _exit_installed:
        return True
    atexit.register(run_exit_cleanup)
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _make_signal_handler(signal.getsignal(sig)))
            except (ValueError, OSError):
                pass
    _exit_installed = True
    return True
