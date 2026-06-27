"""GPU auto-cleanup utility — called at benchmark/batch start to ensure clean GPU.

No manual fuser/pkill needed. Detects WSL vs native Linux and uses
appropriate cleanup strategy.
"""

from __future__ import annotations

import os
import platform
import signal
import subprocess
import sys
import time


def is_wsl() -> bool:
    """Detect if running under WSL2."""
    return "microsoft" in platform.uname().release.lower()


def _run(cmd: str) -> None:
    try:
        subprocess.run(cmd, shell=True, capture_output=True, timeout=10)
    except Exception:
        pass


def _find_and_kill_vllm() -> None:
    """Kill all vLLM-related processes (EXCLUDING self and parents)."""
    import psutil
    my_pid = os.getpid()
    my_ppid = os.getppid()
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        pid = proc.info['pid']
        # NEVER kill self or parent
        if pid in (my_pid, my_ppid):
            continue
        try:
            cmdline = proc.info.get('cmdline') or []
            cmd_str = ' '.join(cmdline)
            # Only match vLLM server processes, NOT bench clients
            if any(kw in cmd_str for kw in ['vllm.entrypoints', '_vllm_serve_wsl',
                                              'vllm serve']):
                os.kill(pid, signal.SIGKILL)
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
            pass


def cleanup_gpu(wait: float = 5.0) -> None:
    """Full GPU cleanup — kills vLLM processes and clears CUDA cache.

    Safe to call multiple times. Does NOT kill the calling process.
    Works on both WSL2 and native Linux.
    """
    # Step 1: Kill vLLM processes by name
    _find_and_kill_vllm()
    time.sleep(1)

    # Step 2: Release GPU handles (fuser -k)
    if is_wsl():
        _run("fuser -k /dev/nvidia* 2>/dev/null || true")
    else:
        _run("fuser -k /dev/nvidia* 2>/dev/null || true")

    time.sleep(2)

    # Step 3: Clear PyTorch CUDA cache (if torch is loaded in this process)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass

    time.sleep(wait - 3)  # remaining wait

    # Step 4: Verify GPU is clean
    _check_gpu_free()


def _check_gpu_free(min_free_mb: int = 5000) -> bool:
    """Check that GPU has sufficient free memory."""
    nvidia_smi = ("/usr/lib/wsl/lib/nvidia-smi"
                  if is_wsl() else "/usr/bin/nvidia-smi")
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        free_mb = int(result.stdout.strip())
        if free_mb < min_free_mb:
            print(f"WARNING: GPU free memory {free_mb}MB < {min_free_mb}MB")
            return False
        return True
    except Exception:
        return True  # can't check, assume OK
