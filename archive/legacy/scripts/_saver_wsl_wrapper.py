"""WSL2 wrapper: apply UVA workaround, then start vLLM with SAVERConnector.

The monkey-patch must happen BEFORE vLLM imports anything that checks UVA.
Using sitecustomize or PYTHONSTARTUP is unreliable for multiprocess spawn.
This wrapper patches the platform layer and then delegates to vllm serve.
"""
import os
import sys


def _is_wsl() -> bool:
    import platform
    return "microsoft" in " ".join(platform.uname()).lower()


if _is_wsl():
    # vLLM 0.23.0 checks in_wsl() before deciding UVA availability.
    # WSL2 on this machine actually supports pinned memory, so we lie
    # about being on WSL. This must happen before any vllm import in
    # any process, so we monkey-patch the platform interface module
    # and also inject it into child processes via a .pth file.

    import vllm.platforms.interface as _vpi
    _vpi.in_wsl = lambda: False

    import vllm.utils.platform_utils as _pu
    _pu.is_pin_memory_available.cache_clear()
    _pu.is_uva_available.cache_clear()

    # Also patch the V1 worker check
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    # Write a sitecustomize.py for child processes
    _site_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_wsl_site")
    os.makedirs(_site_dir, exist_ok=True)
    _sitecustomize = os.path.join(_site_dir, "sitecustomize.py")
    with open(_sitecustomize, "w") as f:
        f.write("""
import vllm.platforms.interface as _vpi
_vpi.in_wsl = lambda: False
import vllm.utils.platform_utils as _pu
_pu.is_pin_memory_available.cache_clear()
_pu.is_uva_available.cache_clear()
""")
    # Prepend to PYTHONPATH so child processes pick it up
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = _site_dir + (":" + existing if existing else "")


# Now delegate to vllm CLI
from vllm.entrypoints.cli.main import main as vllm_main

if __name__ == "__main__":
    sys.argv[0] = "vllm"
    vllm_main()
