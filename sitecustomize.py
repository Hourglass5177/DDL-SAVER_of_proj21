"""Auto-imported by Python at startup — registers Proj21 offload spec.

Required because vLLM V1 spawns the engine core as a separate subprocess.
``OffloadingSpecFactory._registry`` must be populated in BOTH the API server
and engine core processes.  ``sitecustomize.py`` is imported automatically
by Python before any user code, so our spec is always registered regardless
of which process vLLM spawns.
"""

import os as _os

if _os.environ.get("PROJ21_PRELOAD_OFFLOAD_SPEC") == "1":
    import src.runtime.proj21_offload_spec  # noqa: F401 — registers spec
