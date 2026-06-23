"""Entrypoint for launching vllm serve under the WSL2 UVA workaround.

Used by ``qwen_vllm_serve_benchmark.py`` to start the server subprocess.
Applies the same monkey-patch as the offline smoke tests before delegating
to vLLM's API server.
"""

from __future__ import annotations

import sys

import os as _os

from src.runtime.qwen_vllm_smoke import apply_wsl_uva_workaround

apply_wsl_uva_workaround()

# Preload Proj21 offload spec so OffloadingSpecFactory registry is populated
# before vLLM creates the KV connector (avoids spec_module_path import issues).
if _os.environ.get("PROJ21_PRELOAD_OFFLOAD_SPEC") == "1":
    import src.runtime.proj21_offload_spec  # noqa: F401 — registers spec

from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
from vllm.entrypoints.openai.api_server import make_arg_parser, run_server
from vllm.entrypoints.openai.cli_args import validate_parsed_serve_args
from vllm.utils.argparse_utils import FlexibleArgumentParser

if __name__ == "__main__":
    cli_env_setup()
    parser = FlexibleArgumentParser(
        description="vLLM OpenAI-Compatible RESTful API server (WSL2 workaround)."
    )
    parser = make_arg_parser(parser)
    args = parser.parse_args(sys.argv[1:])
    validate_parsed_serve_args(args)

    import uvloop
    uvloop.run(run_server(args))
