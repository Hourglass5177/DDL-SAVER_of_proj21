from types import SimpleNamespace

from src.runtime.saver_bench import (
    _build_server_cmd,
    _model_params,
    _resolve_model_path,
    _served_model_name,
)


def test_resolve_model_path_prefers_cli_path():
    args = SimpleNamespace(
        model="Meta/Llama-3-8B",
        model_path="/models/llama3",
        _cfg={"model": "Qwen/Qwen3-4B", "model_path": "/models/qwen"},
    )

    assert _resolve_model_path(args) == "/models/llama3"


def test_resolve_model_path_supports_config_mapping():
    args = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_path=None,
        _cfg={
            "model": "Qwen/Qwen3-4B",
            "model_paths": {"Qwen/Qwen3-4B": "/models/qwen3-4b"},
        },
    )

    assert _resolve_model_path(args) == "/models/qwen3-4b"


def test_served_model_name_defaults_to_safe_model_basename():
    args = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3",
        served_model_name=None,
        _cfg={},
    )

    assert _served_model_name(args) == "qwen3-4b"


def test_model_params_match_hf_cache_snapshot_path():
    params = _model_params(
        "Qwen/Qwen3-4B",
        model_path="/cache/models--Qwen--Qwen3-4B/snapshots/abc123",
    )

    assert params["model_mib"] == 8192
    assert params["bytes_per_token"] == 92160


def test_server_command_uses_load_path_and_served_name():
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="native",
        lmcache_cpu_gb=1.5,
        wsl=False,
    )

    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "/models/qwen3-4b"
    assert cmd[cmd.index("--served-model-name") + 1] == "qwen-local"
