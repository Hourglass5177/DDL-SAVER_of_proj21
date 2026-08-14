from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import pytest
from vllm.v1.core import kv_cache_utils

from src.runtime.workload_identity import (
    ResolvedModelCacheDomain,
    build_apc_block_chain,
    build_tokenized_trace_identity,
    data_plane_digest,
    tokenizer_digest,
)


class _Tokenizer:
    model_max_length = 4096

    def __init__(self, overrides: dict[str, int] | None = None) -> None:
        self.special_tokens_map = {"bos_token": "<bos>", "eos_token": "<eos>"}
        self.all_special_ids = [250, 255]
        alphabet = sorted(
            set(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789 -./|\n工具调用前缀，。"
            )
        )
        self._vocab = {character: index for index, character in enumerate(alphabet)}
        self._vocab.update({"<bos>": 250, "<eos>": 255})
        self._vocab.update(overrides or {})

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        result = [
            self._vocab.get(character, 10_000 + ord(character)) for character in text
        ]
        return [250, *result] if add_special_tokens else result


class _TailChangingTokenizer(_Tokenizer):
    def __init__(self, *, change_tail: bool) -> None:
        super().__init__()
        self.change_tail = change_tail

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        result = super().encode(text, add_special_tokens=add_special_tokens)
        if self.change_tail and text == "abcdefg":
            result[-1] += 1_000
        return result


def _row(
    request_id: str,
    prompt: str,
    *,
    window: str = "score-a",
    namespace: str = "model-a",
    route: str = "model-a",
    arrival: float = 0.0,
    phase: str | None = None,
    prompt_tokens: int | None = None,
) -> dict[str, object]:
    return {
        "request_id": request_id,
        "arrival_offset_ms": arrival,
        "event_time_us": round(arrival * 1000),
        "prompt": prompt,
        "prompt_tokens": len(prompt) if prompt_tokens is None else prompt_tokens,
        "output_tokens": 4,
        "block_tokens": 4,
        "phase": phase or window,
        "namespace": namespace,
        "model_route": route,
        "parent_request_id": "",
        "depends_on_request_id": "",
        "cache_salt": "",
        "score_window": window,
    }


def _windows(rows: list[dict[str, object]]) -> dict[str, tuple[str, ...]]:
    result: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        result[str(row["score_window"])].append(str(row["request_id"]))
    return {window: tuple(request_ids) for window, request_ids in result.items()}


def _identity(
    rows: list[dict[str, object]],
    tokenizer: _Tokenizer | None = None,
    *,
    add_special_tokens: bool = False,
    request_ids_by_window: dict[str, tuple[str, ...]] | None = None,
    window_roles: dict[str, str] | None = None,
    domains: dict[str, ResolvedModelCacheDomain] | None = None,
    max_in_memory_blocks: int = 100_000,
    scratch_dir=None,
    max_spill_bytes: int | None = None,
):
    windows = request_ids_by_window or _windows(rows)
    return build_tokenized_trace_identity(
        rows,
        tokenizer or _Tokenizer(),
        block_tokens=4,
        add_special_tokens=add_special_tokens,
        request_ids_by_window=windows,
        window_roles=window_roles
        or {window: "warmup" if window == "warmup" else "score" for window in windows},
        model_cache_domains=domains
        or {"model-a": ResolvedModelCacheDomain("engine:model-a")},
        max_in_memory_blocks=max_in_memory_blocks,
        scratch_dir=scratch_dir,
        max_spill_bytes=max_spill_bytes,
    )


def test_tokenizer_identity_binds_full_vocabulary_and_special_token_mode() -> None:
    first = _Tokenizer()
    second = _Tokenizer({"z": 999})

    assert tokenizer_digest(first, add_special_tokens=False) != tokenizer_digest(
        second, add_special_tokens=False
    )
    assert tokenizer_digest(first, add_special_tokens=False) != tokenizer_digest(
        first, add_special_tokens=True
    )


def test_special_token_mode_matches_complete_block_accounting() -> None:
    tokenizer = _Tokenizer()
    rows = [
        _row("r1", "abc", prompt_tokens=4),
        _row("r2", "abc", prompt_tokens=4),
    ]

    identity = _identity(rows, tokenizer, add_special_tokens=True)

    assert identity.add_special_tokens is True
    assert identity.complete_blocks_by_request == {"r1": 1, "r2": 1}
    assert identity.reusable_working_set_blocks == 1


def test_cumulative_identity_counts_only_cross_request_prefixes() -> None:
    rows = [
        _row("r1", "abcdefgh1111"),
        _row("r2", "abcdefgh2222"),
        _row("r3", "abcdzzzz3333"),
    ]

    identity = _identity(rows)

    assert identity.reusable_working_set_blocks == 2
    assert identity.reusable_working_set_tokens == 8
    assert identity.cold_pollution_blocks == 4
    assert identity.complete_block_occurrences == 9
    assert identity.windows["score-a"].reusable_working_set_blocks == 2


def test_same_tokens_in_a_different_position_do_not_fake_apc_reuse() -> None:
    identity = _identity(
        [
            _row("stable", "abcdefgh1111"),
            _row("reordered", "1111abcdefgh"),
        ]
    )

    assert identity.reusable_working_set_blocks == 0
    assert identity.cold_pollution_blocks == 6


def test_namespace_is_not_a_cache_key_but_resolved_route_and_salt_are() -> None:
    rows = [
        _row("r1", "abcdefgh", namespace="tenant-a", route="alias-a"),
        _row("r2", "abcdefgh", namespace="tenant-b", route="alias-b"),
        _row("r3", "abcdefgh", route="isolated"),
        {**_row("r4", "abcdefgh", route="alias-a"), "cache_salt": "revision-2"},
    ]
    identity = _identity(
        rows,
        domains={
            "alias-a": ResolvedModelCacheDomain("engine:model-a"),
            "alias-b": ResolvedModelCacheDomain("engine:model-a"),
            "isolated": ResolvedModelCacheDomain("engine:model-b"),
        },
    )

    assert identity.reusable_working_set_blocks == 2
    assert identity.cold_pollution_blocks == 4


def test_full_execution_token_digest_binds_incomplete_tail_behavior() -> None:
    rows = [_row("r1", "abcdefg"), _row("r2", "abcdefg")]
    first = _identity(rows, _TailChangingTokenizer(change_tail=False))
    second = _identity(rows, _TailChangingTokenizer(change_tail=True))

    # Only the incomplete tail differs, so APC blocks remain equal while the
    # execution evidence correctly changes.
    assert first.block_chain_digest == second.block_chain_digest
    assert first.execution_token_ids_digest != second.execution_token_ids_digest
    assert first.as_dict() != second.as_dict()


def test_window_binding_covers_every_row_and_preserves_order() -> None:
    rows = [
        _row("a1", "abcdefgh", window="score-a"),
        _row("a2", "abcdefgh", window="score-a"),
        _row("b1", "abcdefgh", window="score-b"),
    ]
    valid = _windows(rows)
    roles = {"score-a": "score", "score-b": "score"}
    _identity(rows, request_ids_by_window=valid, window_roles=roles)

    with pytest.raises(ValueError, match="absent from the registry"):
        _identity(
            rows,
            request_ids_by_window={"score-a": valid["score-a"]},
            window_roles={"score-a": "score"},
        )
    with pytest.raises(ValueError, match="binding mismatch"):
        _identity(
            rows,
            request_ids_by_window={
                "score-a": ("a1",),
                "score-b": ("b1",),
            },
            window_roles=roles,
        )
    with pytest.raises(ValueError, match="binding mismatch"):
        _identity(
            rows,
            request_ids_by_window={
                "score-a": ("a2", "a1"),
                "score-b": ("b1",),
            },
            window_roles=roles,
        )


def test_warmup_window_is_bound_but_not_scored() -> None:
    rows = [
        _row("warm", "abcdefgh", window="warmup"),
        _row("a1", "abcdefgh", window="score-a"),
        _row("a2", "abcdefgh", window="score-a"),
    ]

    identity = _identity(
        rows,
        request_ids_by_window=_windows(rows),
        window_roles={"warmup": "warmup", "score-a": "score"},
    )

    assert identity.scored_request_count == 2
    assert "warm" not in identity.complete_blocks_by_request


def test_cooldown_window_is_bound_but_not_scored() -> None:
    rows = [
        _row("a1", "abcdefgh", window="score-a"),
        _row("a2", "abcdefgh", window="score-a"),
        _row("cool", "abcdefgh", window="cooldown"),
    ]

    identity = _identity(
        rows,
        request_ids_by_window=_windows(rows),
        window_roles={"score-a": "score", "cooldown": "cooldown"},
    )

    assert identity.scored_request_count == 2
    assert "cool" not in identity.complete_blocks_by_request


def test_window_registry_rejects_role_relabel_phase_drift_and_global_reorder() -> None:
    rows = [
        _row("warm", "abcdefgh", window="warmup"),
        _row("score", "abcdefgh", window="score-a"),
    ]
    binding = _windows(rows)

    with pytest.raises(ValueError, match="score-window registry"):
        _identity(
            rows,
            request_ids_by_window=binding,
            window_roles={"warmup": "score", "score-a": "warmup"},
        )

    phase_drift = [dict(rows[0]), {**rows[1], "phase": "warmup"}]
    with pytest.raises(ValueError, match="phase and score window"):
        _identity(
            phase_drift,
            request_ids_by_window=binding,
            window_roles={"warmup": "warmup", "score-a": "score"},
        )

    with pytest.raises(ValueError, match="cover every request"):
        _identity(
            list(reversed(rows)),
            request_ids_by_window=binding,
            window_roles={"warmup": "warmup", "score-a": "score"},
        )


def test_scoring_field_mutation_changes_data_plane_identity() -> None:
    first = [{**_row("r1", "abcdefgh"), "eligible_reuse_tokens": 8}]
    second = [{**first[0], "eligible_reuse_tokens": 4}]

    assert data_plane_digest(first) != data_plane_digest(second)


def test_resolved_lora_aliases_share_only_the_actual_cache_domain() -> None:
    rows = [
        _row("a", "abcdefgh", route="alias-a"),
        _row("b", "abcdefgh", route="alias-b"),
        _row("base", "abcdefgh", route="base"),
        _row("other-engine", "abcdefgh", route="other-engine"),
    ]
    identity = _identity(
        rows,
        domains={
            "alias-a": ResolvedModelCacheDomain("engine-a", "adapter"),
            "alias-b": ResolvedModelCacheDomain("engine-a", "adapter"),
            "base": ResolvedModelCacheDomain("engine-a"),
            "other-engine": ResolvedModelCacheDomain("engine-b", "adapter"),
        },
    )

    assert identity.reusable_working_set_blocks == 2
    assert identity.cold_pollution_blocks == 4


def test_exact_sqlite_spill_matches_in_memory_identity(tmp_path: Path) -> None:
    rows = [_row(f"r{index}", f"root-{index:03d}-abcdefgh") for index in range(24)]
    rows.extend(_row(f"shared-{index}", "shared-prefix-abcdefgh") for index in range(3))

    in_memory = _identity(rows, max_in_memory_blocks=100_000)
    spilled = _identity(
        rows,
        max_in_memory_blocks=1,
        scratch_dir=tmp_path,
    )

    assert spilled.as_dict() == in_memory.as_dict()
    assert spilled.digest == in_memory.digest
    assert list(tmp_path.iterdir()) == []


def test_exact_spill_budget_fails_before_consuming_scratch(tmp_path: Path) -> None:
    rows = [_row(f"r{index}", f"root-{index:03d}-abcdefgh") for index in range(8)]

    with pytest.raises(ValueError, match="below the exact trace estimate"):
        _identity(
            rows,
            max_in_memory_blocks=1,
            scratch_dir=tmp_path,
            max_spill_bytes=1024,
        )
    assert list(tmp_path.iterdir()) == []


def test_sqlite_spill_crosses_flush_boundary_and_saturates_exactly(
    tmp_path: Path,
) -> None:
    rows = [_row(f"unique-{index}", f"{index:08x}") for index in range(8_300)]
    rows.extend(
        _row(f"shared-{index}", "shared-prefix", window="score-b") for index in range(3)
    )
    binding = _windows(rows)
    roles = {"score-a": "score", "score-b": "score"}

    in_memory = _identity(
        rows,
        request_ids_by_window=binding,
        window_roles=roles,
    )
    spilled = _identity(
        rows,
        request_ids_by_window=binding,
        window_roles=roles,
        max_in_memory_blocks=1,
        scratch_dir=tmp_path,
    )

    assert spilled.as_dict() == in_memory.as_dict()
    assert spilled.windows["score-b"].reusable_working_set_blocks > 0
    assert list(tmp_path.iterdir()) == []


def test_spill_free_space_preflight_fails_closed_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.runtime.workload_identity as identity_module

    rows = [_row(f"r{index}", f"root-{index:03d}") for index in range(8)]
    monkeypatch.setattr(
        identity_module.shutil,
        "disk_usage",
        lambda _path: type("Usage", (), {"free": 0})(),
    )

    with pytest.raises(OSError, match="expand the disk"):
        _identity(
            rows,
            max_in_memory_blocks=1,
            scratch_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", [None, True, 4.0, "4", 0, 8])
def test_row_block_geometry_is_strict_and_required(bad: object) -> None:
    row = _row("r1", "abcdefgh")
    if bad is None:
        row.pop("block_tokens")
    else:
        row["block_tokens"] = bad

    with pytest.raises(ValueError, match="row block geometry"):
        _identity([row])


def test_phase_and_equal_length_prompt_substitution_change_identity() -> None:
    first = [_row("r1", "abcdefgh", phase="score-a")]
    phase_changed = [_row("r1", "abcdefgh", phase="other")]
    prompt_changed = [_row("r1", "abcdzzzz", phase="score-a")]

    assert data_plane_digest(first) != data_plane_digest(phase_changed)
    assert data_plane_digest(first) != data_plane_digest(prompt_changed)
    assert re.fullmatch(r"[0-9a-f]{64}", data_plane_digest(first))


def test_block_chain_equality_matches_vllm_hash_semantics() -> None:
    def hash_function(payload: object) -> bytes:
        return hashlib.sha256(repr(payload).encode("utf-8")).digest()

    kv_cache_utils.init_none_hash(hash_function)

    def vllm_chain(
        token_ids: list[int], domain: ResolvedModelCacheDomain, salt: str
    ) -> tuple[tuple[str, object], ...]:
        parent = None
        result = []

        for offset in range(0, len(token_ids) // 4 * 4, 4):
            extras = []
            if domain.lora_name is not None:
                extras.append(domain.lora_name)
            if offset == 0 and salt:
                extras.append(salt)
            parent = kv_cache_utils.hash_block_tokens(
                hash_function,
                parent,
                token_ids[offset : offset + 4],
                tuple(extras) if extras else None,
            )
            result.append((domain.engine_id, parent))
        return tuple(result)

    engine_a = ResolvedModelCacheDomain("engine-a")
    engine_b = ResolvedModelCacheDomain("engine-b")
    lora_shared = ResolvedModelCacheDomain("engine-a", "shared")
    cases = (
        ([1, 2, 3, 4, 5, 6, 7, 8], engine_a, ""),
        ([1, 2, 3, 4, 5, 6, 7, 8], engine_a, ""),
        ([5, 6, 7, 8, 1, 2, 3, 4], engine_a, ""),
        ([1, 2, 3, 4, 5, 6, 7, 8], engine_b, ""),
        ([1, 2, 3, 4, 5, 6, 7, 8], engine_a, "shared"),
        ([1, 2, 3, 4, 5, 6, 7, 8], lora_shared, ""),
    )
    ours = [
        build_apc_block_chain(
            tokens,
            block_tokens=4,
            cache_domain=domain,
            cache_salt=salt,
        )
        for tokens, domain, salt in cases
    ]
    native = [vllm_chain(*case) for case in cases]

    for left in range(len(cases)):
        for right in range(len(cases)):
            assert (ours[left] == ours[right]) == (native[left] == native[right])

    # vLLM's extras are deliberately untagged: a first-block cache salt can
    # collide with the same LoRA name, while the second blocks still diverge.
    assert ours[4][0] == ours[5][0]
    assert ours[4] != ours[5]
