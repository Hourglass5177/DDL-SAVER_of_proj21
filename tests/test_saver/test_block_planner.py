from types import SimpleNamespace

from src.integration.vllm.block_planner import (
    BlockGeometry,
    StoreCursor,
    block_ids_to_block_keys,
    block_keys_for_request,
    pending_load_plan,
    pending_store_plan,
)


def test_token_ids_create_stable_block_keys():
    request = SimpleNamespace(prompt_token_ids=list(range(40)))
    geometry = BlockGeometry("model", "tok", block_size=16, dtype="fp16")

    keys = block_keys_for_request(request, geometry)

    assert len(keys) == 3
    assert keys[0].model_id == "model"
    assert keys[0].block_size == 16
    assert keys[0].storage_key() != keys[1].storage_key()


def test_store_plan_skips_open_tail_and_advances_cursor():
    request = SimpleNamespace(prompt_token_ids=list(range(64)))
    geometry = BlockGeometry("model", "tok", block_size=16)
    keys = block_keys_for_request(request, geometry)
    mapping = block_ids_to_block_keys([10, 11, 12, 13], keys)
    cursor = StoreCursor()

    first = pending_store_plan(block_id_to_key=mapping, block_ids=[10, 11, 12, 13], cursor=cursor)
    second = pending_store_plan(block_id_to_key=mapping, block_ids=[10, 11, 12, 13], cursor=cursor)

    assert [entry.block_id for entry in first] == [10, 11, 12]
    assert second == ()
    assert cursor.last_stored_block_index == 3


def test_load_plan_starts_at_external_span():
    request = SimpleNamespace(prompt_token_ids=list(range(64)))
    geometry = BlockGeometry("model", "tok", block_size=16)
    keys = block_keys_for_request(request, geometry)
    mapping = block_ids_to_block_keys([[20, 21, 22, 23]], keys)

    plan = pending_load_plan(
        block_id_to_key=mapping,
        block_ids=[[20, 21, 22, 23]],
        num_external_tokens=24,
        block_size=16,
        num_computed_tokens=16,
    )

    assert [entry.block_id for entry in plan] == [21, 22]
    assert [entry.loaded_tokens for entry in plan] == [16, 8]
