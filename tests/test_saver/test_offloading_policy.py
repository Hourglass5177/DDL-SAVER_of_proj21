from src.integration.vllm.offloading.policy import SAVERAdvisoryCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus


def _key(value: int) -> bytes:
    return bytes([value]) * 16 + (0).to_bytes(4, "big")


def test_advisory_policy_never_evicts_referenced_or_protected_blocks():
    policy = SAVERAdvisoryCachePolicy(cache_capacity=4)
    keys = [_key(i) for i in range(4)]
    blocks = [BlockStatus(i) for i in range(4)]
    for block in blocks:
        block.ref_cnt = 0
    blocks[0].ref_cnt = 1
    for key, block in zip(keys, blocks):
        policy.insert(key, block)
    policy.observe_request(keys, 16)

    victims = policy.evict(1, protected={keys[1]})

    assert victims is not None
    assert victims[0][0] not in {keys[0], keys[1]}


def test_advisory_policy_returns_none_without_partial_eviction():
    policy = SAVERAdvisoryCachePolicy(cache_capacity=2)
    keys = [_key(1), _key(2)]
    for index, key in enumerate(keys):
        block = BlockStatus(index)
        block.ref_cnt = 1
        policy.insert(key, block)

    assert policy.evict(1, protected=set()) is None
    assert all(policy.get(key) is not None for key in keys)
