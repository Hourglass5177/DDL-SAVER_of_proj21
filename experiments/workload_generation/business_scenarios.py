"""Scenario-specific v3 graph and access builders."""

from __future__ import annotations

import random
from collections.abc import Callable

from .business_graph import GraphAssembly, ScenarioGraph, ScenarioNode, ScenarioRequest
from .business_ir import BusinessTemplateSpec, WindowContractSpec


def _node(
    key: str,
    parent: str | None,
    weight: int,
    scope: str,
    tenant: int,
    role: str,
    text: str,
    reference: str,
    *,
    stable: bool = True,
) -> ScenarioNode:
    return ScenarioNode(key, parent, weight, scope, tenant, role, text, reference, stable)


def _request(
    leaf: str,
    window: int,
    tenant: int,
    role: str,
    text: str,
    **labels: str,
) -> ScenarioRequest:
    return ScenarioRequest(
        leaf, window, tenant, role, text, tuple(sorted(labels.items()))
    )


def _longdoc(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("longdoc", windows)
    reference = template.design_reference_ids[0]
    documents = (
        "annual-report", "policy-manual", "audit-record", "legacy-appendix",
        "risk-register", "compliance-review", "incident-dossier", "research-brief",
    )
    for index, name in enumerate(documents):
        graph.node(_node(
            f"doc-{index}", None, 1,
            "tenant_private", index, "long_document",
            f"The {name} is a long structured document with dated sections, definitions, evidence tables, exceptions, and revision notes.",
            reference,
        ))
    task_roles = ("question_answer", "summarize", "extract")
    for window_index, _window in enumerate(windows.windows):
        for slot, role in enumerate(task_roles):
            document = (window_index + slot) % len(documents)
            graph.request(_request(
                f"doc-{document}", window_index, document, role,
                f"Perform a {role.replace('_', ' ')} operation over the selected long document and cite the exact section supporting the result.",
                document=documents[document], operation=role,
                popularity="hot" if document < 2 else "low_frequency",
                drift="revised" if window_index >= 4 and document == 1 else "stable",
            ))
        if 2 <= window_index <= 6:
            cold = f"cold-scan-{window_index}"
            graph.node(_node(
                cold, None, 1, "tenant_private", window_index % 8,
                "cold_document_scan",
                "A newly retrieved document scan contains a one-time appendix whose evidence has not appeared in any prior request.",
                reference, stable=False,
            ))
            graph.request(_request(
                cold, window_index, window_index % 8, "cold_scan",
                "Inspect the one-time appendix and report only the newly introduced evidence with its local provenance.",
                document="one_shot_scan", operation="extract", popularity="cold",
            ))
        popularity_cycle = (
            "doc-0", "doc-0", "doc-0", "doc-0",
            "doc-1", "doc-1", "doc-1",
            *(f"doc-{index}" for index in range(2, len(documents))),
        )
        graph.fill(
            window_index,
            popularity_cycle,
            role="long_document_review",
            pressure_reference=reference,
        )
    return graph.finish()


def _multi_doc_rag(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("multi-doc-rag", windows)
    reference = template.design_reference_ids[0]
    rows = (
        ("a", None, "Document A establishes the primary dated fact and source authority."),
        ("a-b", "a", "Document B adds corroborating evidence after document A in stable retrieval order."),
        ("a-b-c", "a-b", "Document C supplies the final qualification after documents A and B."),
        ("b", None, "Document B begins a reordered retrieval chain with its own source framing."),
        ("b-a", "b", "Document A follows document B, creating a different APC prefix chain."),
        ("b-a-c", "b-a", "Document C closes the reordered B then A retrieval composition."),
        ("c", None, "Document C begins an alternate retrieval chain for conflicting evidence."),
        ("c-a", "c", "Document A follows document C in the alternate evidence order."),
    )
    for key, parent, text in rows:
        graph.node(_node(key, parent, 2, "public_shared", 0, "retrieved_document", text, reference))
    auxiliary = tuple(f"hot-corpus-{index}" for index in range(12))
    for index, key in enumerate(auxiliary):
        graph.node(_node(
            key, None, 2, "public_shared", 0, "hot_corpus_document",
            f"Hot corpus document {index} contains a recurring authoritative passage available for ordered retrieval composition.",
            reference,
        ))
    orders = (("a-b-c", "A>B>C"), ("b-a-c", "B>A>C"), ("c-a", "C>A"))
    for window_index, _window in enumerate(windows.windows):
        for leaf, order in orders:
            graph.request(_request(
                leaf, window_index, window_index % 8, "ordered_rag_synthesis",
                f"Synthesize the retrieved evidence in the explicit order {order}, preserving source attribution and contradictions.",
                document_order=order, retrieval_temperature="hot",
            ))
        if 2 <= window_index <= 6:
            cold = f"cold-retrieval-{window_index}"
            graph.node(_node(
                cold, None, 1, "public_shared", 0, "cold_retrieved_document",
                "A one-shot retrieved passage contributes a query-specific fact not present in the recurring hot corpus.",
                reference, stable=False,
            ))
            graph.request(_request(
                cold, window_index, 0, "cold_retrieval",
                "Evaluate the query-specific passage as cold evidence and avoid merging it with unsupported corpus facts.",
                document_order="cold-only", retrieval_temperature="cold",
            ))
        leaves = (orders[0][0],) + tuple(leaf for leaf, _ in orders) + auxiliary
        graph.fill(
            window_index,
            leaves,
            role="multi_document_retrieval",
            pressure_reference=reference,
        )
    return graph.finish()


def _multi_turn_rag(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("multi-turn-rag", windows)
    reference = template.design_reference_ids[-1]
    sessions = 8
    paused_sessions = tuple(range(4))
    active_sessions = tuple(range(4, sessions))
    for session in range(sessions):
        parent = None
        actions = (
            ("initial", "add", "replace")
            if session in paused_sessions
            else ("initial", "add", "replace", "reorder", "return")
        )
        for turn, action in enumerate(actions):
            key = f"rag-session-{session}-turn-{turn}"
            graph.node(_node(
                key, parent, 1, "tenant_private", session,
                "retrieval_session_history",
                f"Session {session} turn {turn} preserves full grounded history while retrieved documents undergo the {action} operation.",
                reference,
            ))
            parent = key
    prior_request: list[int | None] = [None] * sessions
    prior_leaf: list[str | None] = [None] * sessions
    pause_sources: dict[int, int] = {}
    actions = ("initial", "add", "replace", "reorder", "return")
    for window_index, _window in enumerate(windows.windows):
        if window_index <= 2:
            scheduled_sessions = tuple(range(sessions))
        elif window_index in {3, 4}:
            scheduled_sessions = active_sessions
        else:
            scheduled_sessions = ()
        if scheduled_sessions:
            for session in scheduled_sessions:
                leaf = f"rag-session-{session}-turn-{window_index}"
                request = _request(
                    leaf, window_index, session, "multi_turn_retrieval",
                    f"Continue session {session} from complete history and apply the {actions[window_index]} retrieved-document update.",
                    retrieval_change=actions[window_index], session_state="full_history",
                )
                if prior_request[session] is not None:
                    request = ScenarioRequest(
                        **{**request.__dict__, "parent_index": prior_request[session]}
                    )
                current = graph.request(request)
                prior_request[session], prior_leaf[session] = current, leaf
                if window_index == 2 and session in paused_sessions:
                    pause_sources[session] = current
        if window_index == 5:
            for session in paused_sessions:
                paused_index = pause_sources[session]
                paused_leaf = graph.requests[paused_index].leaf_key
                request = _request(
                    paused_leaf, window_index, session, "paused_session_return",
                    "Resume the paused retrieval session from its retained full history after an explicit multi-window think delay.",
                    retrieval_change="paused_return", delay_windows="3",
                )
                current = graph.request(ScenarioRequest(
                    **{**request.__dict__, "dependency_index": pause_sources[session]}
                ))
                prior_request[session], prior_leaf[session] = current, paused_leaf
        available_sessions = (
            active_sessions if window_index in {3, 4} else tuple(range(sessions))
        )
        graph.fill(
            window_index,
            tuple(
                str(prior_leaf[session])
                for session in available_sessions
                if prior_leaf[session] is not None
            ),
            role="retrieval_session_revisit",
            pressure_reference=reference,
            pressure_tenants=available_sessions,
        )
    return graph.finish()


def _long_chat(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("long-chat", windows)
    reference = template.design_reference_ids[0]
    graph.node(_node(
        "shared-system", None, 1, "public_shared", 0, "shared_system_policy",
        "The shared assistant policy defines safety, response format, and tool disclosure rules common to every private conversation.",
        reference,
    ))
    sessions = 8
    hot_sessions = tuple(range(3))
    paused_sessions = tuple(range(3, sessions))
    for session in range(sessions):
        parent = "shared-system"
        for turn in range(3 if session in paused_sessions else 4):
            key = f"chat-{session}-turn-{turn}"
            graph.node(_node(
                key, parent, 1, "tenant_private", session, "private_chat_history",
                f"Private chat session {session} grows by a short turn {turn} containing user facts, assistant commitments, and unresolved follow-up state.",
                reference,
            ))
            parent = key
    prior: list[int | None] = [None] * sessions
    leaf = [f"chat-{session}-turn-0" for session in range(sessions)]
    sleep_sources: dict[int, int] = {}
    for window_index, _window in enumerate(windows.windows):
        if window_index <= 2:
            scheduled_sessions = tuple(range(sessions))
        elif window_index == 3:
            scheduled_sessions = hot_sessions
        else:
            scheduled_sessions = ()
        if scheduled_sessions:
            for session in scheduled_sessions:
                leaf[session] = f"chat-{session}-turn-{window_index}"
                request = _request(
                    leaf[session], window_index, session, "private_chat_turn",
                    f"Continue private session {session} with a small conversational turn while retaining prior commitments.",
                    activity="hot" if session < 3 else "intermittent", turn=str(window_index),
                )
                if prior[session] is not None:
                    request = ScenarioRequest(**{**request.__dict__, "parent_index": prior[session]})
                prior[session] = graph.request(request)
                if window_index == 2 and session in paused_sessions:
                    sleep_sources[session] = prior[session]
        if window_index == 5:
            for session in paused_sessions:
                source_index = sleep_sources[session]
                paused_leaf = graph.requests[source_index].leaf_key
                request = _request(
                    paused_leaf, window_index, session, "wake_return",
                    f"Wake intermittent private session {session} and resume from its last committed conversational state.",
                    activity="wake", delay_windows="3",
                )
                prior[session] = graph.request(ScenarioRequest(
                    **{**request.__dict__, "dependency_index": source_index}
                ))
                leaf[session] = paused_leaf
        available_sessions = (
            hot_sessions if window_index in {3, 4} else tuple(range(sessions))
        )
        activity_cycle = tuple(
            leaf[session]
            for session in available_sessions
            for _ in range(3 if session == 0 else 2 if session < 3 else 1)
        )
        graph.fill(
            window_index,
            activity_cycle,
            role="long_chat_revisit",
            pressure_reference=reference,
            pressure_tenants=available_sessions,
        )
    return graph.finish()


def _tool_agent(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("tool-agent", windows)
    reference = template.design_reference_ids[0]
    tasks = 6
    steps = ("plan", "tool-wait", "observation", "failure", "retry", "answer")
    for task in range(tasks):
        parent = None
        for step in steps:
            key = f"tool-{task}-{step}"
            graph.node(_node(
                key, parent, 1, "tenant_private", task, f"tool_{step}",
                f"Concurrent task {task} records the {step} stage with exact tool arguments, waiting state, observed result, and dependency evidence.",
                reference,
            ))
            parent = key
        graph.node(_node(
            f"tool-{task}-rollback", f"tool-{task}-failure", 1,
            "tenant_private", task, "tool_rollback",
            f"Concurrent task {task} abandons the failed branch and records the compensating rollback before any final answer.",
            reference,
        ))
        graph.node(_node(
            f"tool-{task}-rollback-answer", f"tool-{task}-rollback", 1,
            "tenant_private", task, "rollback_answer",
            f"Concurrent task {task} answers from the rolled-back safe state and reports that the failed action was not committed.",
            reference,
        ))
    last: dict[tuple[int, str], int] = {}
    schedule = (("plan", "tool-wait"), ("observation", "failure"), ("retry", "rollback"), ("answer", "rollback-answer"))
    for window_index, _window in enumerate(windows.windows):
        if window_index < len(schedule):
            for task in range(tasks):
                for step in schedule[window_index]:
                    parent_step = {
                        "tool-wait": "plan", "observation": "tool-wait", "failure": "observation",
                        "retry": "failure", "rollback": "failure", "answer": "retry",
                        "rollback-answer": "rollback",
                    }.get(step)
                    request = _request(
                        f"tool-{task}-{step}", window_index, task, f"tool_{step}",
                        f"Execute the {step} stage for concurrent task {task} only after its declared dependency has completed.",
                        agent_step=step, branch="rollback" if "rollback" in step else "primary",
                        output_size="long" if step in {"observation", "answer"} else "short",
                    )
                    if step in {"observation", "answer"}:
                        request = ScenarioRequest(**{**request.__dict__, "output_scale": 2})
                    if parent_step is not None:
                        request = ScenarioRequest(**{**request.__dict__, "parent_index": last[(task, parent_step)]})
                    last[(task, step)] = graph.request(request)
        active_leaves = (
            ("tool-wait",) if window_index == 0
            else ("failure",) if window_index == 1
            else ("retry", "rollback") if window_index == 2
            else ("answer", "rollback-answer")
        )
        graph.fill(
            window_index,
            tuple(f"tool-{task}-{leaf}" for task in range(tasks) for leaf in active_leaves),
            role="tool_task_revisit",
            pressure_reference=reference,
        )
    return graph.finish()


def _coding_agent(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("coding-repository-agent", windows)
    reference = template.design_reference_ids[0]
    stages = ("repo", "search", "file-read", "edit", "compile-fail", "rollback", "early-file-revisit", "test-pass")
    repositories = 8
    for repo in range(repositories):
        parent = None
        for stage in stages:
            key = f"repo-{repo}-{stage}"
            graph.node(_node(
                key, parent, 1, "tenant_private", repo, f"repository_{stage}",
                f"Repository task {repo} records the {stage} state including exact files, symbols, edit intent, compiler output, and test evidence.",
                reference,
            ))
            parent = key
    last: list[int | None] = [None] * repositories
    schedule = (
        ("repo", "search"),
        ("file-read",),
        ("edit",),
        ("compile-fail",),
        ("rollback",),
        ("early-file-revisit",),
        ("test-pass",),
        (),
    )
    for window_index, _window in enumerate(windows.windows):
        for stage in schedule[window_index]:
            for repo in range(repositories):
                request = _request(
                    f"repo-{repo}-{stage}", window_index, repo, f"repository_{stage}",
                    f"Advance repository task {repo} through {stage} and preserve the failure evidence needed for rollback and retesting.",
                    repository_stage=stage,
                    branch="failed_then_rollback" if stage in {"compile-fail", "rollback"} else "verified",
                )
                if last[repo] is not None:
                    request = ScenarioRequest(**{**request.__dict__, "parent_index": last[repo]})
                last[repo] = graph.request(request)
        current_stage = schedule[window_index][-1] if schedule[window_index] else "test-pass"
        leaves = (
            f"repo-0-{current_stage}",
            *(f"repo-{repo}-{current_stage}" for repo in range(repositories)),
        )
        graph.fill(
            window_index,
            leaves,
            role="repository_evidence_revisit",
            pressure_reference=reference,
        )
    return graph.finish()


def _shared_fanout(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("shared-prefix-fanout", windows)
    reference = template.design_reference_ids[-1]
    graph.node(_node(
        "common-system-schema-examples", None, 1, "public_shared", 0,
        "long_shared_prefix",
        "A long common prefix combines system policy, structured schema declarations, and several fully worked few-shot examples.",
        reference,
    ))
    leaves: dict[str, tuple[str, ...]] = {}
    for version in ("old", "new"):
        version_key = f"prefix-{version}-version"
        graph.node(_node(
            version_key, "common-system-schema-examples", 1, "public_shared", 0,
            "prefix_version",
            f"The {version} registered prefix version extends the common schema with its own fields, examples, and response contract.",
            reference,
        ))
        version_leaves = []
        for tenant in range(8):
            key = f"prefix-{version}-private-{tenant}"
            graph.node(_node(
                key, version_key, 1, "tenant_private", tenant, "fanout_private_context",
                f"Tenant {tenant} supplies a private request context after the {version} shared-prefix version without sharing private identity.",
                reference,
            ))
            version_leaves.append(key)
        leaves[version] = tuple(version_leaves)
    for window_index, _window in enumerate(windows.windows):
        version = "old" if window_index < 4 else "new"
        for tenant, leaf in enumerate(leaves[version]):
            graph.request(_request(
                leaf, window_index, tenant, "shared_prefix_private_fanout",
                f"Apply the {version} system, schema, and few-shot prefix to this tenant-private suffix.",
                prefix_version=version, transition="before" if version == "old" else "after",
            ))
        graph.fill(
            window_index,
            leaves[version],
            role="shared_prefix_fanout",
            pressure_reference=reference,
        )
    return graph.finish()


def _mixed(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("mixed-production", windows)
    source_graphs = {
        "multi-turn-rag": _multi_turn_rag(windows, template),
        "multi-doc-rag": _multi_doc_rag(windows, template),
        "tool-agent": _tool_agent(windows, template),
        "coding-repository-agent": _coding_agent(windows, template),
    }
    tenant_offsets = {
        "multi-turn-rag": 0,
        "multi-doc-rag": 0,
        "tool-agent": 2,
        "coding-repository-agent": 4,
    }

    def selected(family: str, request: ScenarioRequest) -> bool:
        if family == "multi-turn-rag":
            return request.tenant_index in {0, 4} and request.semantic_role in {
                "multi_turn_retrieval",
                "paused_session_return",
            }
        if family == "multi-doc-rag":
            return request.semantic_role in {
                "ordered_rag_synthesis",
                "cold_retrieval",
            }
        if family == "tool-agent":
            return request.leaf_key.startswith("tool-0-") and request.semantic_role.startswith(
                "tool_"
            )
        return request.leaf_key.startswith("repo-0-") and request.semantic_role.startswith(
            "repository_"
        )

    selected_indices = {
        family: tuple(
            index
            for index, request in enumerate(source.requests)
            if selected(family, request)
        )
        for family, source in source_graphs.items()
    }
    key_maps: dict[str, dict[str, str]] = {}
    for family, source in source_graphs.items():
        nodes = source.node_map()
        required: set[str] = set()
        for index in selected_indices[family]:
            key: str | None = source.requests[index].leaf_key
            while key is not None:
                required.add(key)
                key = nodes[key].parent_key
        key_maps[family] = {key: f"mix-{family}-{key}" for key in required}
        for node in source.nodes:
            if node.key not in required:
                continue
            graph.node(
                ScenarioNode(
                    key_maps[family][node.key],
                    key_maps[family].get(node.parent_key),
                    node.weight,
                    node.sharing_scope,
                    (node.tenant_index + tenant_offsets[family]) % 8,
                    node.semantic_role,
                    node.text,
                    node.design_reference_id,
                    stable=node.stable,
                )
            )

    request_maps: dict[str, dict[int, int]] = {family: {} for family in source_graphs}
    for window_index, _window in enumerate(windows.windows):
        for family, source in source_graphs.items():
            for source_index in selected_indices[family]:
                request = source.requests[source_index]
                if request.window_index != window_index:
                    continue
                parent_index = (
                    request_maps[family][request.parent_index]
                    if request.parent_index is not None
                    else None
                )
                dependency_index = (
                    request_maps[family][request.dependency_index]
                    if request.dependency_index is not None
                    else None
                )
                mixed_index = graph.request(
                    ScenarioRequest(
                        key_maps[family][request.leaf_key],
                        window_index,
                        (request.tenant_index + tenant_offsets[family]) % 8,
                        request.semantic_role,
                        request.text,
                        tuple(sorted((*request.labels, ("subgraph", family)))),
                        parent_index=parent_index,
                        dependency_index=dependency_index,
                        output_scale=request.output_scale,
                    )
                )
                request_maps[family][source_index] = mixed_index
        available_keys = {
            family: {
                source.requests[source_index].leaf_key
                for source_index in selected_indices[family]
                if source.requests[source_index].window_index <= window_index
            }
            for family, source in source_graphs.items()
        }
        stable_leaves = tuple(
            dict.fromkeys(
                key_maps[family][source.requests[source_index].leaf_key]
                for family, source in source_graphs.items()
                for source_index in selected_indices[family]
                if source.requests[source_index].window_index <= window_index
                and source.node_map()[source.requests[source_index].leaf_key].stable
                and not any(
                    child.parent_key == source.requests[source_index].leaf_key
                    and child.key in available_keys[family]
                    for child in source.nodes
                )
            )
        )
        graph.fill(
            window_index,
            stable_leaves,
            role="mixed_subgraph_revisit",
            pressure_reference=(
                None
                if window_index in {3, 4}
                else template.design_reference_ids[0]
            ),
        )
    return graph.finish()


def _symmetric_guard(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("symmetric-guard", windows)
    reference = template.design_reference_ids[0]
    pairs = 8
    for pair in range(pairs):
        root = f"guard-{pair}-root"
        graph.node(_node(root, None, 1, "public_shared", 0, "symmetric_root", "A shared neutral prefix defines identical evidence and response rules for both guardrail sides.", reference))
        for side, tenant in (("left", pair % 8), ("right", (pair + 1) % 8)):
            graph.node(_node(f"guard-{pair}-{side}", root, 1, "tenant_private", tenant, "symmetric_branch", f"The {side} branch has the same depth, weight, request rate, and semantic operation as its paired branch.", reference))
    for window_index, window in enumerate(windows.windows):
        for slot in range(window.request_count):
            side = "left" if slot % 2 == 0 else "right"
            pair = (slot // 2 + window_index) % pairs
            graph.request(_request(
                f"guard-{pair}-{side}", window_index, (pair + (side == "right")) % 8, "symmetric_guard_access",
                "Apply the neutral guard operation with identical topology and timing on the selected side.",
                guardrail_side=side, symmetry_pair=str(slot // 2),
            ))
    return graph.finish()


def _no_reuse_guard(windows: WindowContractSpec, template: BusinessTemplateSpec) -> ScenarioGraph:
    graph = GraphAssembly("no-reuse-guard", windows)
    reference = template.design_reference_ids[0]
    rng = random.Random(20260814)
    ordinal = 0
    for window_index, window in enumerate(windows.windows):
        ranks = list(range(window.request_count))
        rng.shuffle(ranks)
        for slot in range(window.request_count):
            key = f"no-reuse-{ordinal}"
            graph.node(_node(
                key, None, 1, "tenant_private", ranks[slot] % 8,
                "seeded_unique_request",
                f"Seeded unique request {ordinal} contains an independent fact set and has no reusable token-chain parent in the trace.",
                reference, stable=False,
            ))
            graph.request(_request(
                key, window_index, ranks[slot] % 8, "seeded_no_reuse",
                "Process this independently seeded request without relying on any prior request prefix or history.",
                guardrail="no_reuse", seeded_rank=str(ranks[slot]),
            ))
            ordinal += 1
    return graph.finish()


_BUILDERS: dict[str, Callable[[WindowContractSpec, BusinessTemplateSpec], ScenarioGraph]] = {
    "longdoc": _longdoc,
    "multi-doc-rag": _multi_doc_rag,
    "multi-turn-rag": _multi_turn_rag,
    "long-chat": _long_chat,
    "tool-agent": _tool_agent,
    "coding-repository-agent": _coding_agent,
    "shared-prefix-fanout": _shared_fanout,
    "mixed-production": _mixed,
    "symmetric-guard": _symmetric_guard,
    "no-reuse-guard": _no_reuse_guard,
}


def build_scenario_graph(
    topology_id: str,
    windows: WindowContractSpec,
    template: BusinessTemplateSpec,
) -> ScenarioGraph:
    try:
        builder = _BUILDERS[topology_id]
    except KeyError as exc:
        raise ValueError(f"unknown business topology: {topology_id}") from exc
    return builder(windows, template)


__all__ = ["build_scenario_graph"]
