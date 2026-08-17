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
        root = f"doc-{index}-root"
        section = f"doc-{index}-section-1"
        old_version = f"doc-{index}-old-section-2"
        revision = f"doc-{index}-revised-section-2"
        revision_growth = f"doc-{index}-revised-section-3"
        graph.node(_node(
            root, None, 1,
            "tenant_private", index, "long_document_root",
            f"The {name} has a dated title page, source authority, scope, and an evidence index that anchor every later section.",
            reference,
        ))
        graph.node(_node(
            section, root, 1,
            "tenant_private", index, "document_section_growth",
            f"The {name} first section records definitions, methods, and provenance before any revision is applied.",
            reference,
        ))
        graph.node(_node(
            old_version, section, 1,
            "tenant_private", index, "document_old_version",
            f"The {name} second section is the archived version with the original dated findings and exception table.",
            reference,
        ))
        graph.node(_node(
            revision, section, 1,
            "tenant_private", index, "document_revision",
            f"The {name} second section is revised in place: the evidence date, exception decision, and recommendation are replaced by the audited update.",
            reference,
        ))
        graph.node(_node(
            revision_growth, revision, 1,
            "tenant_private", index, "document_revision_growth",
            f"The revised {name} grows with a new third section containing follow-up evidence, unresolved caveats, and the post-revision recommendation.",
            reference,
        ))
    task_roles = ("question_answer", "summarize", "extract")
    focus_requests: dict[str, int] = {}
    focus_stages = (
        "section",
        "old",
        "revision",
        "revision_growth",
        "old_return",
        "revision",
        "revision_growth",
        "old_return",
    )
    for window_index, _window in enumerate(windows.windows):
        focus_stage = focus_stages[window_index]
        focus_leaf = {
            "section": "doc-0-section-1",
            "old": "doc-0-old-section-2",
            "revision": "doc-0-revised-section-2",
            "revision_growth": "doc-0-revised-section-3",
            "old_return": "doc-0-old-section-2",
        }[focus_stage]
        focus_parent = focus_requests.get("section")
        focus_dependency = None
        if focus_stage == "old":
            focus_parent = focus_requests["section"]
        elif focus_stage == "revision":
            focus_parent = focus_requests["section"]
            if window_index == 5:
                focus_dependency = focus_requests["old_return"]
        elif focus_stage == "revision_growth":
            focus_parent = focus_requests["revision"]
        elif focus_stage == "old_return":
            focus_parent = focus_requests["section"]
            if "revision" in focus_requests:
                focus_dependency = focus_requests["revision"]
        focus_request = _request(
            focus_leaf, window_index, 0,
            "old_version_return" if focus_stage == "old_return" else "long_document_review",
            f"Review document {documents[0]} at the {focus_stage.replace('_', ' ')} stage and cite the exact section version supporting the answer.",
            document=documents[0], operation=focus_stage,
            version="old" if focus_stage in {"old", "old_return"} else "revised",
            section_growth="true" if focus_stage in {"section", "revision_growth"} else "false",
            revision="true" if focus_stage in {"revision", "revision_growth"} else "false",
            old_version_return="true" if focus_stage == "old_return" else "false",
            semantic_target=("longdoc-old-version-return" if window_index == 4 else ""),
            output_probe_target=("true" if window_index == 4 else "false"),
        )
        focus_index = graph.request(ScenarioRequest(
            **{
                **focus_request.__dict__,
                "parent_index": focus_parent,
                "dependency_index": focus_dependency,
            }
        ))
        focus_requests[focus_stage] = focus_index
        for slot, role in enumerate(task_roles[1:], start=1):
            document = (window_index + slot) % len(documents)
            graph.request(_request(
                f"doc-{document}-revised-section-3", window_index, document, role,
                f"Perform a {role.replace('_', ' ')} operation over the revised {documents[document]} and cite the exact section supporting the result.",
                document=documents[document], operation=role,
                version="revised", section_growth="true", revision="true",
                popularity="hot" if document < 2 else "low_frequency",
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
        active_documents = (1, 2, 3, 4, 6, 8, 8, 8)[window_index]
        popularity_cycle = tuple(
            leaf
            for document in range(active_documents)
            for leaf in (
                f"doc-{document}-old-section-2",
                f"doc-{document}-revised-section-3",
            )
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
                semantic_target=(
                    "multi-doc-ordered-retrieval"
                    if window_index == 4 and leaf == "b-a-c" else ""
                ),
                output_probe_target=(
                    "true" if window_index == 4 and leaf == "b-a-c" else "false"
                ),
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
        active_auxiliary = (2, 4, 6, 8, 10, 12, 12, 12)[window_index]
        leaves = (
            (orders[0][0],)
            + tuple(leaf for leaf, _ in orders)
            + auxiliary[:active_auxiliary]
        )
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
        stages = (
            (
                ("initial", "doc-alpha"),
                ("add", "doc-alpha+doc-beta"),
                ("replace", "doc-gamma+doc-beta"),
            )
            if session in paused_sessions
            else (
                ("initial", "doc-alpha"),
                ("add", "doc-alpha+doc-beta"),
                ("replace", "doc-gamma+doc-beta"),
                ("reorder", "doc-beta+doc-gamma"),
                ("return", "doc-beta+doc-gamma+doc-delta"),
            )
        )
        for turn, (action, document_set) in enumerate(stages):
            key = f"rag-session-{session}-turn-{turn}"
            graph.node(_node(
                key, parent, 1, "tenant_private", session,
                f"retrieval_document_set_{action}",
                f"Session {session} turn {turn} retains every prior question and grounded answer while the retrieved set becomes {document_set} through a real {action} operation.",
                reference,
            ))
            parent = key
        if session in paused_sessions:
            graph.node(_node(
                f"rag-session-{session}-paused-return",
                f"rag-session-{session}-turn-2", 1, "tenant_private", session,
                "retrieval_document_set_paused_return",
                f"Session {session} returns after a think interval with its complete prior history and a refreshed doc-gamma plus doc-delta evidence set.",
                reference,
            ))
    prior_request: list[int | None] = [None] * sessions
    prior_leaf: list[str | None] = [None] * sessions
    for window_index, _window in enumerate(windows.windows):
        if window_index <= 2:
            scheduled = tuple(
                (
                    session,
                    f"rag-session-{session}-turn-{window_index}",
                    ("initial", "add", "replace")[window_index],
                )
                for session in range(sessions)
            )
        elif window_index in {3, 4}:
            scheduled = tuple(
                (
                    session,
                    f"rag-session-{session}-turn-{window_index}",
                    ("reorder", "return")[window_index - 3],
                )
                for session in active_sessions
            )
        elif window_index == 5:
            scheduled = tuple(
                (session, f"rag-session-{session}-paused-return", "paused_return")
                for session in paused_sessions
            )
        else:
            scheduled = ()
        for session, leaf, action in scheduled:
            parent_index = prior_request[session]
            retrieval_documents = {
                "initial": "doc-alpha",
                "add": "doc-alpha+doc-beta",
                "replace": "doc-gamma+doc-beta",
                "reorder": "doc-beta+doc-gamma",
                "return": "doc-beta+doc-gamma+doc-delta",
                "paused_return": "doc-gamma+doc-delta",
            }[action]
            request = _request(
                leaf, window_index, session,
                "paused_session_return" if action == "paused_return" else "multi_turn_retrieval",
                f"Continue session {session} from its complete history and apply the actual {action.replace('_', ' ')} retrieval update.",
                retrieval_change=action,
                retrieval_documents=retrieval_documents,
                session_state="full_history",
                delay_windows="3" if action == "paused_return" else "0",
                semantic_target=(
                    "multi-turn-paused-return" if window_index == 5 and session == 0 else ""
                ),
                output_probe_target=(
                    "true" if window_index == 5 and session == 0 else "false"
                ),
            )
            current = graph.request(ScenarioRequest(
                **{
                    **request.__dict__,
                    "parent_index": parent_index,
                    "dependency_index": parent_index,
                }
            ))
            prior_request[session], prior_leaf[session] = current, leaf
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
                    semantic_target=(
                        "long-chat-wake-return" if session == 3 else ""
                    ),
                    output_probe_target=("true" if session == 3 else "false"),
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
    for task in range(tasks):
        parent_by_step = {
            "plan": None,
            "tool-wait": "plan",
            "observation": "tool-wait",
            "failure": "observation",
            "tool-long-wait": "failure",
            "retry": "failure",
            "rollback": "failure",
            "answer": "retry",
            "rollback-answer": "rollback",
        }
        for step, parent_step in parent_by_step.items():
            key = f"tool-{task}-{step}"
            graph.node(_node(
                key,
                None if parent_step is None else f"tool-{task}-{parent_step}",
                1, "tenant_private", task, f"tool_{step}",
                f"Concurrent task {task} records the {step} stage with exact tool arguments, timing state, observed result, and dependency evidence.",
                reference,
                stable=step != "tool-long-wait",
            ))
    last: dict[tuple[int, str], int] = {}
    schedule = (
        ("plan", "tool-wait"),
        ("observation", "failure"),
        ("tool-long-wait", "retry", "rollback"),
        ("answer", "rollback-answer"),
    )
    for window_index, _window in enumerate(windows.windows):
        if window_index < len(schedule):
            for task in range(tasks):
                for step in schedule[window_index]:
                    parent_step = {
                        "tool-wait": "plan", "observation": "tool-wait", "failure": "observation",
                        "tool-long-wait": "failure", "retry": "failure", "rollback": "failure", "answer": "retry",
                        "rollback-answer": "rollback",
                    }.get(step)
                    dependency_step = (
                        "tool-long-wait" if step == "retry"
                        else "failure" if step == "rollback" else parent_step
                    )
                    request = _request(
                        f"tool-{task}-{step}", window_index, task, f"tool_{step}",
                        f"Execute the {step} stage for concurrent task {task} only after its declared dependency has completed; preserve the measured wait before proceeding.",
                        agent_step=step, branch="rollback" if "rollback" in step else "primary",
                        wait_class=(
                            "long" if step == "tool-long-wait"
                            else "short" if step == "tool-wait" else "none"
                        ),
                        output_size="long" if step in {"observation", "answer"} else "short",
                        semantic_target=(
                            "tool-rollback-answer"
                            if window_index == 3 and task == 0 and step == "rollback-answer"
                            else ""
                        ),
                        output_probe_target=(
                            "true"
                            if window_index == 3 and task == 0 and step == "rollback-answer"
                            else "false"
                        ),
                    )
                    if step in {"observation", "answer"}:
                        request = ScenarioRequest(**{**request.__dict__, "output_scale": 2})
                    if parent_step is not None:
                        request = ScenarioRequest(
                            **{
                                **request.__dict__,
                                "parent_index": last[(task, parent_step)],
                                "dependency_index": last[(task, dependency_step)],
                            }
                        )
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
    stages = (
        "repo", "search", "file-read", "edit", "compile-fail", "rollback",
        "early-file-revisit", "verified-edit", "test-pass",
    )
    repositories = 8
    for repo in range(repositories):
        parent_by_stage = {
            "repo": None,
            "search": "repo",
            "file-read": "search",
            "edit": "file-read",
            "compile-fail": "edit",
            "rollback": "file-read",
            "early-file-revisit": "rollback",
            "verified-edit": "early-file-revisit",
            "test-pass": "verified-edit",
        }
        for stage in stages:
            key = f"repo-{repo}-{stage}"
            graph.node(_node(
                key,
                None if parent_by_stage[stage] is None else f"repo-{repo}-{parent_by_stage[stage]}",
                1, "tenant_private", repo, f"repository_{stage}",
                f"Repository task {repo} records the {stage} state including exact files, symbols, edit intent, compiler output, and test evidence.",
                reference,
                stable=stage != "test-pass",
            ))
    schedule = (
        ("repo", "search"),
        ("file-read",),
        ("edit",),
        ("compile-fail",),
        ("rollback",),
        ("early-file-revisit",),
        ("verified-edit", "test-pass"),
        (),
    )
    last_stage: dict[tuple[int, str], int] = {}
    for window_index, _window in enumerate(windows.windows):
        for stage in schedule[window_index]:
            for repo in range(repositories):
                parent_stage = {
                    "repo": None, "search": "repo", "file-read": "search",
                    "edit": "file-read", "compile-fail": "edit",
                    "rollback": "file-read", "early-file-revisit": "rollback",
                    "verified-edit": "early-file-revisit", "test-pass": "verified-edit",
                }[stage]
                request = _request(
                    f"repo-{repo}-{stage}", window_index, repo, f"repository_{stage}",
                    f"Advance repository task {repo} through {stage}; keep the failed edit evidence, restore the old parent, and continue only on the verified branch.",
                    repository_stage=stage,
                    branch=(
                        "failed_edit" if stage == "compile-fail"
                        else "rollback_from_old_parent" if stage == "rollback"
                        else "verified_after_rollback"
                    ),
                    semantic_target=(
                        "coding-agent-success-after-rollback"
                        if window_index == 6 and repo == 0 and stage == "test-pass" else ""
                    ),
                    output_probe_target=(
                        "true"
                        if window_index == 6 and repo == 0 and stage == "test-pass" else "false"
                    ),
                )
                parent_index = (
                    None if parent_stage is None else last_stage[(repo, parent_stage)]
                )
                dependency_index = (
                    last_stage.get((repo, "compile-fail"))
                    if stage == "rollback" else parent_index
                )
                current = graph.request(ScenarioRequest(
                    **{
                        **request.__dict__,
                        "parent_index": parent_index,
                        "dependency_index": dependency_index,
                    }
                ))
                last_stage[(repo, stage)] = current
        current_stage = (
            "verified-edit" if window_index == 6
            else schedule[window_index][-1] if schedule[window_index] else "test-pass"
        )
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
            version_key,
            "common-system-schema-examples" if version == "old" else "prefix-old-version",
            1, "public_shared", 0,
            "prefix_version",
            (
                "The old registered prefix version carries the baseline schema, examples, and response contract."
                if version == "old"
                else "The new registered prefix version is the fixed old-to-new transition: it keeps the old contract and adds revised schema fields, examples, and response rules."
            ),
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
                prefix_version=version,
                transition="old" if version == "old" else "old-to-new",
                transition_window="w04",
                semantic_target=(
                    "shared-prefix-old-to-new"
                    if window_index == 4 and tenant == 0 else ""
                ),
                output_probe_target=(
                    "true" if window_index == 4 and tenant == 0 else "false"
                ),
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
                labels = dict(request.labels)
                if family != "multi-turn-rag":
                    labels.pop("semantic_target", None)
                    labels.pop("output_probe_target", None)
                mixed_index = graph.request(
                    ScenarioRequest(
                        key_maps[family][request.leaf_key],
                        window_index,
                        (request.tenant_index + tenant_offsets[family]) % 8,
                        request.semantic_role,
                        request.text,
                        tuple(sorted((*labels.items(), ("subgraph", family)))),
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
                semantic_target=(
                    "symmetric-guard-paired-access"
                    if window_index == 4 and slot == 0 else ""
                ),
                output_probe_target=(
                    "true" if window_index == 4 and slot == 0 else "false"
                ),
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
