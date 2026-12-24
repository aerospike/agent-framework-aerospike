import importlib.metadata

from agent_framework import Message


def test_core_version_is_the_reviewed_pin():
    assert importlib.metadata.version("agent-framework-core") == "1.26.0"


def test_private_history_helpers_keep_their_contract():
    from agent_framework._compaction import group_messages
    from agent_framework._sessions import filter_new_messages

    stored = [Message("user", ["one"], message_id="1")]
    incoming = [*stored, Message("assistant", ["two"], message_id="2")]
    assert [m.message_id for m in filter_new_messages(stored, incoming)] == ["2"]
    spans = group_messages(list(incoming))
    assert {"group_id", "kind", "start_index", "end_index"} <= set(spans[0])
    assert [(s["start_index"], s["end_index"]) for s in spans] == [(0, 0), (1, 1)]
