import asyncio
import contextlib
import os
import uuid

import pytest
import pytest_asyncio
from agent_framework import Message

from agent_framework_aerospike._history_provider import AerospikeHistoryProvider


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"application_id": ""},
        {"application_id": "app", "max_messages": -1},
        {"application_id": "app", "ttl_seconds": 0},
    ],
)
def test_constructor_validation(options):
    with pytest.raises(ValueError):
        AerospikeHistoryProvider(**options)


@pytest_asyncio.fixture
async def history():
    if not os.getenv("AEROSPIKE_TEST_PORT"):
        pytest.skip("Set AEROSPIKE_TEST_PORT for integration tests")
    provider = AerospikeHistoryProvider(
        application_id=uuid.uuid4().hex,
        port=int(os.environ["AEROSPIKE_TEST_PORT"]),
        ttl_seconds=600,
    )
    try:
        yield provider
    finally:
        await provider.clear("session")
        await provider.aclose()


@pytest.mark.integration
async def test_roundtrip_replay_and_clear(history):
    messages = [
        Message("user", ["hello"], message_id="1"),
        Message("assistant", ["hi"], message_id="2"),
    ]
    await history.save_messages("session", messages)
    await history.save_messages("session", messages)
    assert [m.to_dict() for m in await history.get_messages("session")] == [
        m.to_dict() for m in messages
    ]
    await history.clear("session")
    assert await history.get_messages("session") == []


@pytest.mark.integration
async def test_trim_and_replay(history):
    history.max_messages = 2
    messages = [
        Message("user" if i % 2 == 0 else "assistant", [str(i)], message_id=str(i))
        for i in range(6)
    ]
    await history.save_messages("session", messages[:4])
    assert [m.text for m in await history.get_messages("session")] == ["2", "3"]
    await history.save_messages("session", messages)
    assert [m.text for m in await history.get_messages("session")] == ["4", "5"]


@pytest.mark.integration
async def test_sequence_allocation_and_gaps(history):
    scope = history._scope("session")
    allocations = await asyncio.gather(
        *(history._allocate(scope, 3) for _ in range(10))
    )
    assert len({seq for block in allocations for seq in block}) == 30
    assert await history.get_messages("session") == []
    await history.save_messages("session", [Message("user", ["after gap"])])
    assert [m.text for m in await history.get_messages("session")] == ["after gap"]


@pytest.mark.integration
async def test_repeated_user_turns(history):
    await history.save_messages("session", [Message("user", ["again"])])
    await history.save_messages("session", [Message("user", ["again"])])
    assert len(await history.get_messages("session")) == 2


@pytest.mark.integration
async def test_ttl_and_trim_expiration(history):
    from agent_framework_aerospike._vector_store import checked

    await history.save_messages(
        "session", [Message("user", ["one"]), Message("assistant", ["two"])]
    )
    session = await history.connection.get_session()
    scope = history._scope("session")
    meta = (await checked(session.query(history.dataset.id(scope + "|session"))))[
        0
    ].record
    message = (await checked(session.query(history.dataset.id(scope + "|msg|0"))))[
        0
    ].record
    assert 590 <= meta.ttl <= 600
    assert 590 <= message.ttl <= 600
    history.max_messages = 1
    await history._trim(scope)
    trimmed = (await checked(session.query(history.dataset.id(scope + "|session"))))[
        0
    ].record
    assert meta.ttl - 2 <= trimmed.ttl <= meta.ttl
    assert trimmed.bins["trim_floor"] == 1
    await checked(
        session.insert(history.dataset.id(scope + "|msg|0"))
        .put({"seq": 0, "payload": Message("user", ["resurrected"]).to_json()})
        .never_expire()
    )
    assert [message.text for message in await history.get_messages("session")] == [
        "two"
    ]


@pytest.mark.integration
async def test_collision_does_not_overwrite(history):
    from agent_framework_aerospike._vector_store import checked

    session = await history.connection.get_session()
    scope = history._scope("session")
    old = Message("user", ["stale"], message_id="old").to_json()
    await checked(
        session.insert(history.dataset.id(scope + "|msg|0"))
        .put({"seq": 0, "payload": old})
        .never_expire()
    )
    await history.save_messages("session", [Message("user", ["new"], message_id="new")])
    stored = (await checked(session.query(history.dataset.id(scope + "|msg|0"))))[
        0
    ].record.bins["payload"]
    assert stored == old
    assert "new" in [message.text for message in await history.get_messages("session")]


@pytest.mark.integration
async def test_clear_retains_sequence_metadata(history):
    scope = history._scope("session")
    await history.save_messages(
        "session",
        [
            Message("user", ["one"], message_id="one"),
            Message("assistant", ["two"], message_id="two"),
        ],
    )
    before = await history._meta(scope)
    assert before is not None
    await history.clear("session")
    after = await history._meta(scope)
    assert after is not None
    assert after["next_seq"] >= before["next_seq"]
    assert await history.get_messages("session") == []


@pytest.mark.integration
async def test_positions_allocated_before_clear_are_not_reused(history):
    from agent_framework_aerospike._vector_store import checked

    scope = history._scope("session")
    await history.save_messages(
        "session",
        [
            Message("user", ["one"], message_id="one"),
            Message("assistant", ["two"], message_id="two"),
        ],
    )
    before = await history._meta(scope)
    assert before is not None
    await history.clear("session")
    await history.save_messages("session", [Message("user", ["new"], message_id="new")])

    session = await history.connection.get_session()
    keys = history.dataset.ids(
        *(f"{scope}|msg|{seq}" for seq in range(before["next_seq"] + 1))
    )
    rows = await checked(session.query(*keys), missing_ok=True)
    new_positions = [
        row.record.bins["seq"]
        for row in rows
        if row.record is not None
        and Message.from_json(row.record.bins["payload"]).text == "new"
    ]
    assert new_positions == [before["next_seq"]]


@pytest.mark.integration
async def test_clear_wins_over_concurrent_save_without_corruption(monkeypatch):
    if not os.getenv("AEROSPIKE_TEST_PORT"):
        pytest.skip("Set AEROSPIKE_TEST_PORT for integration tests")
    application_id = uuid.uuid4().hex
    port = int(os.environ["AEROSPIKE_TEST_PORT"])
    writer_a = AerospikeHistoryProvider(
        application_id=application_id, port=port, ttl_seconds=600
    )
    writer_b = AerospikeHistoryProvider(
        application_id=application_id, port=port, ttl_seconds=600
    )
    clearer = AerospikeHistoryProvider(
        application_id=application_id, port=port, ttl_seconds=600
    )
    save_task = None
    resume_writer = asyncio.Event()
    try:
        reached_vulnerable_point = asyncio.Event()
        real_occupied = writer_a._occupied
        first = True

        async def pause_after_occupied_check(scope, allocations):
            nonlocal first
            occupied = await real_occupied(scope, allocations)
            if first:
                first = False
                reached_vulnerable_point.set()
                await resume_writer.wait()
            return occupied

        monkeypatch.setattr(writer_a, "_occupied", pause_after_occupied_check)
        original = [
            Message("user", [name], message_id=name) for name in ("a", "b", "c")
        ]
        save_task = asyncio.create_task(writer_a.save_messages("session", original))
        await asyncio.wait_for(reached_vulnerable_point.wait(), timeout=2)

        await clearer.clear("session")
        await writer_b.save_messages(
            "session", [Message("user", ["x"], message_id="x")]
        )

        resume_writer.set()
        await save_task
        save_task = None

        texts = [message.text for message in await writer_a.get_messages("session")]
        assert texts == ["x"]
    finally:
        if save_task is not None:
            resume_writer.set()
            save_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(save_task, timeout=2)
        await clearer.clear("session")
        await writer_a.aclose()
        await writer_b.aclose()
        await clearer.aclose()


@pytest.mark.integration
async def test_collision_preserves_chronological_order(history):
    from agent_framework_aerospike._vector_store import checked

    session = await history.connection.get_session()
    scope = history._scope("session")
    for seq in (0, 1):
        stale = Message("user", [f"stale{seq}"], message_id=f"old{seq}").to_json()
        await checked(
            session.insert(history.dataset.id(f"{scope}|msg|{seq}"))
            .put({"seq": seq, "payload": stale})
            .never_expire()
        )
    await history.save_messages(
        "session",
        [Message("user", [name], message_id=name) for name in ("a", "b", "c")],
    )
    texts = [message.text for message in await history.get_messages("session")]
    assert texts == ["stale0", "stale1", "a", "b", "c"]


@pytest.mark.integration
async def test_large_batch_collision_preserves_order(history):
    from agent_framework_aerospike._vector_store import _BATCH_SIZE, checked

    session = await history.connection.get_session()
    scope = history._scope("session")
    stale = Message("user", ["stale"], message_id="old").to_json()
    await checked(
        session.insert(history.dataset.id(f"{scope}|msg|{_BATCH_SIZE + 1}"))
        .put({"seq": _BATCH_SIZE + 1, "payload": stale})
        .never_expire()
    )
    names = [f"m{i}" for i in range(_BATCH_SIZE + 5)]
    await history.save_messages(
        "session", [Message("user", [n], message_id=n) for n in names]
    )
    texts = [message.text for message in await history.get_messages("session")]
    assert [t for t in texts if t != "stale"] == names


@pytest.mark.integration
async def test_scope_and_disabled_retention(history):
    from urllib.parse import unquote

    other = AerospikeHistoryProvider(
        application_id=unquote(history._prefix.split("|")[2]),
        tenant_id="other",
        port=int(os.environ["AEROSPIKE_TEST_PORT"]),
    )
    try:
        await history.save_messages("session", [Message("user", ["private"])])
        assert await other.get_messages("session") == []
        assert await history.get_messages("another-session") == []
        history.max_messages = 0
        await history.save_messages("session", [Message("user", ["not saved"])])
        assert [message.text for message in await history.get_messages("session")] == [
            "private"
        ]
    finally:
        await other.aclose()


@pytest.mark.integration
async def test_replay_after_trim_without_ids(history):
    history.max_messages = 2
    messages = [
        Message("user" if i % 2 == 0 else "assistant", [str(i)]) for i in range(6)
    ]
    await history.save_messages("session", messages[:4])
    await history.save_messages("session", messages)
    assert [message.text for message in await history.get_messages("session")] == [
        "4",
        "5",
    ]


def test_tool_group_trim_does_not_mutate_input():
    from agent_framework_aerospike._history_provider import _trim_start_index

    messages = [
        Message("user", ["ask"]),
        Message(
            "assistant",
            [
                {
                    "type": "function_call",
                    "call_id": "c",
                    "name": "tool",
                    "arguments": "{}",
                }
            ],
        ),
        Message(
            "tool", [{"type": "function_result", "call_id": "c", "result": "done"}]
        ),
        Message("assistant", ["answer"]),
    ]
    assert _trim_start_index(messages, 2) == 3
    assert all(message.message_id is None for message in messages)


async def test_no_nsup_error_is_clear():
    from unittest.mock import AsyncMock

    from aerospike_sdk import AerospikeError, ResultCode

    history = AerospikeHistoryProvider(application_id="nsup", ttl_seconds=60)
    history._save = AsyncMock(
        side_effect=AerospikeError("forbidden", result_code=ResultCode.FAIL_FORBIDDEN)
    )
    with pytest.raises(RuntimeError, match="nsup-period"):
        await history.save_messages("session", [Message("user", ["ttl"])])
    await history.aclose()


@pytest.mark.integration
async def test_stale_trimmer_cannot_move_floor_backwards(history, monkeypatch):
    from unittest.mock import AsyncMock

    await history.save_messages(
        "session", [Message("user", [str(i)], message_id=str(i)) for i in range(4)]
    )
    scope = history._scope("session")
    stale = await history._read(scope)
    history.max_messages = 2
    await history._trim(scope)
    history.max_messages = 3
    monkeypatch.setattr(history, "_read", AsyncMock(return_value=stale))
    await history._trim(scope)
    assert (await history._meta(scope))["trim_floor"] == 2


@pytest.mark.integration
async def test_server_no_nsup_rejection(history):
    if os.getenv("AEROSPIKE_TEST_NSUP_ADMIN") != "1":
        pytest.skip(
            "Opt in only on a disposable test node with AEROSPIKE_TEST_NSUP_ADMIN=1"
        )
    session = await history.connection.get_session()
    namespace = history.settings["namespace"]
    response = await session.info(f"get-config:context=namespace;id={namespace}")
    values = dict(
        part.split("=", 1)
        for value in response.values()
        for part in value.split(";")
        if "=" in part
    )
    previous = int(values["nsup-period"])
    try:
        response = await session.info(
            f"set-config:context=namespace;id={namespace};nsup-period=0"
        )
        assert set(response.values()) == {"ok"}
        with pytest.raises(RuntimeError, match="nsup-period"):
            await history.save_messages("session", [Message("user", ["ttl rejected"])])
    finally:
        response = await session.info(
            f"set-config:context=namespace;id={namespace};nsup-period={previous}"
        )
        assert set(response.values()) == {"ok"}


@pytest.mark.integration
async def test_clear_advances_trim_floor(history):
    messages = [
        Message("user" if i % 2 == 0 else "assistant", [str(i)], message_id=str(i))
        for i in range(500)
    ]
    await history.save_messages("session", messages)
    await history.clear("session")
    meta = await history._meta(history._scope("session"))
    assert meta is not None
    assert meta["trim_floor"] == meta["next_seq"] == 500
    assert await history.get_messages("session") == []
    await history.save_messages("session", [Message("user", ["new"], message_id="new")])
    assert [m.text for m in await history.get_messages("session")] == ["new"]


@pytest.mark.integration
async def test_clear_skips_dead_sequence_scan(history):
    messages = [
        Message("user" if i % 2 == 0 else "assistant", [str(i)], message_id=str(i))
        for i in range(500)
    ]
    await history.save_messages("session", messages)
    await history.clear("session")
    session = await history.connection.get_session()
    keys_probed = []
    original_query = session.query

    def spy(*args, **kwargs):
        keys_probed.append(len(args))
        return original_query(*args, **kwargs)

    session.query = spy
    try:
        assert await history.get_messages("session") == []
    finally:
        session.query = original_query
    assert keys_probed == [1]
