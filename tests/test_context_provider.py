import os
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agent_framework import AgentResponse, AgentSession, Message, SessionContext

from agent_framework_aerospike._context_provider import AerospikeContextProvider


class Embeddings:
    async def get_embeddings(self, values, *, options=None):
        return [SimpleNamespace(vector=[1.0, 0.0]) for value in values]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"application_id": "app"},
        {"application_id": "app", "embedding_generator": Embeddings()},
        {"embedding_generator": Embeddings(), "collection_name": "memories"},
    ],
)
def test_validation(options):
    with pytest.raises(ValueError):
        AerospikeContextProvider(**options)


async def test_empty_input():
    provider = AerospikeContextProvider(
        application_id="app",
        embedding_generator=Embeddings(),
        collection_name="empty",
        dimensions=2,
    )
    provider.collection.search = AsyncMock()
    context = SessionContext(input_messages=[Message("user", ["   "])])
    await provider.before_run(
        agent=None, session=AgentSession(), context=context, state={}
    )
    provider.collection.search.assert_not_awaited()
    assert context.context_messages == {}
    await provider.aclose()


@pytest.mark.integration
@pytest.mark.parametrize(
    "scopes,other_scopes",
    [
        ({"application_id": "app"}, {"application_id": "other"}),
        (
            {"application_id": "app", "user_id": "alice"},
            {"application_id": "app", "user_id": "bob"},
        ),
        (
            {"application_id": "app", "user_id": "alice"},
            {"application_id": "other", "user_id": "alice"},
        ),
    ],
)
async def test_memory_roundtrip_and_scope_isolation(scopes, other_scopes):
    if not os.getenv("AEROSPIKE_TEST_PORT"):
        pytest.skip("Set AEROSPIKE_TEST_PORT for integration tests")
    name = "memory_" + uuid.uuid4().hex
    provider = AerospikeContextProvider(
        **scopes,
        embedding_generator=Embeddings(),
        collection_name=name,
        dimensions=2,
        port=int(os.environ["AEROSPIKE_TEST_PORT"]),
    )
    other = AerospikeContextProvider(
        **other_scopes,
        embedding_generator=Embeddings(),
        collection_name=name,
        dimensions=2,
        port=int(os.environ["AEROSPIKE_TEST_PORT"]),
    )
    try:
        context = SessionContext(
            input_messages=[Message("user", ["I like tea"], message_id="input")]
        )
        context._response = AgentResponse(
            messages=[Message("assistant", ["Noted"], message_id="output")]
        )
        session = AgentSession(session_id="first")
        await provider.after_run(agent=None, session=session, context=context, state={})
        await provider.after_run(agent=None, session=session, context=context, state={})
        stored = await provider.collection.get(filter=None, top=10)
        assert len(stored) == 2
        query = SessionContext(input_messages=[Message("user", ["What do I like?"])])
        await provider.before_run(
            agent=None,
            session=AgentSession(session_id="second"),
            context=query,
            state={},
        )
        assert "I like tea" in query.context_messages[provider.source_id][0].text
        isolated = SessionContext(input_messages=[Message("user", ["What do I like?"])])
        await other.before_run(
            agent=None, session=AgentSession(), context=isolated, state={}
        )
        assert isolated.context_messages == {}
    finally:
        await provider.collection.ensure_collection_deleted()
        await provider.aclose()
        await other.aclose()


@pytest.mark.parametrize(
    "scopes,primary",
    [
        ({"application_id": "app"}, "application_id"),
        ({"agent_id": "agent", "application_id": "app"}, "agent_id"),
        ({"user_id": "user", "agent_id": "agent", "application_id": "app"}, "user_id"),
    ],
)
async def test_primary_scope_selection(scopes, primary):
    from aerospike_sdk import Filter as IndexFilter
    from agent_framework import SearchResults

    provider = AerospikeContextProvider(
        **scopes,
        embedding_generator=Embeddings(),
        collection_name="selection",
        dimensions=2,
    )
    provider.collection.ensure_collection_exists = AsyncMock()
    provider.collection.search = AsyncMock(return_value=SearchResults([]))
    context = SessionContext(input_messages=[Message("user", ["question"])])
    await provider.before_run(
        agent=None, session=AgentSession(), context=context, state={}
    )
    options = provider.collection.search.call_args.kwargs
    assert str(options["operation_options"]["index_predicate"]) == str(
        IndexFilter.equal(primary, scopes[primary])
    )
    assert options["top"] == 10
    for name in scopes:
        if name != primary:
            assert name in str(options["filter"])
    await provider.aclose()


async def test_message_eligibility_and_ttl():
    provider = AerospikeContextProvider(
        user_id="user",
        embedding_generator=Embeddings(),
        collection_name="eligibility",
        dimensions=2,
        ttl_seconds=3600,
    )
    provider.collection.upsert = AsyncMock()
    context = SessionContext(
        input_messages=[
            Message("user", ["yes"]),
            Message("tool", ["not a memory"]),
            Message("assistant", []),
            Message("system", ["system text"]),
        ]
    )
    context._response = AgentResponse(messages=[Message("assistant", ["reply"])])
    await provider.after_run(
        agent=None,
        session=AgentSession(session_id="session"),
        context=context,
        state={},
    )
    records = provider.collection.upsert.call_args.args[0]
    assert {record["content"] for record in records} == {"yes", "system text", "reply"}
    assert provider.collection._backend.ttl_seconds == 3600
    await provider.aclose()
