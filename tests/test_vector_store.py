import os
import uuid

import pytest
import pytest_asyncio
from agent_framework import Filter, VectorStoreCollectionDefinition, VectorStoreField

from agent_framework_aerospike._vector_store import (
    AerospikeCollection,
    AerospikeStore,
    _TopK,
    checked,
)


def definition(metric="cosine_similarity", dimensions=2, **vector_options):
    return VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField("data", name="text", type_="str"),
            VectorStoreField("data", name="tenant", type_="str", is_indexed=True),
            VectorStoreField(
                "vector",
                name="embedding",
                type_="list[float]",
                dimensions=dimensions,
                distance_function=metric,
                **vector_options,
            ),
        ]
    )


def test_heap_dedupe_and_eviction():
    heap = _TopK(2)
    heap.add("a", 1, "a-old")
    heap.add("b", 2, "b")
    heap.add("a", 3, "a-new")
    heap.add("a", 2, "a-worse")
    heap.add("c", 4, "c")
    heap.add("b", 5, "b-back")
    assert heap.results() == ["b-back", "c"]
    assert len(heap.retained) == 2


def test_heap_memory_bound():
    heap = _TopK(10)
    for i in range(10000):
        heap.add(str(i % 20), i, i)
        assert len(heap.heap) <= 20
        assert len(heap.retained) <= 10
    assert heap.results() == list(reversed(range(9990, 10000)))


@pytest.mark.parametrize(
    "value", [[0.0, 0.0], [1.0], [float("inf"), 1.0], [1e100, 1.0], [True, 1.0]]
)
def test_vector_validation(value):
    collection = AerospikeCollection(
        definition=definition(), collection_name="validation"
    )
    with pytest.raises(ValueError):
        collection._vector(value, collection.definition.vector_fields[0])


@pytest.mark.parametrize("metric", ["manhattan", "hamming"])
def test_metric_refusal(metric):
    with pytest.raises(NotImplementedError):
        AerospikeCollection(definition=definition(metric), collection_name="refusal")


def test_index_refusal():
    with pytest.raises(NotImplementedError):
        AerospikeCollection(
            definition=definition(index_kind="hnsw"), collection_name="refusal"
        )


@pytest_asyncio.fixture
async def collection():
    if not os.getenv("AEROSPIKE_TEST_PORT"):
        pytest.skip("Set AEROSPIKE_TEST_PORT to run server integration tests")
    collection = AerospikeCollection(
        definition=definition(),
        collection_name="test_" + uuid.uuid4().hex,
        port=int(os.environ["AEROSPIKE_TEST_PORT"]),
        ttl_seconds=600,
    )
    await collection.ensure_collection_exists()
    try:
        yield collection
    finally:
        await collection.ensure_collection_deleted()
        await collection.aclose()


@pytest.mark.integration
async def test_lifecycle_and_crud(collection):
    assert await collection.collection_exists()
    records = [
        {"id": "a", "text": "hello", "tenant": "x", "embedding": [1.0, 0.0]},
        {"id": "b", "text": "other", "tenant": "y", "embedding": [0.0, 1.0]},
    ]
    assert await collection.upsert(records, generate_vectors=False) == ["a", "b"]
    actual = await collection.get(keys=["a", "b"], include_vectors=True)
    assert actual == records
    await collection.delete(["a"])
    assert await collection.get(keys=["a"]) == []


@pytest.mark.integration
async def test_search_and_filter(collection):
    await collection.upsert(
        [
            {"id": "a", "text": "hello", "tenant": "x", "embedding": [1.0, 0.0]},
            {"id": "b", "text": "other", "tenant": "y", "embedding": [0.0, 1.0]},
        ],
        generate_vectors=False,
    )
    response = await collection.search(vector=[1.0, 0.0], top=2, include_vectors=True)
    rows = [row async for row in response]
    assert [row["record"]["id"] for row in rows] == ["a", "b"]
    assert [row["score"] for row in rows] == pytest.approx([1.0, 0.0])
    assert response.metadata["score_direction"] == "higher"
    response = await collection.search(
        vector=[1.0, 0.0], filter=Filter("tenant", "eq", "y")
    )
    assert [row["record"]["id"] async for row in response] == ["b"]


@pytest.mark.integration
async def test_fallback_search_omits_vector_payload_and_skips_missing(
    collection, monkeypatch
):
    from agent_framework_aerospike import _vector_store as module

    monkeypatch.setattr(module, "PUSHDOWN_CAP", 0)
    await collection.upsert(
        [{"id": "valid", "text": "valid", "tenant": "x", "embedding": [1.0, 0.0]}],
        generate_vectors=False,
    )
    session = await collection._backend.connection.get_session()
    await checked(
        session.insert(collection._backend.dataset.id(collection._pk("missing")))
        .put(
            {
                "id": "missing",
                "text": "missing",
                "tenant": "x",
                "collection": collection.collection_name,
            }
        )
        .never_expire()
    )

    raw = await collection._inner_search(
        search_type="vector", vector=[1.0, 0.0], top=5, include_vectors=False
    )
    rows = [row async for row in raw]
    assert [row[0]["id"] for row in rows] == ["valid"]
    assert "embedding" not in rows[0][0]
    assert "_af_v_exists" not in rows[0][0]


@pytest.mark.integration
@pytest.mark.parametrize(
    "metric,scores,direction",
    [
        ("cosine_similarity", [1.0, 0.0], "higher"),
        ("DEFAULT", [1.0, 0.0], "higher"),
        ("cosine_distance", [0.0, 1.0], "lower"),
        ("dot_prod", [1.0, 0.0], "higher"),
        ("negative_dot_prod", [-1.0, 0.0], "lower"),
        ("euclidean_distance", [0.0, 2**0.5], "lower"),
        ("euclidean_squared_distance", [0.0, 2.0], "lower"),
    ],
)
async def test_metrics(collection, metric, scores, direction):
    alternate = AerospikeCollection(
        definition=definition(metric),
        collection_name=collection.collection_name,
        port=int(os.environ["AEROSPIKE_TEST_PORT"]),
    )
    await collection.ensure_collection_deleted()
    try:
        await alternate.upsert(
            [
                {"id": "a", "tenant": "x", "text": "a", "embedding": [1.0, 0.0]},
                {"id": "b", "tenant": "x", "text": "b", "embedding": [0.0, 1.0]},
            ],
            generate_vectors=False,
        )
        results = await alternate.search(vector=[1.0, 0.0], top=2)
        rows = [row async for row in results]
        assert [row["record"]["id"] for row in rows] == ["a", "b"]
        assert [row["score"] for row in rows] == pytest.approx(scores)
        assert results.metadata["score_direction"] == direction
        threshold = (scores[0] + scores[1]) / 2
        results = await alternate.search(
            vector=[1.0, 0.0], top=2, score_threshold=threshold
        )
        assert [row["record"]["id"] async for row in results] == ["a"]
        results = await alternate.search(vector=[1.0, 0.0], top=1, skip=1)
        assert [row["record"]["id"] async for row in results] == ["b"]
    finally:
        await alternate.aclose()


@pytest.mark.integration
async def test_fallback_limit_and_isolation(collection, monkeypatch):
    from agent_framework_aerospike import _vector_store as module

    monkeypatch.setattr(module, "PUSHDOWN_CAP", 1)
    await collection.upsert(
        [
            {"id": str(i), "tenant": "x", "text": str(i), "embedding": [1.0, float(i)]}
            for i in range(5)
        ],
        generate_vectors=False,
    )
    results = await collection.search(vector=[1.0, 0.0], top=3)
    assert [row["record"]["id"] async for row in results] == ["0", "1", "2"]
    collection.max_candidates = 2
    with pytest.raises(Exception, match="max_candidates"):
        await collection.search(vector=[1.0, 0.0], top=3)
    other = AerospikeCollection(
        definition=definition(),
        collection_name=collection.collection_name + "_other",
        port=int(os.environ["AEROSPIKE_TEST_PORT"]),
    )
    try:
        assert await other.get(keys=["0"]) == []
        await other.delete(["0"])
        assert len(await collection.get(keys=["0"])) == 1
    finally:
        await other.aclose()


@pytest.mark.integration
async def test_registry_and_definition_mismatch(collection):
    store = AerospikeStore(port=int(os.environ["AEROSPIKE_TEST_PORT"]))
    wrong = store.get_collection(
        dict,
        collection_name=collection.collection_name,
        definition=definition(dimensions=3),
    )
    try:
        assert await store.collection_exists(collection.collection_name)
        assert collection.collection_name in await store.list_collection_names()
        with pytest.raises(ValueError, match="mismatch"):
            await wrong.ensure_collection_exists()
    finally:
        await wrong.aclose()
        await store.aclose()


@pytest.mark.integration
async def test_core_composition(collection):
    from agent_framework import (
        Message,
        VectorCollectionContextProvider,
        VectorStoreHistoryProvider,
    )

    store = AerospikeStore(port=int(os.environ["AEROSPIKE_TEST_PORT"]))
    name = "core_" + uuid.uuid4().hex
    history = VectorStoreHistoryProvider(
        store, application_id="app", collection_name=name
    )
    try:
        await history.save_messages(
            "session", [Message("user", ["hello"], message_id="one")]
        )
        assert [message.text for message in await history.get_messages("session")] == [
            "hello"
        ]
        provider = VectorCollectionContextProvider(
            collection, scope_filter=Filter("tenant", "eq", "x")
        )
        from agent_framework import AgentSession, SessionContext

        context = SessionContext(input_messages=[])
        await provider.before_run(
            agent=None, session=AgentSession(), context=context, state={}
        )
        assert {"upsert", "get", "delete", "search"} <= {
            tool.name for tool in context.tools
        }
    finally:
        await store.ensure_collection_deleted(name)
        await history._collection.aclose()
        await store.aclose()


@pytest.mark.integration
async def test_vector_ttl_registry_and_filter_group(collection):
    from agent_framework import FilterGroup

    from agent_framework_aerospike._vector_store import checked

    await collection.upsert(
        [{"id": "a", "text": "hello", "tenant": "x", "embedding": [1.0, 0.0]}],
        generate_vectors=False,
    )
    backend = collection._backend
    session = await backend.connection.get_session()
    record = (await checked(session.query(backend.dataset.id(collection._pk("a")))))[
        0
    ].record
    registry = (
        await checked(session.query(backend.registry.id(collection.collection_name)))
    )[0].record
    assert 590 <= record.ttl <= 600
    assert registry.ttl is None
    assert any(
        index["bin"] == "tenant" and index["type"] == "string"
        for index in await session.list_indexes()
    )
    result = await collection.search(
        vector=[1.0, 0.0],
        filter=FilterGroup(
            "and", [Filter("tenant", "eq", "x"), Filter("text", "eq", "hello")]
        ),
    )
    assert [row["record"]["id"] async for row in result] == ["a"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "op,value,expected",
    [
        ("eq", 3.0, True),
        ("ne", True, True),
        ("in", [True, 3.0], True),
        ("gte", 2.5, True),
        ("lt", 2.5, False),
    ],
)
async def test_numeric_filter_server_semantics(collection, op, value, expected):
    from agent_framework_aerospike._filters import translate_filter
    from agent_framework_aerospike._vector_store import checked

    backend = collection._backend
    session = await backend.connection.get_session()
    key = backend.dataset.id(collection._pk("numeric"))
    await checked(
        session.upsert(key)
        .put({"number": 3, "collection": collection.collection_name})
        .expire_record_after_seconds(600)
    )
    rows = await checked(
        session.query(key).where(translate_filter(Filter("number", op, value)))
    )
    assert bool(rows) is expected


class _WriteRow:
    is_ok = True
    record = None
    result_code = 0

    def or_raise(self):
        return None


class _WriteStream:
    def __init__(self, rows):
        self.rows = rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def __aiter__(self):
        async def generate():
            for row in self.rows:
                yield row

        return generate()


class _WriteSession:
    def __init__(self):
        self.batches = []
        self.pending = []
        self.current_key = None
        self.ttls = []

    def replace(self, key):
        self.current_key = key
        return self

    def put(self, bins):
        self.pending.append((self.current_key, dict(bins)))
        return self

    def expire_record_after_seconds(self, ttl):
        self.ttls.append(ttl)
        return self

    def expiry_from_server_default(self):
        self.ttls.append(None)
        return self

    async def execute(self):
        batch = self.pending
        self.pending = []
        self.batches.append(batch)
        return _WriteStream([_WriteRow() for _ in batch])


async def test_inner_upsert_uses_chained_replace_batches_ttl_and_row_counts(
    monkeypatch,
):
    session = _WriteSession()
    collection = AerospikeCollection(
        definition=definition(),
        collection_name="writes",
        session=session,
        ttl_seconds=30,
    )
    collection._capability_checked = True

    async def noop():
        return None

    monkeypatch.setattr(collection, "ensure_collection_exists", lambda **kwargs: noop())
    monkeypatch.setattr("agent_framework_aerospike._vector_store._BATCH_SIZE", 2)
    records = [
        {"id": "a", "text": "first", "tenant": "x", "embedding": [1.0, 0.0]},
        {"id": "b", "text": "second", "tenant": "x", "embedding": [1.0, 0.0]},
        {"id": "a", "text": "coalesced", "tenant": "x", "embedding": [1.0, 0.0]},
    ]
    assert await collection._inner_upsert(records) == ["a", "b", "a"]
    assert [len(batch) for batch in session.batches] == [2]
    keys = [str(key.value) for key, bins in session.batches[0]]
    assert keys == ["writes:a", "writes:b"]
    assert [bins["text"] for key, bins in session.batches[0]] == ["coalesced", "second"]
    assert session.ttls == [30, 30]
    await collection.aclose()


@pytest.mark.integration
async def test_pushdown_missing_vector_skips_and_returned_malformed_vector_raises(
    collection,
):
    from aerospike_sdk import Vector, VectorElementType

    await collection.upsert(
        [{"id": "valid", "text": "valid", "tenant": "x", "embedding": [1.0, 0.0]}],
        generate_vectors=False,
    )
    session = await collection._backend.connection.get_session()

    async def insert(key, bins):
        await checked(
            session.insert(collection._backend.dataset.id(collection._pk(key)))
            .put(bins)
            .never_expire()
        )

    await insert(
        "missing",
        {
            "id": "missing",
            "text": "missing",
            "tenant": "x",
            "collection": collection.collection_name,
        },
    )
    rows = [row async for row in await collection.search(vector=[1.0, 0.0], top=2)]
    assert [row["record"]["id"] for row in rows] == ["valid"]

    await insert(
        "wrong-dimension",
        {
            "id": "wrong-dimension",
            "text": "bad",
            "tenant": "x",
            "collection": collection.collection_name,
            "embedding": Vector([1.0], VectorElementType.FLOAT32),
        },
    )
    with pytest.raises(ValueError, match="score"):
        [row async for row in await collection.search(vector=[1.0, 0.0], top=3)]


@pytest.mark.integration
async def test_injected_session_capability_probe(collection):
    session = await collection._backend.connection.get_session()
    injected = AerospikeCollection(
        definition=definition(),
        collection_name=collection.collection_name,
        session=session,
    )
    try:
        await injected.ensure_collection_exists()
        assert injected._capability_checked is True
    finally:
        await injected.aclose()
