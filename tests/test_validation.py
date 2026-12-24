import pytest
from agent_framework import VectorStoreCollectionDefinition, VectorStoreField

from agent_framework_aerospike import AerospikeCollection, AerospikeHistoryProvider


@pytest.mark.parametrize(
    "name", ["collection", "_af_score", "_af_v_exists", "x" * 16, "字" * 6]
)
def test_invalid_bin_name(name):
    definition = VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField("data", name=name),
        ]
    )
    with pytest.raises(ValueError):
        AerospikeCollection(definition=definition, collection_name="invalid")


def test_fulltext_field_refused():
    definition = VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField("data", name="text", is_full_text_indexed=True),
        ]
    )
    with pytest.raises(NotImplementedError, match="full-text"):
        AerospikeCollection(definition=definition, collection_name="invalid")


async def test_hybrid_refused_before_io():
    definition = VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField("vector", name="embedding", dimensions=2),
        ]
    )
    collection = AerospikeCollection(definition=definition, collection_name="invalid")
    with pytest.raises(NotImplementedError):
        await collection.search("text", vector=[1.0, 0.0], search_type="keyword_hybrid")
    await collection.aclose()


async def test_unknown_order_by_field_rejected_before_io():
    definition = VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField("data", name="text", type_="str"),
        ]
    )
    collection = AerospikeCollection(definition=definition, collection_name="invalid")
    with pytest.raises(ValueError, match="unknown order_by field 'missing'"):
        await collection.get(order_by={"missing": True})
    await collection.aclose()


async def test_borrowed_history_session():
    from unittest.mock import MagicMock

    session = MagicMock()
    history = AerospikeHistoryProvider(application_id="borrowed", session=session)
    await history.aclose()
    session.close.assert_not_called()


@pytest.mark.parametrize(
    "op,value",
    [("eq", 3.0), ("ne", True), ("in", [True, 3.0]), ("gte", 2.5), ("lt", 3.5)],
)
def test_numeric_filter_compiles_without_mixed_native_types(op, value):
    from agent_framework import Filter

    from agent_framework_aerospike._filters import translate_filter

    assert translate_filter(Filter("value", op, value)).base64()


def test_staged_float32_dimension_ceiling():
    base = [
        VectorStoreField("key", name="id", type_="str"),
    ]
    accepted = VectorStoreCollectionDefinition(
        [
            *base,
            VectorStoreField("vector", name="embedding", dimensions=65536),
        ]
    )
    AerospikeCollection(definition=accepted, collection_name="valid_ceiling")
    rejected = VectorStoreCollectionDefinition(
        [
            *base,
            VectorStoreField("vector", name="embedding", dimensions=65537),
        ]
    )
    with pytest.raises(ValueError, match="65536"):
        AerospikeCollection(definition=rejected, collection_name="invalid_ceiling")
