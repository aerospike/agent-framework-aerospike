import gc
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aerospike_sdk import (
    AerospikeError,
    ResultCode,
)
from aerospike_sdk import (
    ConnectionError as AerospikeConnectionError,
)
from aerospike_sdk import (
    TimeoutError as AerospikeTimeoutError,
)
from agent_framework import VectorStoreCollectionDefinition, VectorStoreField

from agent_framework_aerospike._vector_store import _SCORE, AerospikeCollection


def definition():
    return VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField("vector", name="embedding", dimensions=2),
        ]
    )


async def test_index_cache_is_idempotent_and_does_not_retain_session():
    session = MagicMock()
    builder = session.index.return_value
    builder.on_bin.return_value = builder
    builder.named.return_value = builder
    builder.string.return_value = builder
    builder.create = AsyncMock(
        return_value=SimpleNamespace(wait_till_complete=AsyncMock())
    )
    collection = AerospikeCollection(
        definition=definition(), collection_name="cache", session=session
    )
    await collection._index("collection", "string")
    await collection._index("collection", "string")
    builder.create.assert_awaited_once()
    reference = weakref.ref(session)
    await collection.aclose()
    del collection, session, builder
    gc.collect()
    assert reference() is None


class Stream:
    def __init__(self, rows=()):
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


class SuccessfulBuilder:
    def __init__(self, rows=()):
        self.rows = rows

    async def execute(self):
        return Stream(self.rows)


def successful_row(score=1.0):
    return SimpleNamespace(
        is_ok=True,
        record=SimpleNamespace(bins={_SCORE: score}),
        result_code=ResultCode.OK,
        or_raise=lambda: None,
    )


def configure_probe_success(session, score=1.0):
    insert_builder = SuccessfulBuilder()
    session.insert.return_value.put.return_value.never_expire.return_value = (
        insert_builder
    )
    query_builder = SuccessfulBuilder([successful_row(score)])
    session.query.return_value.bin.return_value.select_from.return_value = query_builder
    session.delete.return_value = SuccessfulBuilder()
    return insert_builder, query_builder


def probe_failure_session(fault):
    session = MagicMock()
    session.info.return_value.build = AsyncMock(return_value={"8.2.1.0"})
    session.insert.side_effect = fault
    session.delete.return_value = SuccessfulBuilder()
    return session


@pytest.mark.parametrize(
    "versions",
    [
        set(),
        {"7.2.0.0"},
        {"8.2.0.1"},
        {"8.2.1.0", "7.2.0.0"},
        {"8.1.3.0-99-gf51e03f19"},
    ],
)
async def test_every_node_must_pass_version_check(versions):
    session = MagicMock()
    session.info.return_value.build = AsyncMock(return_value=versions)
    collection = AerospikeCollection(
        definition=definition(), collection_name="old_server", session=session
    )
    with pytest.raises(RuntimeError, match=r"8\.2\.1"):
        await collection._capability()
    session.insert.assert_not_called()
    assert collection._capability_checked is False
    await collection.aclose()


async def test_injected_session_probe_success_uses_staged_vector_distance():
    session = MagicMock()
    session.info.return_value.build = AsyncMock(return_value={"8.2.1.0"})
    configure_probe_success(session)
    collection = AerospikeCollection(
        definition=definition(), collection_name="probe_success", session=session
    )
    await collection._capability()
    assert collection._capability_checked is True
    session.insert.assert_called_once()
    session.query.assert_called_once()
    session.delete.assert_called_once()
    await collection.aclose()


@pytest.mark.parametrize(
    "error_type", [AerospikeTimeoutError, AerospikeConnectionError]
)
async def test_probe_operational_errors_are_not_mislabeled(error_type):
    fault = error_type("probe failed")
    collection = AerospikeCollection(
        definition=definition(),
        collection_name="probe_fault",
        session=probe_failure_session(fault),
    )
    with pytest.raises(error_type, match="probe failed") as exc_info:
        await collection._capability()
    assert exc_info.value is fault
    assert collection._capability_checked is False
    await collection.aclose()


@pytest.mark.parametrize(
    "result_code", [ResultCode.PARAMETER_ERROR, ResultCode.UNSUPPORTED_FEATURE]
)
async def test_probe_unsupported_feature_is_labeled_as_missing_vector_support(
    result_code,
):
    fault = AerospikeError("unsupported", result_code=result_code)
    collection = AerospikeCollection(
        definition=definition(),
        collection_name="unsupported_probe",
        session=probe_failure_session(fault),
    )
    with pytest.raises(RuntimeError, match=r"8\.2\.1") as exc_info:
        await collection._capability()
    assert exc_info.value.__cause__ is fault
    assert collection._capability_checked is False
    await collection.aclose()


async def test_injected_probe_can_be_retried_after_upgrade():
    session = MagicMock()
    session.info.return_value.build = AsyncMock(side_effect=[{"8.2.0.1"}, {"8.2.1.0"}])
    configure_probe_success(session)
    collection = AerospikeCollection(
        definition=definition(), collection_name="retry_probe", session=session
    )
    with pytest.raises(RuntimeError, match=r"8\.2\.1"):
        await collection._capability()
    await collection._capability()
    assert collection._capability_checked is True
    await collection.aclose()


@pytest.mark.parametrize(
    "vector,top_k",
    [(False, True), (True, False), (False, False)],
)
async def test_owned_cluster_capability_failures(monkeypatch, vector, top_k):
    cluster = MagicMock()
    cluster.supports_vector.return_value = vector
    cluster.supports_query_top_k.return_value = top_k
    collection = AerospikeCollection(
        definition=definition(), collection_name="owned_failure", session=object()
    )
    monkeypatch.setattr(
        collection._backend.connection, "_owned_cluster", lambda: cluster
    )
    with pytest.raises(RuntimeError, match=r"8\.2\.1"):
        await collection._capability()
    assert collection._capability_checked is False


async def test_owned_cluster_capability_success_skips_injected_probe(monkeypatch):
    cluster = MagicMock()
    cluster.supports_vector.return_value = True
    cluster.supports_query_top_k.return_value = True
    session = MagicMock()
    collection = AerospikeCollection(
        definition=definition(), collection_name="owned_success", session=session
    )
    monkeypatch.setattr(
        collection._backend.connection, "_owned_cluster", lambda: cluster
    )
    await collection._capability()
    assert collection._capability_checked is True
    session.info.assert_not_called()
    session.insert.assert_not_called()


async def test_owned_cluster_capability_can_be_retried(monkeypatch):
    cluster = MagicMock()
    cluster.supports_vector.side_effect = [False, True]
    cluster.supports_query_top_k.return_value = True
    collection = AerospikeCollection(
        definition=definition(), collection_name="owned_retry", session=object()
    )
    monkeypatch.setattr(
        collection._backend.connection, "_owned_cluster", lambda: cluster
    )
    with pytest.raises(RuntimeError, match=r"8\.2\.1"):
        await collection._capability()
    await collection._capability()
    assert collection._capability_checked is True
