import gc
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from agent_framework import VectorStoreCollectionDefinition, VectorStoreField

from agent_framework_aerospike import resolve_settings
from agent_framework_aerospike._connection import Connection
from agent_framework_aerospike._vector_store import AerospikeStore


def mocked_cluster():
    cluster = MagicMock()
    cluster.close = AsyncMock()
    cluster.create_session.return_value = object()
    definition = MagicMock()
    definition.connect = AsyncMock(return_value=cluster)
    return cluster, definition


def patched_connect(definition):
    return patch(
        "agent_framework_aerospike._connection.ClusterDefinition",
        return_value=definition,
    )


def make_connection():
    return Connection(resolve_settings(env_file="/nonexistent-env-file"))


def simple_definition():
    return VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField(
                "vector", name="embedding", type_="list[float]", dimensions=2
            ),
        ]
    )


async def test_same_settings_instances_are_independent():
    cluster_a, def_a = mocked_cluster()
    cluster_b, def_b = mocked_cluster()
    conn_a, conn_b = make_connection(), make_connection()
    with patched_connect(def_a):
        await conn_a.get_session()
    with patched_connect(def_b):
        await conn_b.get_session()
    assert conn_a._cluster is cluster_a
    assert conn_b._cluster is cluster_b
    await conn_a.aclose()
    cluster_a.close.assert_awaited_once()
    # closing one leaves the other fully usable
    assert await conn_b.get_session() is cluster_b.create_session.return_value
    cluster_b.close.assert_not_awaited()
    await conn_b.aclose()


async def test_dropped_instance_does_not_affect_later_instances():
    _cluster_a, def_a = mocked_cluster()
    cluster_b, def_b = mocked_cluster()
    with patched_connect(def_a):
        conn_a = make_connection()
        await conn_a.get_session()
        del conn_a  # dropped without aclose: leaks at most its own cluster
        gc.collect()
    with patched_connect(def_b):
        conn_b = make_connection()
        assert await conn_b.get_session() is cluster_b.create_session.return_value
    await conn_b.aclose()


async def test_foreign_loop_use_fails_fast_and_locally():
    _cluster, definition = mocked_cluster()
    conn = make_connection()
    with patched_connect(definition):
        await conn.get_session()
    # simulate use from a different loop than the one that connected
    conn._loop = MagicMock()
    with pytest.raises(RuntimeError, match="event loops"):
        await conn.get_session()
    # the failure is scoped: a fresh instance is unaffected
    other_cluster, other_def = mocked_cluster()
    other = make_connection()
    with patched_connect(other_def):
        assert await other.get_session() is other_cluster.create_session.return_value
    await other.aclose()


async def test_borrowed_parent_delegates_and_never_closes():
    cluster, definition = mocked_cluster()
    parent = make_connection()
    with patched_connect(definition):
        child = Connection(parent=parent)
        assert await child.get_session() is cluster.create_session.return_value
        await child.aclose()  # poison pill only
        cluster.close.assert_not_awaited()
        with pytest.raises(RuntimeError, match="closed"):
            await child.get_session()
        # parent unaffected by child close
        assert await parent.get_session() is cluster.create_session.return_value
        await parent.aclose()
        cluster.close.assert_awaited_once()


async def test_injected_session_is_never_closed():
    session = object()
    conn = Connection(session=session)
    assert await conn.get_session() is session
    await conn.aclose()
    # injected sessions remain usable by definition; nothing to assert on mocks


async def test_use_after_close_raises():
    conn = Connection(session=object())
    await conn.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await conn.get_session()


def make_store(**kwargs):
    return AerospikeStore(
        settings=resolve_settings(env_file="/nonexistent-env-file"), **kwargs
    )


async def test_store_family_shares_one_cluster():
    cluster, definition = mocked_cluster()
    store = make_store()
    with patched_connect(definition):
        coll_a = store.get_collection(
            dict, definition=simple_definition(), collection_name="a"
        )
        coll_b = store.get_collection(
            dict, definition=simple_definition(), collection_name="b"
        )
        # first use anywhere in the family connects exactly once
        assert (
            await store._backend.connection.get_session()
            is cluster.create_session.return_value
        )
        assert (
            await coll_a._backend.connection.get_session()
            is cluster.create_session.return_value
        )
        assert (
            await coll_b._backend.connection.get_session()
            is cluster.create_session.return_value
        )
        definition.connect.assert_awaited_once()
        await store.aclose()
        cluster.close.assert_awaited_once()


async def test_borrowed_collection_close_leaves_store_usable():
    cluster, definition = mocked_cluster()
    store = make_store()
    with patched_connect(definition):
        coll = store.get_collection(
            dict, definition=simple_definition(), collection_name="a"
        )
        await coll.aclose()
        cluster.close.assert_not_awaited()
        assert (
            await store._backend.connection.get_session()
            is cluster.create_session.return_value
        )
        await store.aclose()


async def test_collection_use_after_store_close_fails_clearly():
    _cluster, definition = mocked_cluster()
    store = make_store()
    with patched_connect(definition):
        coll = store.get_collection(
            dict, definition=simple_definition(), collection_name="a"
        )
        await store.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await coll._backend.connection.get_session()


async def test_dropped_collection_is_garbage_collectable():
    import weakref

    store = make_store()
    coll = store.get_collection(
        dict, definition=simple_definition(), collection_name="a"
    )
    ref = weakref.ref(coll)
    del coll
    gc.collect()
    assert ref() is None


async def test_session_and_connection_combination_rejected():
    from agent_framework_aerospike._vector_store import AerospikeCollection, _Backend

    parent = Connection(session=object())
    with pytest.raises(ValueError, match="either session or connection"):
        _Backend(None, object(), connection=parent)
    with pytest.raises(ValueError, match="either session or connection"):
        AerospikeCollection(
            definition=simple_definition(),
            collection_name="x",
            session=object(),
            connection=parent,
        )


async def test_borrowed_backend_derives_settings_from_root():
    settings = resolve_settings(env_file="/nonexistent-env-file")
    parent = Connection(settings)
    from agent_framework_aerospike._vector_store import _Backend

    backend = _Backend(connection=parent)
    assert backend.settings["namespace"] == settings["namespace"]
    assert backend.settings["port"] == settings["port"]


async def test_borrowed_backend_without_derivable_settings_requires_explicit():
    parent = Connection(session=object())  # no settings carried
    from agent_framework_aerospike._vector_store import _Backend

    with pytest.raises(ValueError, match="settings are required"):
        _Backend(connection=parent)
    # explicit settings still accepted
    settings = resolve_settings(env_file="/nonexistent-env-file")
    backend = _Backend(settings, connection=parent)
    assert backend.settings["namespace"] == settings["namespace"]
