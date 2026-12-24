from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from aerospike_sdk.policy import Mode, OpKind, OpShape

from agent_framework_aerospike import resolve_settings
from agent_framework_aerospike._connection import _BEHAVIOR, Connection


def test_behavior_uses_staged_scoped_settings():
    point_write = _BEHAVIOR.get_settings(OpKind.WRITE_RETRYABLE, OpShape.POINT, Mode.AP)
    batch_write = _BEHAVIOR.get_settings(OpKind.WRITE_RETRYABLE, OpShape.BATCH, Mode.AP)
    point_read = _BEHAVIOR.get_settings(OpKind.READ, OpShape.POINT, Mode.AP)
    query_read = _BEHAVIOR.get_settings(OpKind.READ, OpShape.QUERY, Mode.AP)
    assert point_write.send_key is True
    assert batch_write.send_key is True
    assert point_read.send_key is False
    assert query_read.send_key is False
    for settings in (point_write, batch_write, point_read, query_read):
        assert settings.total_timeout == timedelta(seconds=5)
        assert settings.socket_timeout == timedelta(seconds=1)
        assert settings.max_retries == 2


async def connect_with_settings(settings):
    cluster = MagicMock()
    cluster.close = AsyncMock()
    cluster.create_session.return_value = object()
    definition = MagicMock()
    definition.connect = AsyncMock(return_value=cluster)
    connection = Connection(settings)
    with patch(
        "agent_framework_aerospike._connection.ClusterDefinition",
        return_value=definition,
    ):
        await connection.get_session()
    return connection, cluster, definition


async def test_tls_uses_keyword_configuration_exactly_once(tmp_path):
    tls = {
        "ca_file": "ca.pem",
        "tls_name": "cluster-name",
        "client_cert_file": "client.pem",
        "client_key_file": "client-key.pem",
    }
    settings = resolve_settings({"tls": tls}, env_file=tmp_path / "missing")
    connection, _cluster, definition = await connect_with_settings(settings)
    definition.with_tls_config.assert_called_once_with(**tls)
    await connection.aclose()


async def test_plaintext_connection_does_not_configure_tls(tmp_path):
    settings = resolve_settings(env_file=tmp_path / "missing")
    connection, _cluster, definition = await connect_with_settings(settings)
    definition.with_tls_config.assert_not_called()
    await connection.aclose()


async def test_connection_establishment_does_not_vector_gate_kv_users(tmp_path):
    settings = resolve_settings(env_file=tmp_path / "missing")
    connection, cluster, _definition = await connect_with_settings(settings)
    cluster.supports_vector.assert_not_called()
    cluster.supports_query_top_k.assert_not_called()
    await connection.aclose()


async def test_owned_cluster_exposure_delegates_and_hides_injected_sessions(tmp_path):
    settings = resolve_settings(env_file=tmp_path / "missing")
    connection, cluster, _definition = await connect_with_settings(settings)
    child = Connection(parent=connection)
    assert connection._owned_cluster() is cluster
    assert child._owned_cluster() is cluster
    borrowed = Connection(session=object())
    assert borrowed._owned_cluster() is None
    await connection.aclose()


def test_production_modules_use_only_staged_public_interfaces():
    forbidden = [
        "aerospike_async",
        "aerospike_native",
        "OrderByType",
        "ExpOperation",
        "ExpReadFlags",
        "with_op_projection",
        "with_tls_config_of",
        "underlying_client",
        "session._client",
    ]
    source_root = Path(__file__).parents[1] / "src" / "agent_framework_aerospike"
    offenders = []
    for path in source_root.glob("*.py"):
        text = path.read_text()
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.name}: {token}")
    assert offenders == []


class _EmptyStream:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def __aiter__(self):
        async def generate():
            if False:
                yield None

        return generate()


class _EmptyBuilder:
    async def execute(self):
        return _EmptyStream()


async def test_kv_history_use_does_not_vector_gate_shared_connection(tmp_path):
    from agent_framework_aerospike import AerospikeHistoryProvider

    settings = resolve_settings(env_file=tmp_path / "missing")
    connection, cluster, _definition = await connect_with_settings(settings)
    session = MagicMock()
    session.query.return_value = _EmptyBuilder()
    connection._session = session
    history = AerospikeHistoryProvider(application_id="kv-only", settings=settings)
    history.connection = connection
    assert await history.get_messages("session") == []
    cluster.supports_vector.assert_not_called()
    cluster.supports_query_top_k.assert_not_called()
    await connection.aclose()
