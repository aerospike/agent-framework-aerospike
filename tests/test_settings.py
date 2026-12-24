import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_framework_aerospike import resolve_settings
from agent_framework_aerospike._connection import Connection


def test_defaults(monkeypatch, tmp_path):
    for name in tuple(os.environ):
        if name.startswith("AEROSPIKE_"):
            monkeypatch.delenv(name)
    settings = resolve_settings(env_file=tmp_path / "missing")
    assert settings["hosts"] == ("127.0.0.1",)
    assert settings["port"] == 3000
    assert settings["namespace"] == "test"


def test_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("AEROSPIKE_NAMESPACE", "environment")
    monkeypatch.setenv("AEROSPIKE_PORT", "4000")
    env = tmp_path / ".env"
    env.write_text("AEROSPIKE_NAMESPACE=file\nAEROSPIKE_HOSTS=a,b\n")
    assert resolve_settings(env_file=env)["namespace"] == "file"
    assert resolve_settings(env_file=env)["port"] == 4000
    assert (
        resolve_settings(namespace="explicit", env_file=env)["namespace"] == "explicit"
    )
    assert resolve_settings(env_file=env)["hosts"] == ("a", "b")


@pytest.mark.parametrize(
    "values",
    [
        {"port": 0},
        {"port": True},
        {"hosts": []},
        {"namespace": ""},
        {"user": "u"},
        {"tls": {"client_cert_file": "cert"}},
    ],
)
def test_invalid_settings(values, tmp_path):
    with pytest.raises((TypeError, ValueError)):
        resolve_settings(values, env_file=tmp_path / "missing")


async def test_same_settings_connections_are_independent(tmp_path):
    clusters = []
    definitions = []
    for _ in range(2):
        cluster = MagicMock()
        cluster.close = AsyncMock()
        cluster.create_session.return_value = object()
        definition = MagicMock()
        definition.connect = AsyncMock(return_value=cluster)
        clusters.append(cluster)
        definitions.append(definition)
    settings = resolve_settings(env_file=tmp_path / "missing")
    a, b = Connection(settings), Connection(settings)
    with patch(
        "agent_framework_aerospike._connection.ClusterDefinition",
        side_effect=definitions,
    ):
        assert await a.get_session() is clusters[0].create_session.return_value
        assert await b.get_session() is clusters[1].create_session.return_value
        # same settings no longer share: each instance connects its own cluster
        assert await a.get_session() is not await b.get_session()
        await a.aclose()
        clusters[0].close.assert_awaited_once()
        clusters[1].close.assert_not_awaited()
        assert await b.get_session() is clusters[1].create_session.return_value
        await b.aclose()
        clusters[1].close.assert_awaited_once()
        with pytest.raises(RuntimeError, match="closed"):
            await a.get_session()


async def test_borrowed_session_is_not_closed():
    session = MagicMock()
    connection = Connection({}, session=session)
    assert await connection.get_session() is session
    await connection.aclose()
    session.close.assert_not_called()


async def test_failed_connection_can_retry(tmp_path):
    definition = MagicMock()
    cluster = MagicMock()
    cluster.close = AsyncMock()
    definition.connect = AsyncMock(side_effect=[RuntimeError("unavailable"), cluster])
    connection = Connection(resolve_settings(env_file=tmp_path / "missing"))
    with patch(
        "agent_framework_aerospike._connection.ClusterDefinition",
        return_value=definition,
    ):
        with pytest.raises(RuntimeError, match="unavailable"):
            await connection.get_session()
        await connection.get_session()
        await connection.aclose()
    cluster.close.assert_awaited_once()
