from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from dotenv import dotenv_values


class AerospikeTLSSettings(TypedDict, total=False):
    ca_file: str
    tls_name: str
    client_cert_file: str
    client_key_file: str


class AerospikeSettings(TypedDict, total=False):
    hosts: Sequence[str]
    port: int
    namespace: str
    user: str | None
    password: str | None
    tls: AerospikeTLSSettings | None


def resolve_settings(
    settings: AerospikeSettings | None = None,
    *,
    env_file: str | Path | None = ".env",
    **overrides,
) -> AerospikeSettings:
    values = dict(os.environ)
    if env_file is not None:
        values.update(
            {
                k: v
                for k, v in dotenv_values(env_file, interpolate=False).items()
                if v is not None
            }
        )
    resolved = {
        name: values[f"AEROSPIKE_{name.upper()}"]
        for name in AerospikeSettings.__annotations__
        if f"AEROSPIKE_{name.upper()}" in values
    }
    explicit = dict(settings or {}) | overrides
    unknown = explicit.keys() - AerospikeSettings.__annotations__.keys()
    if unknown:
        raise TypeError(f"Unknown Aerospike settings: {sorted(unknown)}")
    resolved.update(explicit)
    hosts = resolved.get("hosts", ("127.0.0.1",))
    if isinstance(hosts, str):
        hosts = hosts.split(",")
    if (
        not isinstance(hosts, (list, tuple))
        or not hosts
        or any(not isinstance(h, str) or not h.strip() for h in hosts)
    ):
        raise ValueError("hosts must be a non-empty sequence of host names")
    port = resolved.get("port", 3000)
    if isinstance(port, bool) or not isinstance(port, (str, int)):
        raise TypeError("port must be an integer from 1 to 65535")
    try:
        port = int(port)
    except ValueError as exc:
        raise ValueError("port must be an integer from 1 to 65535") from exc
    if not 1 <= port <= 65535:
        raise ValueError("port must be an integer from 1 to 65535")
    namespace = resolved.get("namespace", "test")
    if not isinstance(namespace, str) or not namespace.strip():
        raise ValueError("namespace must be non-empty")
    user, password = resolved.get("user"), resolved.get("password")
    if (user is None) != (password is None) or any(
        v is not None and (not isinstance(v, str) or not v) for v in (user, password)
    ):
        raise ValueError("user and password must both be non-empty strings or absent")
    tls = resolved.get("tls")
    if isinstance(tls, str):
        tls = json.loads(tls)
    if tls is not None:
        if (
            not isinstance(tls, Mapping)
            or tls.keys() - AerospikeTLSSettings.__annotations__.keys()
        ):
            raise ValueError("tls must be a mapping of supported TLS options")
        if any(not isinstance(v, str) or not v for v in tls.values()):
            raise ValueError("TLS option values must be non-empty strings")
        if bool(tls.get("client_cert_file")) != bool(tls.get("client_key_file")):
            raise ValueError("TLS client certificate and key must be supplied together")
        tls = dict(tls)
    return AerospikeSettings(
        hosts=tuple(h.strip() for h in hosts),
        port=port,
        namespace=namespace,
        user=user,
        password=password,
        tls=tls,
    )
