from __future__ import annotations

import asyncio
import os
from datetime import timedelta
from typing import Any

from aerospike_sdk import Behavior, ClusterDefinition, Host
from aerospike_sdk.policy import Settings

from ._settings import AerospikeSettings

_BEHAVIOR = Behavior.DEFAULT.derive_with_changes(
    "agent-framework-aerospike",
    writes=Settings(send_key=True),
    all=Settings(
        total_timeout=timedelta(seconds=5),
        socket_timeout=timedelta(seconds=1),
        max_retries=2,
    ),
)


class Connection:
    """Per-instance owner (or borrower) of one Aerospike cluster/session.

    Three modes, fixed at construction:

    - owned: built from settings; connects lazily on first use and closes
      the cluster on ``aclose``;
    - injected session (``session=``): caller-owned; never connects, never
      closes it;
    - borrowed (``parent=``): delegates to another ``Connection`` (e.g. a
      store lending to its collections); ``aclose`` invalidates only this
      handle, never the parent's resources.

    The async cluster is bound to the event loop that connects it: use from
    any other loop raises immediately. A connection must not be reused
    across a process fork; owned connections reconnect lazily in the child.
    """

    def __init__(
        self,
        settings: AerospikeSettings | None = None,
        *,
        session: Any = None,
        parent: Connection | None = None,
    ):
        if parent is not None and session is not None:
            raise ValueError("Cannot borrow both a session and a connection")
        self.settings = settings
        self._borrowed = session
        self._parent = parent
        self._pid = os.getpid()
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._cluster = None
        self._session = None
        self._lock: asyncio.Lock | None = None

    async def get_session(self):
        if self._closed:
            raise RuntimeError("Aerospike connection is closed")
        if self._parent is not None:
            return await self._parent.get_session()
        pid = os.getpid()
        if pid != self._pid:
            if self._borrowed is not None:
                raise RuntimeError(
                    "A borrowed Aerospike session cannot be reused after fork"
                )
            # Owned connection after fork: the inherited cluster is unusable
            # (its Rust runtime threads did not survive); reconnect lazily.
            self._pid = pid
            self._loop = None
            self._cluster = None
            self._session = None
            self._lock = None
        if self._borrowed is not None:
            return self._borrowed
        loop = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not loop:
            raise RuntimeError(
                "An Aerospike connection cannot span event loops; "
                "create a separate component instance per loop"
            )
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self._closed:
                raise RuntimeError("Aerospike connection is closed")
            if self._session is None:
                cfg = self.settings
                definition = ClusterDefinition(
                    hosts=[Host(h, cfg["port"]) for h in cfg["hosts"]]
                )
                if cfg.get("user") is not None:
                    definition.with_native_credentials(cfg["user"], cfg["password"])
                if cfg.get("tls") is not None:
                    definition.with_tls_config(**cfg["tls"])
                cluster = await definition.connect()
                try:
                    session = cluster.create_session(_BEHAVIOR)
                except BaseException:
                    await cluster.close()
                    raise
                if self._closed:
                    await cluster.close()
                    raise RuntimeError("Aerospike connection is closed")
                self._cluster, self._session = cluster, session
                self._loop = loop
            return self._session

    def _owned_cluster(self):
        """Return the owned cluster for capability probes, or None for injected sessions."""
        root = self
        while root._parent is not None:
            root = root._parent
        if root._borrowed is not None:
            return None
        return root._cluster

    async def aclose(self):
        if self._closed:
            return
        self._closed = True
        if self._parent is not None or self._borrowed is not None:
            return
        if self._pid != os.getpid():
            return
        cluster, self._cluster, self._session = self._cluster, None, None
        if cluster is not None:
            await cluster.close()

    def _invalidate(self):
        """Mark closed without touching resources (cascade poison pill)."""
        self._closed = True
