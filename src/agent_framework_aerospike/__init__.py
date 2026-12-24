from importlib.metadata import version

from ._context_provider import AerospikeContextProvider
from ._history_provider import AerospikeHistoryProvider
from ._settings import AerospikeSettings, AerospikeTLSSettings, resolve_settings
from ._vector_store import AerospikeCollection, AerospikeStore

__version__ = version("agent-framework-aerospike")

__all__ = [
    "AerospikeCollection",
    "AerospikeContextProvider",
    "AerospikeHistoryProvider",
    "AerospikeSettings",
    "AerospikeStore",
    "AerospikeTLSSettings",
    "resolve_settings",
]
