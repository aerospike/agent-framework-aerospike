# Agent Framework Aerospike

Async storage providers for Microsoft Agent Framework. Import from
`agent_framework_aerospike`; this package does not patch core's namespace.
Workflow `CheckpointStorage`, full-text search and keyword-hybrid search are not
provided. Text-indexed fields and unsupported filters raise `NotImplementedError`.

| Component                                                | Use it for                                                | Requires embeddings?                      |
| -------------------------------------------------------- | --------------------------------------------------------- | ----------------------------------------- |
| `AerospikeHistoryProvider`                               | Automatic, ordered conversation persistence in KV records | No                                        |
| `AerospikeContextProvider`                               | Automatic cross-session memory ingestion and recall       | Yes                                       |
| `AerospikeStore` / `AerospikeCollection`                 | Application-owned records and vector retrieval            | For search; precomputed vectors supported |
| Core `VectorStoreHistoryProvider` over this store        | Core-owned history schema and optional search tools       | Optional                                  |
| Core `VectorCollectionContextProvider` over a collection | CRUD/search tools for an application-owned schema         | For vector search                         |

## Install and develop locally

Python 3.11+ is required. Install from this checkout in a virtual environment:

```sh
uv venv --python 3.13
uv pip install .
```

You can also install the built wheel with
`uv pip install dist/agent_framework_aerospike-*.whl` after `uv build`.
Both installs resolve the released `aerospike-sdk>=1.1.0,<2.0.0` from the package
index automatically. No SDK checkout or legacy `aerospike` client is needed.

For development, use an editable install with the test dependencies instead:

```sh
uv venv --python 3.13
uv pip install -e '.[test]'
```

`agent-framework-core` is pinned exactly to 1.26.0 per the change's dependency
review. The history provider imports two non-exported core helpers,
`agent_framework._compaction.group_messages` and
`agent_framework._sessions.filter_new_messages`; `tests/test_framework_contract.py`
checks their behaviour, so rerun it before widening the pin. Do not install the
`agent-framework` umbrella package. Re-review artifacts, including `.pth` startup
hooks, before updating dependencies.

## Test servers

```sh
docker compose up -d --wait
AEROSPIKE_TEST_PORT=3600 .venv/bin/python -m pytest
```

Vector distance expressions and query Top-K require Aerospike Server 8.2.1 or
newer on every node; no development-preview build is accepted as an exception.
Compose defaults to the publicly available Enterprise 8.2.1.0 image and sets
the file-descriptor limit required by its default configuration. Real-server
tests on that image verify SDK interoperability, not Community Edition (CE).
The CE 8.2.1+ release gate remains open until an accessible, released CE image
or environment is verified. Configure `AEROSPIKE_IMAGE`, `AEROSPIKE_TEST_PORT`,
`AEROSPIKE_FABRIC_PORT`, and `AEROSPIKE_HEARTBEAT_PORT` as needed. Without
`AEROSPIKE_TEST_PORT`, server tests skip; unit tests still run. The no-NSUP
server test requires an additional `AEROSPIKE_TEST_NSUP_ADMIN=1` opt-in. Use it
only on a disposable node: the test temporarily sets `nsup-period=0` and
restores the previous value in `finally`.

The test container drops all Linux capabilities and prevents processes from
gaining new privileges. The readiness check uses `asinfo` when present and
falls back to a TCP check for development images without Aerospike Tools.
On SELinux-enabled Docker hosts, the `z` option applies a shared container
label to the read-only `tests/aerospike.conf` bind mount so multiple local test
containers can use it. It does not enable SELinux on the host.

Verification commands (Ruff 0.17.5 was used locally):

```sh
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/python -m pytest -m 'not integration'
AEROSPIKE_TEST_PORT=3600 AEROSPIKE_TEST_NSUP_ADMIN=1 .venv/bin/python -m pytest
uv build --python .venv/bin/python
```

The build creates only local wheel/sdist artifacts. Ruff is an optional developer
tool; install it separately using your organization's dependency-age policy.

The namespace is `test`; `nsup-period 1` enables TTL. No Enterprise-only API,
authentication, or TLS is required by the connector. KV-only history use does not
require vector/Top-K capability and is not blocked by the vector server gate. The
first vector operation for a collection performs the vector capability check.

To run KV history tests separately against a non-vector server:

```sh
AEROSPIKE_TEST_PORT=3400 .venv/bin/python -m pytest tests/test_history_provider.py
```

## History quickstart

```python
import asyncio
from agent_framework import Message
from agent_framework_aerospike import AerospikeHistoryProvider

async def main():
    async with AerospikeHistoryProvider(
        application_id="assistant", tenant_id="demo", max_messages=100,
        ttl_seconds=3600, port=3600,
    ) as history:
        await history.save_messages("session-1", [Message("user", ["Hello"], message_id="turn-1")])
        print([message.text for message in await history.get_messages("session-1")])

asyncio.run(main())
```

Pass a provider through an agent's `context_providers` to load/save automatically.
Core load/store flags are supported. Identifiers are encoded and scoped by prefix,
tenant, application, agent, source and session. They provide isolation, not access
control: authorize session ids and scope values in your application.

Messages use independent records and atomic per-session sequence allocation.
Retries may leave gaps; reads tolerate them. Replay deduplication follows core's
ordered-overlap rules. Use one writer per session; concurrent replay can duplicate
messages even though sequence allocation does not overlap. Without message ids,
some repeated content is inherently ambiguous. `max_messages=0` writes nothing;
`None` allows unbounded history reads. Trimming preserves complete message groups
and advances a monotonic read floor without refreshing expiration. `clear` deletes
message records but retains sequence/trim metadata until its normal expiration,
so positions are not reused across clear while that metadata survives. If metadata
expires or is externally lost, corrupted, or inconsistently resurrected, collision
retry remains non-transactional and ordering recovery is best-effort.

## Vector collection quickstart

```python
import asyncio
from agent_framework import VectorStoreCollectionDefinition, VectorStoreField
from agent_framework_aerospike import AerospikeCollection

definition = VectorStoreCollectionDefinition([
    VectorStoreField("key", name="id", type_="str"),
    VectorStoreField("data", name="text", type_="str"),
    VectorStoreField("vector", name="embedding", dimensions=2),
])

async def main():
    async with AerospikeCollection(
        definition=definition, collection_name="documents", port=3600,
    ) as collection:
        await collection.upsert([
            {"id": "doc-1", "text": "Hello", "embedding": [1.0, 0.0]},
        ], generate_vectors=False)
        results = await collection.search(vector=[1.0, 0.0], top=3)
        async for result in results:
            print(result["record"], result["score"])

asyncio.run(main())
```

Decorated typed models and explicit dictionary definitions are supported. Vectors
are converted and validated as FLOAT32 before writes/queries. Reads require native
FLOAT32 vectors of the declared dimension; lists/blobs are not silently accepted.
Storage bin names must fit 15 UTF-8 bytes; use `storage_name` aliases as needed.
`collection`, `_af_score` and `_af_v_exists` are reserved. Collection names cannot contain `:`.

Default storage uses one shared set with a collection discriminator and
`<collection>:<key>` primary keys. A never-expiring, create-only registry validates
vector definitions. Collections are not security boundaries. Optional dedicated
`set_name` enables truncate-on-delete; do not share a dedicated set between
collections. Set names persist on the server, so never create one per user.

Search is exact O(collection size), not ANN. Flat indexes only. Every node must
run Server 8.2.1+ for vector distance and Top-K operations. Supported metrics:
cosine similarity/distance, dot/negative-dot product, Euclidean/squared Euclidean.
Metadata declares `distance_metric` and `score_direction`; thresholds use the
returned metric's units. `skip` requests `top + skip` candidates. Up to 1000
candidates, the server scans and ranks the exact result set before emitting the
first row, so large collections can produce long-running, memory-intensive
queries; keep the short query timeout trade-off in mind when sizing data. Above
1000, selection uses an O(k) heap plus retained-key map, with
`max_candidates=100000` by default (`None` disables the work cap). Duplicate keys
retain their best observed score; no stream-wide seen-key set is kept. Stale heap
entries are bounded too. Every row counts toward the cap. Pushdown duplicates can
underfill results; no refill is promised. Queries are not snapshots under
concurrent updates. `records_per_second` optionally throttles queries. Rows
without vectors are skipped. A malformed vector or missing/non-finite score raises
when that row is returned inside the server Top-K window or encountered by the
client-side fallback; detecting malformed rows outside the Top-K window would
require an additional full scan and is intentionally not performed.

## Memory context quickstart

```python
from agent_framework import Agent
from agent_framework_aerospike import AerospikeContextProvider

def build_agent(chat_client, embedding_client):
    memory = AerospikeContextProvider(
        application_id="assistant", user_id="alice",
        embedding_generator=embedding_client, dimensions=1536,
        collection_name="memories-v1", top_k=10, ttl_seconds=86400, port=3600,
    )
    return Agent(client=chat_client, context_providers=[memory]), memory
```

Supply an Agent Framework embedding client and set `dimensions` to its output
width (default 1536). Close `memory` with `await memory.aclose()` at shutdown.
Only text-bearing user, assistant and system messages from the current turn are
ingested. Keys are deterministic, so retries replace rather than duplicate
memories. Repeated identical text without ids collapses within one session.
Recall ANDs every configured scope and spans conversations. Its index predicate
prefers `user_id`, then `agent_id`, then `application_id`; other scopes remain
filters. Application-only scoping scans all that application's memories: prefer
user/agent scoping and a TTL. Empty input performs no embedding or search.

## Settings, TTL and lifecycle

`AerospikeSettings` is a TypedDict. `resolve_settings()` resolves constructor values,
then the chosen `.env` file, then `AEROSPIKE_*` environment variables. Defaults:
`127.0.0.1:3000`, namespace `test`. Credentials and TLS are optional. Host lists may
be comma-separated; `AEROSPIKE_TLS` accepts a JSON mapping of TLS file/name options.

Settings-created components each own a lazy async cluster/session; two components
constructed with identical settings still connect independently. Closing an owner
closes only its own cluster. Collections obtained from one `AerospikeStore` borrow
the store connection, so that store family shares one cluster; closing a borrowed
collection invalidates only that handle, while closing the store closes the cluster.
Caller-supplied sessions are borrowed and never closed. Prefer reuse of a store or
component where practical; do not share live sessions across event loops or forks.
`AEROSPIKE_SDK_CONFIG_URL` configures SDK pools/runtime policy. Behaviors derive
from SDK defaults with write-scoped send-key and explicit timeouts. Query identity
uses record digests because native query results can omit user keys. When TLS is
enabled without `ca_file`, certificate verification uses the SDK's compiled-in
public CA roots, not the operating-system trust store. Private or enterprise CA
deployments must configure `ca_file` explicitly; client certificate and key
settings must be supplied as a pair.

Positive `ttl_seconds` applies at message creation or vector/memory upsert; `None`
uses the server default TTL. Registry records never expire. History meta expires
from its last save and is intentionally retained by `clear` until that normal
expiration; trims preserve its expiration. A positive TTL requires
`nsup-period > 0`; history translates the no-NSUP rejection into a clear error.
Avoid shortening live TTLs casually. CE deletes are non-durable: cold restart can
resurrect records. The history trim floor hides records below it once persisted;
clear/delete are not durable erasure. Shared-set collection deletion is O(records),
and racing writes may leave orphaned records.

Backend-specific feature telemetry is omitted: core 1.26.0 has no Aerospike feature
enum. Core still records its own vector-store feature usage. Database I/O uses the
public `aerospike_sdk` async API; production modules do not import `aerospike_async`
or `aerospike_native` directly.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for repository tooling, development
setup, and contribution guidelines.

## Security

See [SECURITY.md](SECURITY.md) for how to report security vulnerabilities.

## License

The imported Python implementation, tests, and accompanying documentation
retain their [MIT license](LICENSE-MIT). The repository scaffold is licensed
under the [Apache License 2.0](LICENSE).

## Support

For questions or issues, open an issue on GitHub.
