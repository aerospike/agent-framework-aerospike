from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import math
import os
import re
import struct
from typing import ClassVar
from weakref import WeakKeyDictionary, WeakSet

from aerospike_sdk import (
    AerospikeError,
    BinDataType,
    DataSet,
    Exp,
    Filter,
    IndexAlreadyExistsError,
    RecordExistsError,
    RecordNotFoundError,
    ResultCode,
    Vector,
    VectorDistanceMetric,
    VectorElementType,
)
from agent_framework import (
    BaseVectorCollection,
    BaseVectorSearch,
    BaseVectorStore,
    SearchResults,
)

from ._connection import Connection
from ._filters import translate_filter
from ._settings import resolve_settings

PUSHDOWN_CAP = 1000
_BATCH_SIZE = 200
_SCORE = "_af_score"
_VECTOR_EXISTS = "_af_v_exists"
_METRICS = {
    None: (VectorDistanceMetric.COSINE_SIMILARITY, True, "identity"),
    "DEFAULT": (VectorDistanceMetric.COSINE_SIMILARITY, True, "identity"),
    "cosine_similarity": (VectorDistanceMetric.COSINE_SIMILARITY, True, "identity"),
    "cosine_distance": (VectorDistanceMetric.COSINE_SIMILARITY, False, "cosine"),
    "dot_prod": (VectorDistanceMetric.DOT_PRODUCT, True, "identity"),
    "negative_dot_prod": (VectorDistanceMetric.DOT_PRODUCT, False, "negative"),
    "euclidean_squared_distance": (
        VectorDistanceMetric.EUCLIDEAN_SQUARED,
        False,
        "identity",
    ),
    "euclidean_distance": (VectorDistanceMetric.EUCLIDEAN_SQUARED, False, "sqrt"),
}
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")


def _supports_vector_server_floor(version):
    match = _VERSION_RE.match(version)
    return match is not None and tuple(int(part) for part in match.groups()) >= (
        8,
        2,
        1,
    )


_INDEXES = WeakKeyDictionary()
_INDEX_LOCKS = WeakKeyDictionary()


def validate_ttl(value):
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value > 0xFFFFFFFE
    ):
        raise ValueError("ttl_seconds must be a positive integer below 2**32-1 or None")
    return value


def apply_ttl(builder, ttl):
    return (
        builder.expiry_from_server_default()
        if ttl is None
        else builder.expire_record_after_seconds(ttl)
    )


async def checked(builder, *, missing_ok=False):
    try:
        stream = await builder.execute()
    except RecordNotFoundError:
        if missing_ok:
            return []
        raise
    rows = []
    async with stream:
        async for row in stream:
            if (
                missing_ok
                and not row.is_ok
                and row.result_code == ResultCode.KEY_NOT_FOUND_ERROR
            ):
                continue
            row.or_raise()
            rows.append(row)
    return rows


class _TopK:
    def __init__(self, k):
        self.k, self.heap, self.retained = k, [], {}
        self.serial = 0

    def add(self, key, quality, value):
        if not self.k:
            return
        old = self.retained.get(key)
        if old is not None and quality <= old[0]:
            return
        while self.heap and self.retained.get(self.heap[0][2]) is not self.heap[0]:
            heapq.heappop(self.heap)
        if old is None and len(self.retained) == self.k:
            if quality <= self.heap[0][0]:
                return
            worst = heapq.heappop(self.heap)
            del self.retained[worst[2]]
        self.serial += 1
        entry = (quality, self.serial, key, value)
        self.retained[key] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 2 * self.k:
            self.heap = list(self.retained.values())
            heapq.heapify(self.heap)

    def results(self):
        return [
            entry[3]
            for entry in sorted(
                self.retained.values(), key=lambda entry: (-entry[0], entry[1])
            )
        ]


class _Backend:
    def __init__(
        self,
        settings=None,
        session=None,
        set_name="af_vectors",
        ttl_seconds=None,
        connection=None,
        **settings_args,
    ):
        if connection is not None:
            if session is not None:
                raise ValueError("Pass either session or connection, not both")
            if settings is None and not settings_args:
                root = connection
                while root._parent is not None:
                    root = root._parent
                settings = root.settings
                if settings is None:
                    raise ValueError(
                        "settings are required when borrowing a connection "
                        "that carries none itself"
                    )
        self.settings = resolve_settings(settings, **settings_args)
        if connection is not None:
            self.connection = Connection(parent=connection)
        else:
            self.connection = Connection(self.settings, session=session)
        if (
            not isinstance(set_name, str)
            or not set_name
            or len((set_name + "_collections").encode()) > 63
        ):
            raise ValueError(
                "set_name must be non-empty and leave room for the registry suffix"
            )
        self.set_name = set_name
        self.dataset = DataSet.of(self.settings["namespace"], set_name)
        self.registry = DataSet.of(
            self.settings["namespace"], set_name + "_collections"
        )
        self.ttl_seconds = validate_ttl(ttl_seconds)

    async def aclose(self):
        await self.connection.aclose()

    async def get_record(self, dataset, key):
        session = await self.connection.get_session()
        rows = await checked(session.query(dataset.id(key)), missing_ok=True)
        return rows[0].record if rows else None

    async def delete_collection(self, name, dedicated=False):
        session = await self.connection.get_session()
        if dedicated:
            stream = await session.query(self.registry).execute()
            async with stream:
                async for row in stream:
                    row.or_raise()
                    if row.record is not None and row.record.bins.get("name") != name:
                        raise ValueError(
                            "Cannot truncate a dedicated set containing another registered collection"
                        )
            await session.truncate(self.dataset)
        else:
            stream = (
                await session.query(self.dataset)
                .filter(Filter.equal("collection", name))
                .execute()
            )
            keys = []
            async with stream:
                async for row in stream:
                    row.or_raise()
                    if row.record is not None:
                        keys.append(row.key)
                    if len(keys) == _BATCH_SIZE:
                        await checked(session.delete(*keys), missing_ok=True)
                        keys.clear()
            if keys:
                await checked(session.delete(*keys), missing_ok=True)
        await checked(session.delete(self.registry.id(name)), missing_ok=True)


class AerospikeStore(BaseVectorStore):
    def __init__(
        self,
        *,
        settings=None,
        session=None,
        set_name="af_vectors",
        ttl_seconds=None,
        embedding_generator=None,
        **settings_args,
    ):
        super().__init__(
            embedding_generator=embedding_generator, managed_client=session is None
        )
        self._backend = _Backend(
            settings, session, set_name, ttl_seconds, **settings_args
        )
        self._collections = WeakSet()

    def get_collection(
        self,
        record_type,
        *,
        definition=None,
        collection_name=None,
        embedding_generator=None,
        set_name=None,
        **kwargs,
    ):
        collection = AerospikeCollection(
            record_type,
            definition=definition,
            collection_name=collection_name,
            embedding_generator=embedding_generator or self.embedding_generator,
            settings=self._backend.settings,
            connection=self._backend.connection,
            set_name=set_name or self._backend.set_name,
            dedicated_set=set_name is not None,
            ttl_seconds=self._backend.ttl_seconds,
            **kwargs,
        )
        self._collections.add(collection)
        return collection

    async def list_collection_names(self, *, operation_options=None):
        session = await self._backend.connection.get_session()
        stream = await session.query(self._backend.registry).execute()
        names = []
        async with stream:
            async for row in stream:
                row.or_raise()
                if row.record is not None:
                    names.append(row.record.bins["name"])
        return names

    async def collection_exists(self, collection_name, *, operation_options=None):
        return (
            await self._backend.get_record(self._backend.registry, collection_name)
            is not None
        )

    async def _inner_ensure_collection_deleted(
        self, collection_name, *, operation_options=None
    ):
        await self._backend.delete_collection(collection_name)

    async def aclose(self):
        for collection in self._collections:
            collection._backend.connection._invalidate()
        self._collections.clear()
        await self._backend.aclose()

    async def __aexit__(self, *args):
        await self.aclose()


class AerospikeCollection(BaseVectorCollection, BaseVectorSearch):
    supported_key_types: ClassVar[set[str]] = {"str", "int", "UUID"}

    def __init__(
        self,
        record_type=dict,
        *,
        definition=None,
        collection_name=None,
        embedding_generator=None,
        settings=None,
        session=None,
        connection=None,
        set_name=None,
        dedicated_set=None,
        ttl_seconds=None,
        max_candidates=100000,
        records_per_second=None,
        **settings_args,
    ):
        super().__init__(
            record_type,
            definition=definition,
            collection_name=collection_name,
            embedding_generator=embedding_generator,
            managed_client=session is None and connection is None,
        )
        if ":" in self.collection_name:
            raise ValueError("collection_name cannot contain ':'")
        self._backend = _Backend(
            settings,
            session,
            set_name or "af_vectors",
            ttl_seconds,
            connection=connection,
            **settings_args,
        )
        self._dedicated = (
            set_name is not None if dedicated_set is None else dedicated_set
        )
        self.max_candidates = max_candidates
        self.records_per_second = records_per_second
        for name, value in (
            ("max_candidates", max_candidates),
            ("records_per_second", records_per_second),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer or None")
        self._fields = dict(zip(self.definition.names, self.definition.storage_names))
        self._capability_checked = False

    def _validate_data_model(self):
        super()._validate_data_model()
        for field in self.definition.fields:
            name = field.storage_name or field.name
            if len(name.encode()) > 15:
                raise ValueError(f"Aerospike bin name exceeds 15 bytes: {name}")
            if name in {"collection", _SCORE, _VECTOR_EXISTS}:
                raise ValueError(f"Reserved Aerospike bin name: {name}")
            if field.is_full_text_indexed:
                raise NotImplementedError(
                    "AerospikeCollection does not provide full-text or hybrid search."
                )
            if field.field_type == "vector":
                if field.index_kind not in (None, "default", "flat"):
                    raise NotImplementedError(
                        f"Unsupported index_kind: {field.index_kind}"
                    )
                if field.distance_function not in _METRICS:
                    raise NotImplementedError(
                        f"Unsupported distance function: {field.distance_function}"
                    )
                if not field.dimensions or field.dimensions <= 0:
                    raise ValueError("Vector dimensions must be positive")
                if field.dimensions > 65536:
                    raise ValueError("FLOAT32 vector dimensions must not exceed 65536")
            elif field.is_indexed and field.type_ not in ("str", "int", "float"):
                raise NotImplementedError(
                    f"Unsupported indexed field type: {field.type_}"
                )

    def _pk(self, key):
        return f"{self.collection_name}:{key}"

    def _vector(self, value, field):
        if hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, (list, tuple)) or len(value) != field.dimensions:
            raise ValueError(
                f"Vector {field.name} must have {field.dimensions} dimensions"
            )
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
            raise ValueError("Vector elements must be numbers")
        try:
            floats = [struct.unpack("f", struct.pack("f", v))[0] for v in value]
        except (OverflowError, struct.error) as exc:
            raise ValueError("Vector overflows float32") from exc
        if not all(math.isfinite(v) for v in floats):
            raise ValueError("Vector must be finite after float32 conversion")
        if _METRICS[field.distance_function][
            0
        ] is not VectorDistanceMetric.EUCLIDEAN_SQUARED and not any(floats):
            raise ValueError("Cosine/dot vector must not have zero magnitude")
        return Vector(floats, VectorElementType.FLOAT32)

    def _serialize_dicts_to_store_models(self, records, *, context=None):
        result = []
        for source in records:
            record = dict(source)
            for field in self.definition.vector_fields:
                name = field.storage_name or field.name
                if record.get(name) is not None:
                    record[name] = self._vector(record[name], field)
            result.append(record)
        return result

    def _deserialize_store_models_to_dicts(self, records, *, context=None):
        result = []
        for source in records:
            record = dict(source)
            for field in self.definition.vector_fields:
                name = field.storage_name or field.name
                if name not in record:
                    continue
                vector = record[name]
                if (
                    not isinstance(vector, Vector)
                    or vector.element_type != VectorElementType.FLOAT32
                    or vector.dimensions != field.dimensions
                ):
                    raise ValueError(
                        f"Stored {name} must be a native FLOAT32 Vector with {field.dimensions} dimensions"
                    )
                record[name] = vector.value
            result.append(
                {
                    name: record[name]
                    for name in self.definition.storage_names
                    if name in record
                }
            )
        return result

    async def _capability(self):
        if self._capability_checked or not self.definition.vector_fields:
            return
        session = await self._backend.connection.get_session()
        cluster = self._backend.connection._owned_cluster()
        capability_error = (
            "Aerospike vector operations require Server 8.2.1+ on every node"
        )
        if cluster is not None:
            if not cluster.supports_vector() or not cluster.supports_query_top_k():
                raise RuntimeError(capability_error)
            self._capability_checked = True
            return

        versions = await session.info().build()
        if not versions or any(
            not _supports_vector_server_floor(version) for version in versions
        ):
            raise RuntimeError(capability_error)
        import uuid

        probe = self._backend.dataset.id("_af_probe:" + uuid.uuid4().hex)
        try:
            await checked(
                session.insert(probe)
                .put({"_af_vector": Vector([1.0, 0.0], VectorElementType.FLOAT32)})
                .never_expire()
            )
            rows = await checked(
                session.query(probe)
                .bin(_SCORE)
                .select_from(
                    Exp.vector_distance(
                        VectorDistanceMetric.COSINE_SIMILARITY,
                        Vector([1.0, 0.0], VectorElementType.FLOAT32),
                        Exp.vector_bin("_af_vector"),
                    )
                )
            )
        except AerospikeError as exc:
            if exc.result_code in (
                ResultCode.PARAMETER_ERROR,
                ResultCode.UNSUPPORTED_FEATURE,
            ):
                raise RuntimeError(capability_error) from exc
            raise
        finally:
            await checked(session.delete(probe), missing_ok=True)
        if not rows or rows[0].record.bins.get(_SCORE) != 1.0:
            raise RuntimeError(capability_error)
        self._capability_checked = True

    async def _index(self, name, kind):
        session = await self._backend.connection.get_session()
        key = (
            os.getpid(),
            self._backend.settings["namespace"],
            self._backend.set_name,
            name,
            kind,
        )
        ready = _INDEXES.setdefault(session, set())
        lock = _INDEX_LOCKS.setdefault(session, {}).setdefault(key, asyncio.Lock())
        async with lock:
            if key in ready:
                return
            index_name = "af_" + hashlib.sha256(repr(key[1:]).encode()).hexdigest()[:24]
            builder = (
                session.index(self._backend.dataset).on_bin(name).named(index_name)
            )
            try:
                task = await getattr(builder, kind)().create()
                await task.wait_till_complete()
            except IndexAlreadyExistsError:
                indexes = await session.list_indexes()
                if not any(
                    idx.get("name") == index_name
                    and idx.get("bin") == name
                    and idx.get("set") == self._backend.set_name
                    for idx in indexes
                ):
                    raise
            ready.add(key)

    def _registry_definition(self):
        return json.dumps(
            [
                {
                    "name": field.storage_name or field.name,
                    "dimensions": field.dimensions,
                    "distance": field.distance_function or "cosine_similarity",
                }
                for field in self.definition.vector_fields
            ],
            sort_keys=True,
        )

    async def ensure_collection_exists(self, *, operation_options=None):
        await self._capability()
        await self._index("collection", "string")
        for field in self.definition.data_fields:
            if field.is_indexed:
                await self._index(
                    field.storage_name or field.name,
                    "string" if field.type_ == "str" else "numeric",
                )
        session = await self._backend.connection.get_session()
        signature = self._registry_definition()
        existing = await self._backend.get_record(
            self._backend.registry, self.collection_name
        )
        if existing is not None:
            if existing.bins.get("definition") != signature:
                raise ValueError("Aerospike collection definition mismatch")
            return
        try:
            await checked(
                session.insert(self._backend.registry.id(self.collection_name))
                .put({"name": self.collection_name, "definition": signature})
                .never_expire()
            )
        except RecordExistsError:
            existing = await self._backend.get_record(
                self._backend.registry, self.collection_name
            )
            if existing is None or existing.bins.get("definition") != signature:
                raise ValueError("Aerospike collection definition mismatch") from None

    async def collection_exists(self, *, operation_options=None):
        return (
            await self._backend.get_record(self._backend.registry, self.collection_name)
            is not None
        )

    async def ensure_collection_deleted(self, *, operation_options=None):
        if await self.collection_exists():
            await self._backend.delete_collection(self.collection_name, self._dedicated)

    async def _inner_upsert(self, records, *, operation_options=None):
        await self.ensure_collection_exists()
        session = await self._backend.connection.get_session()
        key_name = self.definition.key_field_storage_name
        coalesced = {self._pk(record[key_name]): record for record in records}
        items = list(coalesced.items())
        for offset in range(0, len(items), _BATCH_SIZE):
            builder = session
            for key, record in items[offset : offset + _BATCH_SIZE]:
                builder = apply_ttl(
                    builder.replace(self._backend.dataset.id(key)).put(
                        dict(record, collection=self.collection_name)
                    ),
                    self._backend.ttl_seconds,
                )
            rows = await checked(builder)
            if len(rows) != len(items[offset : offset + _BATCH_SIZE]):
                raise RuntimeError(
                    "Aerospike batch upsert returned incomplete per-key results"
                )
        return [record[key_name] for record in records]

    def _query(self, session, filter=None, index_predicate=None, limit=None):
        query = session.query(self._backend.dataset).filter(
            index_predicate or Filter.equal("collection", self.collection_name)
        )
        clauses = []
        if index_predicate is not None:
            clauses.append(
                Exp.eq(Exp.string_bin("collection"), Exp.val(self.collection_name))
            )
        expression = translate_filter(filter, self._fields)
        if expression is not None:
            clauses.append(expression)
        if clauses:
            query = query.where(clauses[0] if len(clauses) == 1 else Exp.and_(clauses))
        if self.records_per_second is not None:
            query = query.records_per_second(self.records_per_second)
        if limit is not None and limit > 0:
            query = query.limit(limit)
        return query

    async def _inner_get(
        self,
        *,
        keys=None,
        filter=None,
        top=10,
        skip=0,
        order_by=None,
        include_vectors=False,
        operation_options=None,
    ):
        if order_by:
            for name in order_by:
                if name not in self._fields:
                    raise ValueError(f"unknown order_by field {name!r}")
        session = await self._backend.connection.get_session()
        if keys is not None:
            records = []
            unique = list(dict.fromkeys(keys))
            for offset in range(0, len(unique), _BATCH_SIZE):
                subset = unique[offset : offset + _BATCH_SIZE]
                rows = await checked(
                    session.query(
                        *self._backend.dataset.ids(*(self._pk(key) for key in subset))
                    ),
                    missing_ok=True,
                )
                by_key = {
                    row.key.value: row.record.bins
                    for row in rows
                    if row.record is not None
                }
                records.extend(
                    by_key[self._pk(key)] for key in subset if self._pk(key) in by_key
                )
        else:
            await self._index("collection", "string")
            rows = await checked(
                self._query(
                    session,
                    filter,
                    limit=None if order_by else skip + top,
                )
            )
            records = [row.record.bins for row in rows if row.record is not None]
            if order_by:
                for name, ascending in reversed(list(order_by.items())):
                    records.sort(
                        key=lambda record: record.get(self._fields[name]),
                        reverse=not ascending,
                    )
            records = records[skip : skip + top]
        return records

    async def _inner_delete(self, keys, *, operation_options=None):
        session = await self._backend.connection.get_session()
        keys = list(dict.fromkeys(keys))
        for offset in range(0, len(keys), _BATCH_SIZE):
            await checked(
                session.delete(
                    *self._backend.dataset.ids(
                        *(self._pk(key) for key in keys[offset : offset + _BATCH_SIZE])
                    )
                ),
                missing_ok=True,
            )

    async def _inner_search(
        self,
        *,
        search_type,
        filter=None,
        values=None,
        vector=None,
        top=3,
        skip=0,
        include_vectors=False,
        vector_property_name=None,
        additional_property_name=None,
        score_threshold=None,
        operation_options=None,
    ):
        if search_type != "vector":
            raise NotImplementedError(
                "AerospikeCollection does not provide full-text or hybrid search."
            )
        field = self.definition.try_get_vector_field(vector_property_name)
        if field is None:
            raise ValueError("A declared vector field is required")
        query_vector = self._vector(vector, field)
        await self._capability()
        await self._index("collection", "string")
        session = await self._backend.connection.get_session()
        name = field.storage_name or field.name
        metric, higher, transform = _METRICS[field.distance_function]
        distance = Exp.vector_distance(metric, query_vector, Exp.vector_bin(name))
        options = dict(operation_options or {})
        predicate = options.pop("index_predicate", None)
        if options:
            raise NotImplementedError(f"Unsupported search options: {sorted(options)}")
        query = self._query(session, filter, predicate)
        for bin_name in self.definition.get_storage_names(
            include_vector_fields=include_vectors
        ):
            query = query.bin(bin_name).get()
        if not include_vectors:
            query = query.bin(_VECTOR_EXISTS).select_from(
                Exp.bin_exists(name), ignore_eval_failure=True
            )
        query = query.bin(_SCORE).select_from(distance, ignore_eval_failure=True)
        k = top + skip
        if not k:
            return SearchResults(
                [],
                metadata={
                    "distance_metric": field.distance_function or "cosine_similarity",
                    "score_direction": "higher" if higher else "lower",
                },
            )
        pushdown = k <= PUSHDOWN_CAP
        if pushdown:
            query = query.order_by(
                _SCORE,
                BinDataType.DOUBLE,
                metric.nearest_order,
            ).top_k(k)
        heap = _TopK(k)
        stream = await query.execute()
        async with stream:
            count = 0
            async for row in stream:
                count += 1
                if (
                    not pushdown
                    and self.max_candidates is not None
                    and count > self.max_candidates
                ):
                    raise RuntimeError(
                        f"search exceeded max_candidates ({self.max_candidates})"
                    )
                row.or_raise()
                if row.record is None:
                    raise ValueError("Search returned a row without a record")
                bins = dict(row.record.bins)
                if include_vectors:
                    if name not in bins:
                        continue
                else:
                    vector_exists = bins.pop(_VECTOR_EXISTS, None)
                    if vector_exists is False:
                        continue
                    if vector_exists is not True:
                        raise ValueError("Search vector existence marker is missing")
                score = bins.pop(_SCORE, None)
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                ):
                    raise ValueError("Search score is missing or non-finite")
                score = (
                    1 - score
                    if transform == "cosine"
                    else -score
                    if transform == "negative"
                    else math.sqrt(score)
                    if transform == "sqrt"
                    else score
                )
                if not math.isfinite(score):
                    raise ValueError("Search score is non-finite")
                heap.add(
                    row.key.digest, score if higher else -score, (bins, float(score))
                )
        results = heap.results()
        if score_threshold is not None:
            results = [
                result
                for result in results
                if (
                    result[1] >= score_threshold
                    if higher
                    else result[1] <= score_threshold
                )
            ]
        return SearchResults(
            results[skip : skip + top],
            metadata={
                "distance_metric": field.distance_function or "cosine_similarity",
                "score_direction": "higher" if higher else "lower",
            },
        )

    def _get_record_from_result(self, result):
        return result[0]

    def _get_score_from_result(self, result):
        return result[1]

    async def aclose(self):
        await self._backend.aclose()

    async def __aexit__(self, *args):
        await self.aclose()
