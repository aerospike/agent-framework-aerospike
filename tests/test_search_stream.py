from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aerospike_sdk import (
    BinDataType,
    Order,
    Vector,
    VectorDistanceMetric,
    VectorElementType,
)
from agent_framework import VectorStoreCollectionDefinition, VectorStoreField
from agent_framework.exceptions import IntegrationInvalidResponseException

from agent_framework_aerospike._vector_store import (
    _SCORE,
    _VECTOR_EXISTS,
    AerospikeCollection,
)


class Stream:
    def __init__(self, rows):
        self.rows = rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def __aiter__(self):
        async def generate():
            for row in self.rows:
                yield row

        return generate()


class BinBuilder:
    def __init__(self, query, name):
        self.query = query
        self.name = name

    def get(self):
        self.query.reads.append(("get", self.name))
        return self.query

    def select_from(self, expression, *params, ignore_eval_failure=False):
        self.query.reads.append(
            ("select", self.name, expression, params, ignore_eval_failure)
        )
        return self.query


class Query:
    def __init__(self, rows):
        self.rows = rows
        self.reads = []
        self.order_by_calls = []
        self.top_k_calls = []

    def bin(self, name):
        return BinBuilder(self, name)

    def order_by(self, *args):
        self.order_by_calls.append(args)
        return self

    def top_k(self, *args):
        self.top_k_calls.append(args)
        return self

    async def execute(self):
        return Stream(self.rows)


def row(key, score=1.0, vector=True, error=None):
    bins = {"id": key, _SCORE: score, _VECTOR_EXISTS: vector is not False}
    if vector is not False:
        bins["embedding"] = (
            Vector([1.0, 0.0], VectorElementType.FLOAT32) if vector is True else vector
        )

    def check():
        if error:
            raise error

    return SimpleNamespace(
        key=SimpleNamespace(digest=key),
        record=SimpleNamespace(bins=bins),
        or_raise=check,
    )


def collection(rows, metric="cosine_similarity", maximum=100000):
    definition = VectorStoreCollectionDefinition(
        [
            VectorStoreField("key", name="id", type_="str"),
            VectorStoreField(
                "vector", name="embedding", dimensions=2, distance_function=metric
            ),
        ]
    )
    c = AerospikeCollection(
        definition=definition,
        collection_name="stream",
        session=object(),
        max_candidates=maximum,
    )
    c._capability_checked = True
    c._index = AsyncMock()
    query = Query(rows)
    c._query = MagicMock(return_value=query)
    return c


def query_for(collection):
    return collection._query.return_value


async def test_projection_tracks_include_vectors():
    for include_vectors in (False, True):
        c = collection([])
        await c._inner_search(
            search_type="vector", vector=[1.0, 0.0], include_vectors=include_vectors
        )
        reads = query_for(c).reads
        gets = [name for kind, name, *rest in reads if kind == "get"]
        selects = {read[1]: read[4] for read in reads if read[0] == "select"}
        assert ("embedding" in gets) is include_vectors
        assert (_VECTOR_EXISTS in selects) is not include_vectors
        assert selects[_SCORE] is True
        if not include_vectors:
            assert selects[_VECTOR_EXISTS] is True


@pytest.mark.parametrize("include_vectors", [False, True])
@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), True])
async def test_bad_score_raises(score, include_vectors):
    c = collection([row("a", score)])
    with pytest.raises(ValueError, match="score"):
        await c._inner_search(
            search_type="vector",
            vector=[1.0, 0.0],
            include_vectors=include_vectors,
        )


@pytest.mark.parametrize(
    "vector",
    [
        [1.0, 0.0],
        b"bad",
        Vector([1.0], VectorElementType.FLOAT32),
        Vector([1.0, 0.0], VectorElementType.FLOAT64),
    ],
)
async def test_bad_native_vector_rejected_when_returned(vector):
    c = collection([row("a", vector=vector)])
    results = await c.search(vector=[1.0, 0.0], include_vectors=True)
    with pytest.raises(IntegrationInvalidResponseException, match="native FLOAT32"):
        [item async for item in results]


async def test_nonreturned_bad_native_vector_does_not_fail_search():
    c = collection(
        [
            row("good", score=0.9),
            row("bad", score=0.1, vector=[1.0, 0.0]),
        ]
    )
    results = await c.search(vector=[1.0, 0.0], top=1, include_vectors=True)
    assert [item["record"]["id"] async for item in results] == ["good"]


async def test_missing_vector_skipped_but_errors_propagate():
    c = collection([row("no-vector", vector=False), row("a")])
    result = await c._inner_search(search_type="vector", vector=[1.0, 0.0])
    assert [value[0]["id"] async for value in result] == ["a"]
    c = collection([row("a", error=RuntimeError("QUERY_DUPLICATE"))])
    with pytest.raises(RuntimeError, match="QUERY_DUPLICATE"):
        await c._inner_search(search_type="vector", vector=[1.0, 0.0])


@pytest.mark.parametrize(
    "metric,scores,expected",
    [
        ("cosine_similarity", [0.1, 0.9, 0.5], 0.9),
        ("euclidean_squared_distance", [3.0, 1.0, 2.0], 1.0),
    ],
)
async def test_pushdown_unique_best_before_threshold_and_paging(
    metric, scores, expected
):
    c = collection(
        [
            row("a", scores[0]),
            row("a", scores[1]),
            row("a", scores[2]),
            row("a", scores[1]),
        ],
        metric,
    )
    result = await c._inner_search(search_type="vector", vector=[1.0, 0.0], top=3)
    assert [value[1] async for value in result] == [expected]
    result = await c._inner_search(
        search_type="vector", vector=[1.0, 0.0], top=2, skip=1
    )
    assert [value async for value in result] == []


@pytest.mark.parametrize(
    "metric,vector_metric,raw,transformed,direction,order",
    [
        (
            "cosine_similarity",
            VectorDistanceMetric.COSINE_SIMILARITY,
            0.7,
            0.7,
            "higher",
            Order.DESC,
        ),
        (
            "DEFAULT",
            VectorDistanceMetric.COSINE_SIMILARITY,
            0.7,
            0.7,
            "higher",
            Order.DESC,
        ),
        (
            None,
            VectorDistanceMetric.COSINE_SIMILARITY,
            0.7,
            0.7,
            "higher",
            Order.DESC,
        ),
        (
            "cosine_distance",
            VectorDistanceMetric.COSINE_SIMILARITY,
            0.7,
            pytest.approx(0.3),
            "lower",
            Order.DESC,
        ),
        (
            "dot_prod",
            VectorDistanceMetric.DOT_PRODUCT,
            0.7,
            0.7,
            "higher",
            Order.DESC,
        ),
        (
            "negative_dot_prod",
            VectorDistanceMetric.DOT_PRODUCT,
            0.7,
            -0.7,
            "lower",
            Order.DESC,
        ),
        (
            "euclidean_squared_distance",
            VectorDistanceMetric.EUCLIDEAN_SQUARED,
            4.0,
            4.0,
            "lower",
            Order.ASC,
        ),
        (
            "euclidean_distance",
            VectorDistanceMetric.EUCLIDEAN_SQUARED,
            4.0,
            2.0,
            "lower",
            Order.ASC,
        ),
    ],
)
async def test_staged_metric_mapping_transform_and_order(
    monkeypatch, metric, vector_metric, raw, transformed, direction, order
):
    from agent_framework_aerospike import _vector_store as module

    captured = []

    def capture_distance(distance_metric, query_vector, vector_bin):
        captured.append(distance_metric)
        return object()

    monkeypatch.setattr(module.Exp, "vector_distance", capture_distance)
    c = collection([row("a", score=raw)], metric=metric)
    result = await c._inner_search(search_type="vector", vector=[1.0, 0.0])
    assert captured == [vector_metric]
    assert [value[1] async for value in result] == [transformed]
    assert result.metadata["score_direction"] == direction
    assert query_for(c).order_by_calls == [(_SCORE, BinDataType.DOUBLE, order)]


@pytest.mark.parametrize(
    "top,expect_pushdown", [(999, True), (1000, True), (1001, False)]
)
async def test_pushdown_boundary(top, expect_pushdown):
    c = collection([])
    await c._inner_search(search_type="vector", vector=[1.0, 0.0], top=top)
    query = query_for(c)
    assert bool(query.order_by_calls) is expect_pushdown
    assert bool(query.top_k_calls) is expect_pushdown
    if expect_pushdown:
        assert query.top_k_calls == [(top,)]


async def test_duplicates_count_toward_fallback_limit():
    c = collection([row("a") for _ in range(4)], maximum=3)
    with pytest.raises(RuntimeError, match="max_candidates"):
        await c._inner_search(search_type="vector", vector=[1.0, 0.0], top=1001)


async def test_invalid_query_fails_before_io():
    c = collection([])
    with pytest.raises(ValueError):
        await c._inner_search(search_type="vector", vector=[1e100, 0.0])
    c._query.assert_not_called()
