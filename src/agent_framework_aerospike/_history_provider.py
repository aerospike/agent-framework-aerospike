from __future__ import annotations

import copy
from urllib.parse import quote

from aerospike_sdk import (
    AerospikeError,
    DataSet,
    Exp,
    FilteredOutError,
    RecordExistsError,
    ResultCode,
)
from agent_framework import HistoryProvider, Message
from agent_framework._compaction import group_messages
from agent_framework._sessions import filter_new_messages

from ._connection import Connection
from ._settings import resolve_settings
from ._vector_store import _BATCH_SIZE, apply_ttl, checked, validate_ttl


def _trim_start_index(messages, maximum):
    boundary = max(0, len(messages) - maximum)
    spans = group_messages(copy.deepcopy(messages))
    groups = {}
    for span in spans:
        start, end = groups.get(
            span["group_id"], (span["start_index"], span["end_index"])
        )
        groups[span["group_id"]] = (
            min(start, span["start_index"]),
            max(end, span["end_index"]),
        )
    while True:
        crossing = [
            end + 1 for start, end in groups.values() if start < boundary <= end
        ]
        if not crossing:
            return boundary
        boundary = max(crossing)


class AerospikeHistoryProvider(HistoryProvider):
    def __init__(
        self,
        *,
        application_id=None,
        tenant_id=None,
        agent_id=None,
        key_prefix="af_history",
        source_id="aerospike_history",
        settings=None,
        session=None,
        set_name="af_history",
        max_messages=None,
        ttl_seconds=None,
        load_messages=True,
        store_inputs=True,
        store_outputs=True,
        store_context_messages=False,
        store_context_from=None,
        **settings_args,
    ):
        if not isinstance(application_id, str) or not application_id:
            raise ValueError("application_id is required")
        if max_messages is not None and (
            isinstance(max_messages, bool)
            or not isinstance(max_messages, int)
            or max_messages < 0
        ):
            raise ValueError("max_messages must be a non-negative integer or None")
        super().__init__(
            source_id,
            load_messages=load_messages,
            store_inputs=store_inputs,
            store_outputs=store_outputs,
            store_context_messages=store_context_messages,
            store_context_from=store_context_from,
        )
        self.settings = resolve_settings(settings, **settings_args)
        self.connection = Connection(self.settings, session=session)
        self.dataset = DataSet.of(self.settings["namespace"], set_name)
        self.max_messages = max_messages
        self.ttl_seconds = validate_ttl(ttl_seconds)
        components = (key_prefix, tenant_id, application_id, agent_id, source_id)
        if any(
            value is not None and not isinstance(value, str) for value in components
        ):
            raise ValueError("Scope identifiers must be strings")
        self._prefix = "|".join(quote(value or "", safe="") for value in components)

    def _scope(self, session_id):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        return self._prefix + "|" + quote(session_id, safe="")

    async def _meta(self, scope):
        session = await self.connection.get_session()
        rows = await checked(
            session.query(self.dataset.id(scope + "|session")), missing_ok=True
        )
        return rows[0].record.bins if rows and rows[0].record is not None else None

    async def _read(self, scope):
        meta = await self._meta(scope)
        if meta is None:
            return []
        session = await self.connection.get_session()
        records = []
        for start in range(meta.get("trim_floor", 0), meta["next_seq"], _BATCH_SIZE):
            keys = self.dataset.ids(
                *(
                    f"{scope}|msg|{seq}"
                    for seq in range(start, min(start + _BATCH_SIZE, meta["next_seq"]))
                )
            )
            rows = await checked(session.query(*keys), missing_ok=True)
            by_seq = {
                row.record.bins["seq"]: row.record.bins["payload"]
                for row in rows
                if row.record is not None
            }
            records.extend(
                (seq, Message.from_json(by_seq[seq]))
                for seq in range(start, min(start + _BATCH_SIZE, meta["next_seq"]))
                if seq in by_seq
            )
        return records

    async def get_messages(self, session_id, *, state=None, **kwargs):
        return [message for _, message in await self._read(self._scope(session_id))]

    async def _allocate(self, scope, count):
        session = await self.connection.get_session()
        rows = await checked(
            apply_ttl(
                session.upsert(self.dataset.id(scope + "|session"))
                .bin("trim_floor")
                .add(0)
                .bin("next_seq")
                .add(count)
                .bin("next_seq")
                .get(),
                self.ttl_seconds,
            )
        )
        end = rows[0].operation_result(2)
        if not isinstance(end, int):
            raise TypeError("Sequence allocation returned no integer next_seq")
        return range(end - count, end)

    async def _occupied(self, scope, seqs):
        session = await self.connection.get_session()
        for start in range(0, len(seqs), _BATCH_SIZE):
            keys = self.dataset.ids(
                *(f"{scope}|msg|{seq}" for seq in seqs[start : start + _BATCH_SIZE])
            )
            rows = await checked(session.query(*keys), missing_ok=True)
            if any(row.record is not None for row in rows):
                return True
        return False

    async def save_messages(self, session_id, messages, *, state=None, **kwargs):
        scope = self._scope(session_id)
        if self.max_messages == 0:
            return
        try:
            await self._save(scope, messages)
        except AerospikeError as exc:
            if (
                self.ttl_seconds is not None
                and exc.result_code == ResultCode.FAIL_FORBIDDEN
            ):
                raise RuntimeError(
                    "TTL writes require namespace nsup-period > 0; allow-ttl-without-nsup is testing-only"
                ) from exc
            raise

    async def _save(self, scope, messages):
        existing = await self._read(scope)
        pending = filter_new_messages([message for _, message in existing], messages)
        session = await self.connection.get_session()
        if not pending:
            await self._allocate(scope, 0)
        inserted = []
        for attempt in range(5):
            if not pending:
                break
            allocations = list(await self._allocate(scope, len(pending)))
            if await self._occupied(scope, allocations):
                continue
            retry = []
            for start in range(0, len(pending), _BATCH_SIZE):
                batch = list(
                    zip(
                        allocations[start : start + _BATCH_SIZE],
                        pending[start : start + _BATCH_SIZE],
                    )
                )
                payloads = {seq: message.to_json() for seq, message in batch}
                builder = session
                for seq, message in batch:
                    builder = apply_ttl(
                        builder.insert(self.dataset.id(f"{scope}|msg|{seq}")).put(
                            {
                                "seq": seq,
                                "payload": payloads[seq],
                                "role": str(message.role),
                            }
                        ),
                        self.ttl_seconds,
                    )
                try:
                    stream = await builder.execute()
                    rows = await stream.collect()
                except RecordExistsError:
                    if len(batch) != 1:
                        raise
                    rows = [None]
                if len(rows) != len(batch):
                    raise RuntimeError(
                        "History batch returned incomplete per-key results"
                    )
                by_index = {row.index: row for row in rows if row is not None}
                for i, (seq, message) in enumerate(batch):
                    row = by_index.get(i, rows[i])
                    if row is not None and row.is_ok:
                        inserted.append((seq, message))
                        continue
                    if (
                        row is not None
                        and row.result_code != ResultCode.KEY_EXISTS_ERROR
                    ):
                        row.or_raise()
                    old = await checked(
                        session.query(self.dataset.id(f"{scope}|msg|{seq}")),
                        missing_ok=True,
                    )
                    if not old or old[0].record.bins.get("payload") != payloads[seq]:
                        retry.append(message)
                    else:
                        inserted.append((seq, message))
            pending = retry
        if pending:
            raise RuntimeError("History sequence collision retries exhausted")
        if self.max_messages is not None:
            await self._apply_trim(scope, existing + inserted)

    async def _trim(self, scope):
        await self._apply_trim(scope, await self._read(scope))

    async def _apply_trim(self, scope, records):
        boundary = _trim_start_index(
            [message for _, message in records], self.max_messages
        )
        if not boundary:
            return
        session = await self.connection.get_session()
        for start in range(0, boundary, _BATCH_SIZE):
            keys = [
                self.dataset.id(f"{scope}|msg|{seq}")
                for seq, _ in records[start : min(start + _BATCH_SIZE, boundary)]
            ]
            await checked(session.delete(*keys), missing_ok=True)
        floor = records[boundary - 1][0] + 1
        try:
            await checked(
                session.update(self.dataset.id(scope + "|session"))
                .where(Exp.lt(Exp.int_bin("trim_floor"), Exp.val(floor)))
                .bin("trim_floor")
                .set_to(floor)
                .with_no_change_in_expiration(),
                missing_ok=True,
            )
        except FilteredOutError:
            pass

    async def clear(self, session_id):
        scope = self._scope(session_id)
        meta = await self._meta(scope)
        if meta is None:
            return
        session = await self.connection.get_session()
        for start in range(0, meta["next_seq"], _BATCH_SIZE):
            keys = self.dataset.ids(
                *(
                    f"{scope}|msg|{seq}"
                    for seq in range(start, min(start + _BATCH_SIZE, meta["next_seq"]))
                )
            )
            await checked(session.delete(*keys), missing_ok=True)
        try:
            await checked(
                session.update(self.dataset.id(scope + "|session"))
                .where(Exp.lt(Exp.int_bin("trim_floor"), Exp.val(meta["next_seq"])))
                .bin("trim_floor")
                .set_to(meta["next_seq"])
                .with_no_change_in_expiration(),
                missing_ok=True,
            )
        except FilteredOutError:
            pass

    async def aclose(self):
        await self.connection.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()
