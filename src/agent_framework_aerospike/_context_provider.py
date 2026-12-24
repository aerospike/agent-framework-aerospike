from __future__ import annotations

import hashlib
import json

from aerospike_sdk import Filter as IndexFilter
from agent_framework import (
    ContextProvider,
    Filter,
    FilterGroup,
    Message,
    VectorStoreCollectionDefinition,
    VectorStoreField,
)

from ._vector_store import AerospikeCollection


class AerospikeContextProvider(ContextProvider):
    def __init__(
        self,
        *,
        embedding_generator=None,
        collection_name=None,
        application_id=None,
        agent_id=None,
        user_id=None,
        dimensions=1536,
        top_k=10,
        source_id="aerospike_memory",
        ttl_seconds=None,
        **collection_options,
    ):
        super().__init__(source_id)
        scopes = {
            "application_id": application_id,
            "agent_id": agent_id,
            "user_id": user_id,
        }
        if not any(scopes.values()):
            raise ValueError(
                "At least one of application_id, agent_id, user_id is required"
            )
        if any(
            value is not None and (not isinstance(value, str) or not value)
            for value in scopes.values()
        ):
            raise ValueError(
                "Scope identifiers must be non-empty strings when supplied"
            )
        if embedding_generator is None or not collection_name:
            raise ValueError("embedding_generator and collection_name are required")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        self.scopes = {key: value for key, value in scopes.items() if value is not None}
        self.top_k = top_k
        definition = VectorStoreCollectionDefinition(
            [
                VectorStoreField("key", name="id", type_="str"),
                *(
                    VectorStoreField(
                        "data", name=name, type_="str", is_indexed=name in scopes
                    )
                    for name in (
                        *scopes,
                        "conversation_id",
                        "message_id",
                        "author_name",
                        "role",
                        "content",
                    )
                ),
                VectorStoreField(
                    "vector",
                    name="embedding",
                    type_="list[float]",
                    dimensions=dimensions,
                    distance_function="cosine_similarity",
                ),
            ]
        )
        self.collection = AerospikeCollection(
            definition=definition,
            collection_name=collection_name,
            embedding_generator=embedding_generator,
            ttl_seconds=ttl_seconds,
            **collection_options,
        )

    async def after_run(self, *, agent, session, context, state):
        conversation_id = session.session_id or context.session_id
        if not conversation_id:
            raise ValueError("A session id is required to store memories")
        messages = list(context.input_messages)
        if context.response is not None:
            messages.extend(context.response.messages)
        records = {}
        for message in messages:
            text = message.text
            if message.role not in ("user", "assistant", "system") or not text.strip():
                continue
            identity = [
                self.scopes,
                conversation_id,
                ["id", message.message_id]
                if message.message_id
                else ["text", str(message.role), text],
            ]
            key = hashlib.sha256(
                json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            records[key] = {
                "id": key,
                **{
                    name: self.scopes.get(name, "")
                    for name in ("application_id", "agent_id", "user_id")
                },
                "conversation_id": conversation_id,
                "message_id": message.message_id or "",
                "author_name": message.author_name or "",
                "role": str(message.role),
                "content": text,
                "embedding": text,
            }
        if records:
            await self.collection.upsert(list(records.values()))

    async def before_run(self, *, agent, session, context, state):
        text = "\n".join(message.text for message in context.input_messages).strip()
        if not text:
            return
        await self.collection.ensure_collection_exists()
        primary = next(
            name
            for name in ("user_id", "agent_id", "application_id")
            if name in self.scopes
        )
        remaining = [
            Filter(name, "eq", value)
            for name, value in self.scopes.items()
            if name != primary
        ]
        filter = (
            FilterGroup("and", remaining)
            if len(remaining) > 1
            else remaining[0]
            if remaining
            else None
        )
        results = await self.collection.search(
            text,
            top=self.top_k,
            filter=filter,
            operation_options={
                "index_predicate": IndexFilter.equal(primary, self.scopes[primary])
            },
        )
        memories = [row["record"] async for row in results]
        if memories:
            context.extend_messages(
                self,
                [
                    Message(
                        "user",
                        [
                            "Relevant memories:\n"
                            + "\n".join(memory["content"] for memory in memories)
                        ],
                    )
                ],
                origin_session_ids=sorted(
                    {memory["conversation_id"] for memory in memories}
                ),
            )

    async def aclose(self):
        await self.collection.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()
