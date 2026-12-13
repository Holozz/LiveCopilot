"""Lifecycle and dependency assembly for the opt-in live API."""

import asyncio
import logging
from contextlib import AsyncExitStack

import httpx
from redis.asyncio import Redis
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config.settings import Settings
from app.infra.rate_limit import RateLimiter
from app.live.analysis import AnalysisHandler
from app.live.cache import CachedIndex, MemoryIndexCache
from app.live.context import LiveContextProvider
from app.live.context.redis_memory import RedisConversationStore
from app.live.contracts import Capability, Handler, Index
from app.live.index import QdrantIndex
from app.live.indexing import IndexConsumer
from app.live.orchestration import LiveGraph
from app.live.orchestration.budget import BudgetLimits
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.embeddings import BgeM3EmbeddingProvider, OpenAICompatibleEmbeddingProvider
from app.providers.reranker import CrossEncoderRerankProvider

from .service import LiveService
from .streamhub import StreamHub
from .worker import LiveWorker

logger = logging.getLogger(__name__)


class LiveRuntime:
    def __init__(
        self,
        settings: Settings,
        llm: LLMProvider,
        limiter: RateLimiter,
        *,
        redis: Redis | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self._resources = AsyncExitStack()
        self.client = httpx.AsyncClient(timeout=3, trust_env=False)
        self._resources.push_async_callback(self.client.aclose)
        self.streamhub = StreamHub(settings, self.client)
        self.handlers: dict[Capability, Handler] = {}
        self.store: SqlEventStore | None = None
        self.service = LiveService(
            LiveContextProvider(self.streamhub.fetch_scope),
            LiveGraph(llm, BudgetLimits(model_context_tokens=settings.live_model_context_tokens)),
            self.handlers,
            limiter,
            memory=RedisConversationStore(redis) if redis is not None else None,
        )

    async def start(self, engine: AsyncEngine) -> None:
        s = self.settings
        if not any(
            (
                s.live_qa_enabled,
                s.live_analysis_enabled,
                s.live_drafts_enabled,
                s.live_worker_enabled,
            )
        ):
            return
        if not self.streamhub.configured:
            logger.warning("live_assembly_unavailable reason=streamhub_configuration")
            return
        if s.live_drafts_enabled and s.llm_configured:
            from app.live.drafts import DraftHandler

            self.handlers["draft"] = DraftHandler(self.llm)
        if any((s.live_qa_enabled, s.live_analysis_enabled, s.live_worker_enabled)):
            await self._start_storage(engine)
        logger.info("live_assembly_ready capabilities=%s", ",".join(sorted(self.handlers)))

    async def _start_storage(self, engine: AsyncEngine) -> None:
        s = self.settings
        try:
            async with engine.connect() as conn:
                tables = await conn.run_sync(lambda c: inspect(c).get_table_names())
        except Exception as exc:
            logger.warning("live_storage_unavailable error=%s", type(exc).__name__)
            return
        if not set(metadata.tables).issubset(tables):
            logger.warning("live_storage_unavailable reason=missing_migration")
            return

        index = await self._open_index() if s.live_qa_enabled or s.live_worker_enabled else None
        store = self.store = SqlEventStore(engine, index_version=index.version if index else None)
        self.service.store = store
        if s.live_qa_enabled:
            from app.live.qa import QuestionHandler

            ranker = CrossEncoderRerankProvider(s) if s.cross_encoder_configured else None
            read_index: Index | None = index
            if index is not None and s.live_history_cache_enabled:
                read_index = CachedIndex(
                    index,
                    store,
                    MemoryIndexCache(),
                    cache_version="native-bm25-rrf2-event384-v1",
                    index_version=index.version,
                    version_for_target=store.candidate_version,
                )
            retrieval = LiveRetrieval(store, read_index, ranker)
            self.handlers["qa"] = QuestionHandler(
                retrieval,
                store,
                self.llm if s.llm_configured else None,
                use_summaries=s.live_summaries_enabled,
            )
        if s.live_analysis_enabled:
            self.handlers["analysis"] = AnalysisHandler(store, read_live=True)
        if s.live_worker_enabled:
            consumer = (
                None
                if index is None
                else IndexConsumer(
                    store,
                    index,
                    index.embedding,
                    model=index.metadata["model"],
                    index_version=index.version,
                )
            )
            try:
                worker = LiveWorker(s, store, self.streamhub, self.client, consumer)
            except ValueError as exc:
                logger.warning("live_worker_unavailable reason=%s", exc)
                return
            task = asyncio.create_task(worker.run(), name="live-worker")
            self._resources.push_async_callback(_stop_worker, task)

    async def _open_index(self) -> QdrantIndex | None:
        s = self.settings
        if not s.live_index_version and not s.live_qdrant_url:
            return None
        try:
            if not s.live_index_version or not s.live_qdrant_url:
                raise ValueError("index configuration is incomplete")
            embedding: EmbeddingProvider
            if s.embedding_configured:
                embedding_client = await self._resources.enter_async_context(
                    httpx.AsyncClient(
                        base_url=s.embedding_base_url.rstrip("/"), timeout=10, trust_env=False
                    )
                )
                embedding = OpenAICompatibleEmbeddingProvider(s, client=embedding_client)
                model = s.embedding_model
            else:
                local = BgeM3EmbeddingProvider(s)
                if not await asyncio.to_thread(lambda: local.available):
                    raise ValueError("local embedding unavailable")
                embedding = local
                model = s.local_embedding_model
            client = await self._resources.enter_async_context(
                httpx.AsyncClient(
                    base_url=s.live_qdrant_url.rstrip("/"), timeout=3, trust_env=False
                )
            )
            index = QdrantIndex(client, embedding, model=model, index_version=s.live_index_version)
            await index.initialize()
        except Exception as exc:
            logger.warning("live_index_unavailable error=%s", type(exc).__name__)
            return None
        logger.info("live_index_ready version=%s", index.version)
        return index

    async def aclose(self) -> None:
        await self._resources.aclose()


async def _stop_worker(task: asyncio.Task[None]) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
