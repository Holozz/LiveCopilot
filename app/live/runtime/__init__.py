"""Live runtime. G1 only registers actual capabilities supplied by the application."""

import httpx

from app.config.settings import Settings
from app.infra.rate_limit import RateLimiter
from app.live.context import LiveContextProvider
from app.live.orchestration import LiveGraph
from app.providers.base import LLMProvider

from .service import LiveService
from .streamhub import StreamHub


class LiveRuntime:
    def __init__(self, settings: Settings, llm: LLMProvider, limiter: RateLimiter) -> None:
        self.client = httpx.AsyncClient(timeout=3, trust_env=False)
        self.streamhub = StreamHub(settings, self.client)
        self.service = LiveService(
            LiveContextProvider(self.streamhub.fetch_scope), LiveGraph(llm), {}, limiter
        )

    async def aclose(self) -> None:
        await self.client.aclose()
