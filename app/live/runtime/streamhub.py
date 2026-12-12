"""Validate the caller with StreamHub before asking its internal scope service."""

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config.settings import Settings
from app.core.exceptions import AppError, UnauthorizedError
from app.live.contracts import AccessScope


class _Session(BaseModel):
    userId: int = Field(strict=True, gt=0)


class StreamHub:
    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        self._auth = settings.streamhub_auth_url.rstrip("/")
        self._live = settings.streamhub_live_url.rstrip("/")
        self._token = settings.streamhub_copilot_token
        self._client = client

    async def authenticate(self, authorization: str, trace_id: str) -> str:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise UnauthorizedError()
        if not self._auth:
            raise AppError("StreamHub identity unavailable", http_status=503)
        try:
            response = await self._client.post(
                self._auth + "/api/v1/auth/introspect",
                headers={"Authorization": authorization, "X-Trace-Id": trace_id},
            )
            if response.status_code in {401, 403}:
                raise UnauthorizedError()
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict) or body.get("success") is not True:
                raise UnauthorizedError()
            return str(_Session.model_validate(body.get("data")).userId)
        except (httpx.HTTPError, ValueError) as exc:
            raise AppError("StreamHub identity unavailable", http_status=503) from exc

    async def fetch_scope(self, payload: dict[str, object]) -> AccessScope:
        token = self._token.get_secret_value()
        if not self._live or not token:
            raise OSError("scope service unavailable")
        try:
            response = await self._client.post(
                self._live + "/internal/copilot/v1/scope",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )
            if response.status_code in {401, 403}:
                raise PermissionError
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("invalid scope envelope")
            if body.get("success") is not True:
                if body.get("code") in {"UNAUTHORIZED", "FORBIDDEN", "COMMON-401", "COMMON-403"}:
                    raise PermissionError
                raise OSError("scope service unavailable")
            return AccessScope.model_validate(body.get("data"))
        except (httpx.HTTPError, ValidationError) as exc:
            raise OSError("scope service unavailable") from exc
