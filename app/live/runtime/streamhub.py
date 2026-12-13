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

    @property
    def configured(self) -> bool:
        return (
            _origin(self._auth)
            and _origin(self._live)
            and bool(self._token.get_secret_value().strip())
        )

    async def authenticate(self, authorization: str, trace_id: str) -> str:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise UnauthorizedError()
        if not _origin(self._auth):
            raise AppError("StreamHub identity unavailable", http_status=503)
        try:
            response = await self._client.post(
                self._auth + "/api/v1/auth/introspect",
                headers={"Authorization": authorization, "X-Trace-Id": trace_id},
                follow_redirects=False,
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
        if not _origin(self._live) or not token.strip():
            raise OSError("scope service unavailable")
        try:
            response = await self._client.post(
                self._live + "/internal/copilot/v1/scope",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
                follow_redirects=False,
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


def _origin(value: str) -> bool:
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL:
        return False
    return bool(
        url.scheme in ("http", "https")
        and url.host
        and url.path == "/"
        and not (url.userinfo or url.query or url.fragment)
    )
