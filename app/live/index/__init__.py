"""Opt-in LiveCopilot index. T14 owns the HTTP client and embedding provider."""

from .qdrant import QdrantIndex

__all__ = ["QdrantIndex"]
