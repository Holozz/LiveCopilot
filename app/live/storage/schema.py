"""Live-only metadata. Existing application create_all never creates these tables."""

from sqlalchemy import BigInteger, Column, Index, MetaData, String, Table, Text

metadata = MetaData()


def identity(*extra: str) -> list[Column]:
    return [
        Column(k, String(128), primary_key=True) for k in ("room_id", "live_session_id", *extra)
    ]


sessions = Table(
    "live_sessions",
    metadata,
    *identity(),
    Column("change_seq", BigInteger, nullable=False),
    Column("summary_version", String(128)),
)
events = Table(
    "live_events",
    metadata,
    *identity("source_type", "event_id"),
    Column("start_ms", BigInteger, nullable=False),
    Column("end_ms", BigInteger, nullable=False),
    Column("op", String(8), nullable=False),
    Column("data", Text, nullable=False),
    Column("change_seq", BigInteger, nullable=False),
    Index(
        "ix_live_time", "room_id", "live_session_id", "source_type", "op", "start_ms", "event_id"
    ),
)
changes = Table(
    "live_changes",
    metadata,
    *identity(),
    Column("change_seq", BigInteger, primary_key=True),
    Column("data", Text, nullable=False),
)
offsets = Table(
    "live_offsets", metadata, *identity("consumer"), Column("through", BigInteger, nullable=False)
)
sources = Table(
    "live_sources",
    metadata,
    *identity("source_type"),
    Column("after_id", String(32), nullable=False),
    Column("target", Text, nullable=False),
    Column("complete_until", BigInteger, nullable=False),
)
snapshots = Table(
    "live_snapshots",
    metadata,
    *identity("source_type", "snapshot_key"),
    Column("kind", String(16), nullable=False),
    Column("data", Text, nullable=False),
)
