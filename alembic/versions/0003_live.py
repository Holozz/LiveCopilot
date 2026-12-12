"""Live projection. Downgrade parks the six tables for a lossless re-upgrade."""

from sqlalchemy import BigInteger, Column, Index, MetaData, String, Table, Text, inspect

from alembic import op
from alembic.util import CommandError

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

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if not op.get_context().as_sql:
        inspector = inspect(bind)
        names = set(inspector.get_table_names())
        parked = {"rollback_0003_" + name for name in metadata.tables}
        if names.intersection(metadata.tables):
            raise CommandError("Unexpected live tables on revision 0002")
        if names & parked:
            for table in metadata.sorted_tables:
                name = "rollback_0003_" + table.name
                if name not in names:
                    raise CommandError(f"Missing rollback table {name}")
                columns = inspector.get_columns(name)
                if [(c["name"], str(c["type"]), c["nullable"]) for c in columns] != [
                    (c.name, str(c.type), c.nullable) for c in table.columns
                ] or inspector.get_pk_constraint(name)["constrained_columns"] != list(
                    table.primary_key.columns.keys()
                ):
                    raise CommandError(f"Unexpected rollback schema for {name}")
            for table in metadata.sorted_tables:
                op.rename_table("rollback_0003_" + table.name, table.name)
            return
    metadata.create_all(bind, checkfirst=False)


def downgrade() -> None:
    if not op.get_context().as_sql:
        names = set(inspect(op.get_bind()).get_table_names())
        if any("rollback_0003_" + n in names or n not in names for n in metadata.tables):
            raise CommandError("Incomplete live schema or conflicting rollback tables")
    for table in metadata.sorted_tables:
        op.rename_table(table.name, "rollback_0003_" + table.name)
