"""Set MIGRATION_DATABASE_URL explicitly for a non-default database.

For a legacy create_all database run "alembic stamp 0002" first. Only the
known application schema may be adopted. Never mark unknown tables as migrated.
"""

import asyncio
import os
from logging.config import fileConfig

from sqlalchemy import create_engine, inspect, pool
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import context
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.util import CommandError
from app.live.storage.schema import metadata
from app.repositories.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)
target_metadata = [Base.metadata, metadata]
url = make_url(
    config.attributes.get("migration_url")
    or os.getenv("MIGRATION_DATABASE_URL")
    or config.get_main_option("sqlalchemy.url")
)


def check_baseline(connection: Connection) -> None:
    inspector = inspect(connection)
    names = set(inspector.get_table_names()) - {"alembic_version"}
    current = context.get_context()
    heads = current.get_current_heads()
    if heads and heads != ("0002",):
        return
    if not heads and not names:
        return
    if heads:
        names = {n for n in names if not n.startswith("rollback_0003_")}
    expected = set(Base.metadata.tables)
    if names != expected:
        raise CommandError(
            f"Unknown baseline schema: missing {sorted(expected-names)}, extra {sorted(names-expected)}"
        )
    comparison = MigrationContext.configure(
        connection,
        opts={
            "compare_server_default": not heads,
            "include_name": lambda name, kind, parents: kind != "table" or name in expected,
        },
    )
    differences = compare_metadata(comparison, Base.metadata)
    if heads:
        # 0001 used server defaults and a nullable FK where the ORM uses Python
        # defaults and a required FK. Both known baselines must remain readable.
        differences = [
            diff
            for diff in differences
            if not (
                isinstance(diff, list)
                and len(diff) == 1
                and diff[0][0] == "modify_nullable"
                and diff[0][2:4] == ("order_items", "order_id")
            )
        ]
    for table in Base.metadata.sorted_tables:
        if inspector.get_pk_constraint(table.name)["constrained_columns"] != list(
            table.primary_key.columns.keys()
        ):
            differences.append(("primary_key", table.name))
    if differences:
        raise CommandError(f"Unknown baseline schema: {differences}")
    if not heads and current.opts.get("destination_rev") != ("0002",):
        raise CommandError(
            "Known unversioned create_all schema: run alembic stamp 0002 before upgrade"
        )


def migrate(connection: Connection) -> None:
    context.configure(
        connection=connection, target_metadata=target_metadata, compare_server_default=True
    )
    with context.begin_transaction():
        check_baseline(connection)
        context.run_migrations()


async def run_async() -> None:
    engine = create_async_engine(url, poolclass=pool.NullPool)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(migrate)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
elif url.get_dialect().is_async:
    asyncio.run(run_async())
else:
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.begin() as connection:
        migrate(connection)
