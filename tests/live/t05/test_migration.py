"""Run migrations only on disposable databases."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from alembic import command
from alembic.config import Config
from alembic.util import CommandError
from app.live.storage.schema import metadata
from app.repositories.models import Base


@pytest.fixture
def db(tmp_path: Path):
    url = "sqlite:///" + (tmp_path / "test.db").as_posix()
    cfg = Config("alembic.ini")
    cfg.attributes["migration_url"] = url
    engine = create_engine(url)
    yield cfg, engine
    engine.dispose()


@pytest.mark.parametrize("baseline", ["empty", "0002", "create_all"])
def test_upgrade_rollback_reapply(db, baseline):
    cfg, engine = db
    if baseline == "0002":
        command.upgrade(cfg, "0002")
    if baseline == "create_all":
        Base.metadata.create_all(engine)
        with pytest.raises(CommandError, match="stamp 0002"):
            command.upgrade(cfg, "head")
        with pytest.raises(CommandError, match="stamp 0002"):
            command.stamp(cfg, "head")
        command.stamp(cfg, "0002")
    if baseline != "empty":
        with engine.begin() as c:
            c.execute(text("INSERT INTO products VALUES ('a','item','test',12,3,'','')"))
    cfg.attributes["migration_url"] = str(engine.url).replace("sqlite:", "sqlite+aiosqlite:")
    command.upgrade(cfg, "head")
    assert set(metadata.tables) <= set(inspect(engine).get_table_names())
    with engine.begin() as c:
        c.execute(text("INSERT INTO live_sessions VALUES ('42','501',1,NULL)"))
    command.downgrade(cfg, "0002")
    assert not set(metadata.tables) & set(inspect(engine).get_table_names())
    command.upgrade(cfg, "head")
    with engine.connect() as c:
        assert c.scalar(text("SELECT change_seq FROM live_sessions")) == 1
        if baseline != "empty":
            assert c.scalar(text("SELECT inventory FROM products")) == 3
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == "0003"


@pytest.mark.parametrize(
    "sql",
    [
        "CREATE TABLE unknown(id int)",
        "ALTER TABLE orders ADD COLUMN unexpected int",
        "DROP INDEX ix_orders_status",
    ],
)
def test_refuse_unknown(db, sql):
    cfg, engine = db
    Base.metadata.create_all(engine)
    with engine.begin() as c:
        c.execute(text(sql))
    with pytest.raises(CommandError, match="Unknown"):
        command.stamp(cfg, "0002")
    assert "alembic_version" not in inspect(engine).get_table_names()


def test_versioned_drift(db):
    cfg, engine = db
    command.upgrade(cfg, "0002")
    with engine.begin() as c:
        c.execute(text("DROP INDEX ix_orders_status"))
    with pytest.raises(CommandError, match="Unknown"):
        command.upgrade(cfg, "head")
    assert "live_events" not in inspect(engine).get_table_names()


def test_incomplete_rollback(db):
    cfg, engine = db
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0002")
    with engine.begin() as c:
        c.execute(text("ALTER TABLE rollback_0003_live_sessions ADD COLUMN extra int"))
    with pytest.raises(CommandError, match="Unexpected rollback"):
        command.upgrade(cfg, "head")
    assert "live_events" not in inspect(engine).get_table_names()


def test_postgres_offline_ddl(db):
    from io import StringIO

    cfg, _ = db
    cfg.attributes["migration_url"] = "postgresql+asyncpg://localhost/test"
    cfg.output_buffer = StringIO()
    command.upgrade(cfg, "head", sql=True)
    ddl = cfg.output_buffer.getvalue()
    assert "CREATE TABLE live_events" in ddl and "CREATE INDEX ix_live_time" in ddl
