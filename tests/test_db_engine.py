"""make_engine 的连接超时和探活配置（不需要数据库）。"""

import os

import pytest
from sqlalchemy import text

from photo_filter import db


def test_make_engine_sets_timeouts_and_pre_ping(monkeypatch):
    captured = {}

    def fake_create_async_engine(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return "engine"

    monkeypatch.setattr(db, "create_async_engine", fake_create_async_engine)
    assert db.make_engine("postgresql+asyncpg://u@h:5432/d") == "engine"
    assert captured["url"] == "postgresql+asyncpg://u@h:5432/d"
    assert captured["pool_pre_ping"] is True
    assert captured["connect_args"] == {
        "timeout": db.DB_CONNECT_TIMEOUT,
        "command_timeout": db.DB_COMMAND_TIMEOUT,
    }


def test_make_engine_overrides(monkeypatch):
    captured = {}
    monkeypatch.setattr(db, "create_async_engine", lambda url, **kw: captured.update(kw))
    db.make_engine("postgresql+asyncpg://u@h/d", connect_timeout=3, command_timeout=7)
    assert captured["connect_args"] == {"timeout": 3, "command_timeout": 7}


async def test_command_timeout_applies_to_queries():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is required")
    engine = db.make_engine(url, command_timeout=1)
    try:
        async with engine.connect() as conn:
            assert (await conn.execute(text("select 1"))).scalar() == 1
            with pytest.raises(Exception) as exc:
                await conn.execute(text("select pg_sleep(5)"))
            assert "Timeout" in type(exc.value).__name__ or "timeout" in str(exc.value).lower()
    finally:
        await engine.dispose()
