from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    select,
    text,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class PhotoRecord(Base):
    __tablename__ = "photo_records"
    __table_args__ = (
        UniqueConstraint("file_hash", name="uq_photo_file_hash"),
        Index("idx_photo_records_status", "status"),
        Index("idx_photo_records_source_dir", "source_dir"),
        Index("idx_photo_records_processed_at", "processed_at"),
        Index("idx_photo_records_capture_time", "capture_time"),
        Index("idx_photo_records_camera", "camera"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    file_stem: Mapped[str] = mapped_column(String(255), nullable=False)
    source_dir: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_hash: Mapped[str | None] = mapped_column(String(64))
    jpg_path: Mapped[str | None] = mapped_column(String(1024))
    arw_path: Mapped[str | None] = mapped_column(String(1024))
    camera: Mapped[str | None] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    confidence: Mapped[float | None] = mapped_column(Float)
    verdict_reasons: Mapped[str | None] = mapped_column(Text)
    llm_model: Mapped[str | None] = mapped_column(String(100))
    llm_response: Mapped[str | None] = mapped_column(Text)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    capture_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class ScannedDirectory(Base):
    __tablename__ = "scanned_directories"
    __table_args__ = (
        UniqueConstraint("dir_path", "camera", name="uq_scanned_dir"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    dir_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    camera: Mapped[str] = mapped_column(String(50), nullable=False)
    file_count: Mapped[int] = mapped_column(Integer, nullable=False)
    scanned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(),
    )
    completed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# 数据库连接的超时。asyncpg 不读 libpq 的 keepalives / tcp_user_timeout，
# 只能在这里兜底：
# - DB_CONNECT_TIMEOUT：建连（含认证）的上限，秒（asyncpg.connect 的 timeout）。
# - DB_COMMAND_TIMEOUT：单条语句的上限，秒（asyncpg 的 command_timeout）。
#   数据库主机宕机、连接卡死时，语句最多等这么久就报错，
#   而不是挂到内核 TCP 重传超时（约 15 分钟）。也约束 pre_ping 的探测语句。
# - pool_pre_ping：从连接池取连接前先探一次，
#   池里已经断掉的连接（数据库重启、切主）会被丢弃重连。
DB_CONNECT_TIMEOUT = 10.0
DB_COMMAND_TIMEOUT = 60.0


def make_engine(
    database_url: str,
    *,
    connect_timeout: float = DB_CONNECT_TIMEOUT,
    command_timeout: float = DB_COMMAND_TIMEOUT,
):
    return create_async_engine(
        database_url,
        echo=False,
        pool_pre_ping=True,
        connect_args={"timeout": connect_timeout, "command_timeout": command_timeout},
    )


def make_session_factory(engine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def init_db(engine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(
            "ALTER TABLE photo_records "
            "ADD COLUMN IF NOT EXISTS capture_time TIMESTAMP WITH TIME ZONE"
        ))
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_photo_records_capture_time "
            "ON photo_records (capture_time DESC)"
        ))
        # Idempotent data repair for directories completed by failed analyses.
        await conn.execute(text(
            "UPDATE scanned_directories AS d SET completed = false "
            "WHERE d.completed = true AND EXISTS ("
            "SELECT 1 FROM photo_records AS p WHERE p.source_dir = d.dir_path "
            "AND p.status IN ('error', 'pending'))"
        ))


async def get_processed_keys(session: AsyncSession) -> set[tuple[str, str]]:
    result = await session.execute(
        select(PhotoRecord.file_stem, PhotoRecord.source_dir).where(
            PhotoRecord.status.not_in(("error", "pending")),
        )
    )
    return {(row[0], row[1]) for row in result.all()}


async def get_daily_count(session: AsyncSession, day: date | None = None) -> int:
    day = day or date.today()
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    end = datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=timezone.utc)
    result = await session.execute(
        select(func.count(PhotoRecord.id)).where(
            PhotoRecord.processed_at.between(start, end),
            PhotoRecord.status != "pending",
        )
    )
    return result.scalar_one()


async def find_record_by_hash(
    session: AsyncSession, file_hash: str,
) -> PhotoRecord | None:
    result = await session.execute(
        select(PhotoRecord).where(PhotoRecord.file_hash == file_hash)
    )
    return result.scalar_one_or_none()


async def upsert_record(session: AsyncSession, record: PhotoRecord) -> PhotoRecord:
    result = await session.execute(
        select(PhotoRecord).where(
            PhotoRecord.file_stem == record.file_stem,
            PhotoRecord.source_dir == record.source_dir,
        )
    )
    existing = result.scalar_one_or_none()
    if existing:
        existing.file_hash = record.file_hash
        existing.jpg_path = record.jpg_path
        existing.arw_path = record.arw_path
        existing.status = record.status
        existing.confidence = record.confidence
        existing.verdict_reasons = record.verdict_reasons
        existing.llm_model = record.llm_model
        existing.llm_response = record.llm_response
        existing.capture_time = record.capture_time
        existing.processed_at = record.processed_at
        existing.updated_at = datetime.now(timezone.utc)
        return existing
    session.add(record)
    return record


async def get_error_records(session: AsyncSession) -> list[PhotoRecord]:
    result = await session.execute(
        select(PhotoRecord).where(PhotoRecord.status == "error")
    )
    return list(result.scalars().all())


async def get_records_missing_capture_time(
    session: AsyncSession, limit: int,
) -> list[PhotoRecord]:
    result = await session.execute(
        select(PhotoRecord)
        .where(
            PhotoRecord.capture_time.is_(None),
            PhotoRecord.jpg_path.is_not(None),
        )
        .order_by(PhotoRecord.processed_at.desc().nulls_last())
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_review_photos(
    session: AsyncSession,
    status: str | None = None,
    camera: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[PhotoRecord], int]:
    base_filter = [
        PhotoRecord.status.in_(["rejected", "review"]),
        ~PhotoRecord.source_dir.contains("@eaDir"),
    ]
    query = select(PhotoRecord).where(*base_filter)
    count_query = select(func.count(PhotoRecord.id)).where(*base_filter)
    if status:
        query = query.where(PhotoRecord.status == status)
        count_query = count_query.where(PhotoRecord.status == status)
    if camera:
        query = query.where(PhotoRecord.camera == camera)
        count_query = count_query.where(PhotoRecord.camera == camera)

    total = (await session.execute(count_query)).scalar_one()
    query = query.order_by(
        PhotoRecord.capture_time.desc().nulls_last(),
        PhotoRecord.processed_at.desc().nulls_last(),
        PhotoRecord.source_dir.desc(),
        PhotoRecord.file_stem.desc(),
    )
    query = query.offset(offset).limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all()), total


async def get_photo_by_id(
    session: AsyncSession, photo_id: int,
) -> PhotoRecord | None:
    return await session.get(PhotoRecord, photo_id)


async def get_cameras(session: AsyncSession) -> list[str]:
    result = await session.execute(
        select(PhotoRecord.camera)
        .where(PhotoRecord.camera.is_not(None))
        .distinct()
    )
    return [row[0] for row in result.all()]


async def get_stats(session: AsyncSession) -> dict[str, int]:
    result = await session.execute(
        select(PhotoRecord.status, func.count(PhotoRecord.id)).group_by(PhotoRecord.status)
    )
    stats = {row[0]: row[1] for row in result.all()}
    stats["total"] = sum(stats.values())
    return stats


async def get_completed_dirs(
    session: AsyncSession, camera: str | None = None,
) -> set[str]:
    query = select(ScannedDirectory.dir_path).where(
        ScannedDirectory.completed.is_(True),
    )
    if camera:
        query = query.where(ScannedDirectory.camera == camera)
    result = await session.execute(query)
    return {row[0] for row in result.all()}


async def upsert_scanned_dir(
    session: AsyncSession,
    dir_path: str,
    camera: str,
    file_count: int,
    completed: bool,
) -> None:
    result = await session.execute(
        select(ScannedDirectory).where(
            ScannedDirectory.dir_path == dir_path,
            ScannedDirectory.camera == camera,
        )
    )
    existing = result.scalar_one_or_none()
    if existing:
        existing.file_count = file_count
        existing.completed = completed
        existing.scanned_at = datetime.now(timezone.utc)
    else:
        session.add(ScannedDirectory(
            dir_path=dir_path,
            camera=camera,
            file_count=file_count,
            completed=completed,
        ))


async def count_processed_in_dir(
    session: AsyncSession, source_dir: str,
) -> int:
    """Return the completion count, or zero while any records are unfinished."""
    result = await session.execute(
        select(
            func.count(PhotoRecord.id),
            func.count(PhotoRecord.id).filter(PhotoRecord.status.in_(("error", "pending"))),
        ).where(PhotoRecord.source_dir == source_dir)
    )
    total, unfinished = result.one()
    # Historical rejected/deleted records may outnumber files still on disk.
    # Never let those records hide a remaining failed analysis.
    return 0 if unfinished else total
