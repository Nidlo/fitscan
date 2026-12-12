"""Persistence layer. SQLAlchemy models for API keys and measurement telemetry."""

from __future__ import annotations

import os
from datetime import datetime, timezone

from loguru import logger
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


def sqlalchemy_url(url: str) -> str:
    """Pin plain `postgresql://` URLs to psycopg2, the driver the project
    installs. SQLAlchemy 2.1 changed the default for `postgresql://` to
    psycopg 3, which is not installed, so an unpinned upgrade would crash the
    service at startup."""
    if url.startswith("postgresql://") or url.startswith("postgres://"):
        return "postgresql+psycopg2://" + url.split("://", 1)[1]
    return url


DATABASE_URL = sqlalchemy_url(os.getenv("DATABASE_URL", "sqlite:///./fitscan.db"))

_connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    _connect_args["check_same_thread"] = False

engine = create_engine(DATABASE_URL, connect_args=_connect_args)


class APIKeyRecord(Base):
    """SaaS API key record."""

    __tablename__ = "api_keys"

    id = Column(Integer, primary_key=True, autoincrement=True)
    key_hash = Column(String(64), nullable=False, unique=True)
    owner_name = Column(String(200), nullable=False)
    owner_email = Column(String(200), nullable=False)
    tier = Column(String(20), nullable=False, default="free")
    monthly_limit = Column(Integer, nullable=False, default=50)
    usage_this_month = Column(Integer, nullable=False, default=0)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_used_at = Column(DateTime, nullable=True)


class MeasurementRunRecord(Base):
    """One row per /measure call. Powers the Nidlo admin's Fitscan-usage
    report: measurements/day, p50/p95 latency, error rate. Stores neither
    the photo nor the measurements; this table is purely operational
    telemetry."""

    __tablename__ = "measurement_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    started_at = Column(DateTime, nullable=False, index=True)
    completed_at = Column(DateTime, nullable=False)
    latency_ms = Column(Integer, nullable=False)
    success = Column(Boolean, nullable=False, index=True)
    # Short token for the failure mode: "validation", "image", "pipeline",
    # "claude", "internal". Null when success=true. Operators bucket on
    # this to spot drift (e.g. claude failures spiking).
    error_kind = Column(String(32), nullable=True)


# Create tables on import (for SQLite dev mode + the unit-test sqlite path
# that doesn't go through alembic). Suppress with FITSCAN_AUTO_CREATE_TABLES=false
# when alembic is the source of truth (set by alembic/env.py and CI's
# integration env so migrations can autogenerate against an empty DB).
if os.getenv("FITSCAN_AUTO_CREATE_TABLES", "true").lower() != "false":
    Base.metadata.create_all(engine)


def record_measurement_run(
    started_at: datetime,
    completed_at: datetime,
    success: bool,
    error_kind: str | None = None,
) -> None:
    """Append-only telemetry write. Wrapped in try/except so a DB hiccup
    can never bring down the /measure response - the report is nice to
    have, the actual measurement is the product."""
    try:
        latency_ms = max(0, int((completed_at - started_at).total_seconds() * 1000))
        with Session(engine) as session:
            session.add(
                MeasurementRunRecord(
                    started_at=started_at,
                    completed_at=completed_at,
                    latency_ms=latency_ms,
                    success=success,
                    error_kind=error_kind,
                )
            )
            session.commit()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"record_measurement_run failed: {e}")
