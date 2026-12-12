"""Celery task integration tests with a frozen clock.

Pins the contract on the scheduled quota reset: `reset_api_key_quotas`
zeroes `usage_this_month` so monthly rate limits don't lock keys forever.
The task is wired to Celery beat, but without these tests no run-level
safety net catches a regression that breaks the side-effect.
"""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from fitscan.infrastructure.result_store import APIKeyRecord, engine
from fitscan.tasks import reset_api_key_quotas


@pytest.fixture(autouse=True)
def _wipe_tables():
    """Each test starts from a clean api_keys slate so fixtures don't
    pollute across runs."""
    with Session(engine) as session:
        session.query(APIKeyRecord).delete()
        session.commit()
    yield
    with Session(engine) as session:
        session.query(APIKeyRecord).delete()
        session.commit()


class TestResetApiKeyQuotas:
    def _seed_key(
        self,
        session: Session,
        key_hash: str,
        usage: int,
        is_active: bool = True,
    ) -> None:
        session.add(
            APIKeyRecord(
                key_hash=key_hash,
                owner_name="Test",
                owner_email="t@example.com",
                tier="free",
                monthly_limit=50,
                usage_this_month=usage,
                is_active=is_active,
            )
        )

    def test_zeroes_every_keys_usage_counter(self):
        with Session(engine) as session:
            self._seed_key(session, "hash-a", usage=37)
            self._seed_key(session, "hash-b", usage=12)
            self._seed_key(session, "hash-c", usage=0)  # already zero
            session.commit()

        # Only the rows with usage > 0 are touched (the WHERE clause
        # in the task), so the count should be 2.
        updated = reset_api_key_quotas.run()
        assert updated == 2

        with Session(engine) as session:
            counts = {
                r.key_hash: r.usage_this_month
                for r in session.query(APIKeyRecord).all()
            }
            assert counts == {"hash-a": 0, "hash-b": 0, "hash-c": 0}

    def test_resets_inactive_keys_too(self):
        # An inactive key that previously hit its cap should still get
        # its counter zeroed - re-activation shouldn't carry stale usage.
        with Session(engine) as session:
            self._seed_key(session, "hash-locked", usage=50, is_active=False)
            session.commit()

        updated = reset_api_key_quotas.run()
        assert updated == 1

        with Session(engine) as session:
            row = (
                session.query(APIKeyRecord)
                .filter(APIKeyRecord.key_hash == "hash-locked")
                .one()
            )
            assert row.usage_this_month == 0
            # is_active stays as set by the operator - the reset task
            # doesn't re-enable keys, only zeroes usage.
            assert row.is_active is False

    def test_returns_zero_when_no_keys_have_usage(self):
        with Session(engine) as session:
            self._seed_key(session, "hash-fresh", usage=0)
            session.commit()

        updated = reset_api_key_quotas.run()
        assert updated == 0
