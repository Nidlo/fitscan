"""The service must refuse to start in production with auth switched off."""

import pytest

from fitscan.api.dependencies import assert_production_auth_config
from fitscan.config import get_settings


@pytest.fixture
def production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("FITSCAN_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("FITSCAN_ALLOW_UNAUTHED_LOCALHOST", "false")
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_production_with_auth_on_starts(production):
    assert_production_auth_config()


def test_production_without_tenant_auth_refuses_to_start(production):
    production.setenv("FITSCAN_REQUIRE_API_KEY", "false")
    with pytest.raises(RuntimeError, match="FITSCAN_REQUIRE_API_KEY"):
        assert_production_auth_config()


def test_production_with_localhost_admin_bypass_refuses_to_start(production):
    production.setenv("FITSCAN_ALLOW_UNAUTHED_LOCALHOST", "true")
    with pytest.raises(RuntimeError, match="FITSCAN_ALLOW_UNAUTHED_LOCALHOST"):
        assert_production_auth_config()


def test_test_env_may_switch_auth_off(monkeypatch):
    monkeypatch.setenv("FITSCAN_REQUIRE_API_KEY", "false")
    monkeypatch.setenv("FITSCAN_ALLOW_UNAUTHED_LOCALHOST", "true")
    get_settings.cache_clear()
    try:
        assert_production_auth_config()
    finally:
        get_settings.cache_clear()


def test_plain_postgres_urls_use_the_installed_psycopg2_driver():
    from fitscan.infrastructure.result_store import sqlalchemy_url

    assert (
        sqlalchemy_url("postgresql://u:p@h:5432/db")
        == "postgresql+psycopg2://u:p@h:5432/db"
    )
    assert sqlalchemy_url("postgres://u:p@h/db") == "postgresql+psycopg2://u:p@h/db"
    assert sqlalchemy_url("postgresql+psycopg2://h/db") == "postgresql+psycopg2://h/db"
    assert sqlalchemy_url("sqlite:///./x.db") == "sqlite:///./x.db"
