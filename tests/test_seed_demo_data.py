from types import SimpleNamespace

from scripts import seed_demo_data
from src.services.access_control import AccessStore


def test_seed_demo_users_creates_fixed_demo_and_env_admin(tmp_path, monkeypatch):
    monkeypatch.setattr(seed_demo_data, "get_settings", lambda: SimpleNamespace(search_data_root=tmp_path))
    monkeypatch.setenv("ADMIN_EMAIL", "Admin@Example.test")

    seed_demo_data.seed_demo_users("admin-password-123")
    store = AccessStore(tmp_path)

    demo, _, _ = store.login("demo@camsearch.vn", "Demo@2026", "staff")
    admin, _, _ = store.login("admin@example.test", "admin-password-123", "admin")
    assert demo["role"] == "staff"
    assert admin["role"] == "admin"


def test_seed_demo_users_is_idempotent_and_resets_password(tmp_path, monkeypatch):
    monkeypatch.setattr(seed_demo_data, "get_settings", lambda: SimpleNamespace(search_data_root=tmp_path))
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.test")

    seed_demo_data.seed_demo_users("first-admin-password")
    seed_demo_data.seed_demo_users("second-admin-password")

    store = AccessStore(tmp_path)
    store.login("admin@example.test", "second-admin-password", "admin")
