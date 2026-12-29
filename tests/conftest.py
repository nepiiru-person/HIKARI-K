from __future__ import annotations

import pytest

import hikari.tuning as tuning


@pytest.fixture(autouse=True)
def _isolate_tuning_json(tmp_path, monkeypatch):
    """Keep the local machine's tuning.json from affecting tests."""
    monkeypatch.setenv("HIKARI_TUNING_JSON", str(tmp_path / "tuning.json"))
    tuning.clear_hardware_cache()
    yield
    tuning.clear_hardware_cache()
