import time
from pathlib import Path

import huggingface_hub

import hikari.model_store as ms
from hikari.profiles import PROFILES, ROOT, ModelProfile


def test_catalog_covers_profiles_and_qwen4_shares_engram():
    assert set(PROFILES) == set(ms.CATALOG)
    for name, entry in ms.CATALOG.items():
        p = PROFILES[name]
        dests = {(ms.MODELS_DIR / f.dest).resolve() for f in entry.files}
        assert p.gguf.resolve() in dests, name
    for name in (
        "qwen4-35b-a3b-131k",
        "qwen4-35b-a3b-q4-xl",
        "qwen4-35b-a3b-q2-xl",
        "qwen4-35b-a3b-iq2-xxs",
    ):
        p = PROFILES[name]
        expected = str(ROOT / "models" / ms.SHARED_QWEN4_ENGRAM)
        assert expected in p.extra
        assert any(f.dest == ms.SHARED_QWEN4_ENGRAM for f in ms.CATALOG[name].files)
        assert p.mmproj == ROOT / "models" / ms.SHARED_QWEN4_MMPROJ
        assert any(f.dest == ms.SHARED_QWEN4_MMPROJ for f in ms.CATALOG[name].files)


def test_profiles_consolidated():
    assert "ornith-15-9b-163k" not in PROFILES
    assert PROFILES["ornith-15-9b"].ctx == 163840
    assert PROFILES["qwen4-35b-a3b-131k"].hidden
    assert PROFILES["qwen4-35b-a3b-iq2-xxs"].hidden
    assert "qwen4-35b-a3b-iq2-xxs-loop-vision-150k" not in PROFILES
    assert "qwen4-35b-a3b-iq1s-loop-vision-150k" not in PROFILES
    for name in ("qwen4-35b-a3b-iq2-xxs-loop-vision", "qwen4-35b-a3b-iq1s-loop-vision"):
        p = PROFILES[name]
        assert p.mmproj is not None
        assert p.extra_long and p.long_ctx_threshold == 65536


def test_iq1_loop2_and_vision_cache_settings():
    def arg(extra, flag):
        return extra[extra.index(flag) + 1]

    iq1_text = PROFILES["qwen4-35b-a3b-iq1s-loop"]
    iq1_vision = PROFILES["qwen4-35b-a3b-iq1s-loop-vision"]
    iq2_vision = PROFILES["qwen4-35b-a3b-iq2-xxs-loop-vision"]

    assert arg(iq1_text.extra, "--loop") == "2"
    assert arg(iq1_text.extra, "--moe-cache-mib") == "3584"
    assert arg(iq1_vision.extra, "--loop") == "2"
    assert arg(iq1_vision.extra_long, "--loop") == "2"
    assert arg(iq1_vision.extra_long, "--moe-cache-mib") == "4096"
    assert "--no-mmproj-offload" in iq1_vision.extra_long
    assert "GGML_CUDA_KV_RESIDENT_GATHER=1" in iq1_vision.env
    # IQ2 stays on loop3 / cache3584.
    assert arg(iq2_vision.extra_long, "--loop") == "3"
    assert arg(iq2_vision.extra_long, "--moe-cache-mib") == "3584"


def test_download_and_delete_roundtrip(tmp_path, monkeypatch):
    models = tmp_path / "models"
    gguf = models / "test-model" / "tiny.bin"
    monkeypatch.setattr(ms, "_models_dir_override", models)
    monkeypatch.setattr(ms, "_JOB", None)
    PROFILES["test-model"] = ModelProfile(name="test-model", gguf=gguf, ctx=4096)
    ms.CATALOG["test-model"] = ms.CatalogEntry(
        "fake/repo", (ms.RemoteFile("repo/tiny.bin", "test-model/tiny.bin", 5),)
    )

    def fake_download(repo_id, filename, local_dir, **kwargs):
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"hello")
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    try:
        assert not ms.is_profile_available("test-model")
        assert ms.missing_bytes("test-model") == 5
        res = ms.start_download("test-model")
        assert res["ok"]
        for _ in range(100):
            snap = ms.download_snapshot()
            if snap and snap["status"] != "downloading":
                break
            time.sleep(0.02)
        snap = ms.download_snapshot()
        assert snap and snap["status"] == "done", snap
        assert gguf.read_bytes() == b"hello"
        assert ms.is_profile_available("test-model")
        assert not (models / "_downloads").exists()

        deleted = ms.delete_model("test-model")
        assert deleted["ok"] and deleted["freed_bytes"] == 5
        assert not gguf.exists()
        assert not ms.delete_model("test-model")["ok"]
    finally:
        PROFILES.pop("test-model", None)
        ms.CATALOG.pop("test-model", None)
        ms._JOB = None


def test_delete_refuses_file_outside_models_dir(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    monkeypatch.setattr(ms, "_models_dir_override", models)
    PROFILES["outside-test"] = ModelProfile(name="outside-test", gguf=outside, ctx=4096)
    try:
        res = ms.delete_model("outside-test")
        assert not res["ok"]
        assert outside.exists()
    finally:
        PROFILES.pop("outside-test", None)
