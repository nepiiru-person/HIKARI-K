import json

import pytest

import hikari.tuning as tuning

KEY = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072"
TARGET = {
    "model_id": "qwen4-35b-a3b",
    "quant": "IQ2_XXS",
    "loop": 1,
    "vision": True,
    "ctx": 131072,
    "kind": "qwen4",
}
HW_A = {"fingerprint": "hw-A", "os": "Windows", "machine": "AMD64",
        "cpu": "Test CPU", "cpu_threads": 8, "ram_total_gb": 16.0,
        "gpus": [
            {"index": 0, "name": "RTX 2080 SUPER", "vram_total_mib": 8192,
             "vram_free_mib": 7000, "pci_bus_id": "0000:01:00.0"},
            {"index": 1, "name": "GTX 1650", "vram_total_mib": 4096,
             "vram_free_mib": 3500, "pci_bus_id": "0000:02:00.0"},
        ]}
HW_B = dict(HW_A, fingerprint="hw-B")
ART_1 = {"fingerprint": "art-1", "files": {}}
ART_2 = {"fingerprint": "art-2", "files": {}}
METRICS_60 = {"decode_tok_s_avg": 60.0, "decode_tok_s_min": 55.0,
              "decode_tok_s_max": 65.0, "passes": 2}
METRICS_62 = {"decode_tok_s_avg": 62.0, "decode_tok_s_min": 58.0,
              "decode_tok_s_max": 66.0, "passes": 2}
METRICS_60_LOWMIN = {"decode_tok_s_avg": 60.0, "decode_tok_s_min": 52.0}
GOOD_CFG = {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8,
            "device": "CUDA0,CUDA1", "mmproj_device": "CUDA1",
            "layer_major": True, "kv_resident": 8192,
            "env": {"FOO": "1"},
            "trim": {"mode": "after_load", "above_mb": 7500.0},
            "warmup": {"enabled": True, "max_tokens": 64}}


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------
def test_tuning_path_env_and_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("HIKARI_TUNING_JSON", str(tmp_path / "env.json"))
    assert tuning.tuning_path() == tmp_path / "env.json"
    assert tuning.tuning_path(tmp_path / "x.json") == tmp_path / "x.json"
    rel = tuning.tuning_path("relative.json")
    assert rel == tuning.ROOT / "relative.json"
    monkeypatch.delenv("HIKARI_TUNING_JSON", raising=False)
    assert tuning.tuning_path() == tuning.DEFAULT_TUNING_PATH


def test_load_store_missing_and_invalid(tmp_path):
    path = tmp_path / "tuning.json"
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert store == {"version": 1, "profiles": {}}
    assert warnings == []

    path.write_text("{not json", encoding="utf-8")
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert store == {"version": 1, "profiles": {}}
    assert any("failed to read tuning.json" in w for w in warnings)

    path.write_text("[1, 2, 3]", encoding="utf-8")
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert store["profiles"] == {}
    assert any("not a JSON object" in w for w in warnings)

    path.write_text(json.dumps({"version": 2, "profiles": {
        "k1": {"manual": {"config": {"batch": 1}}, "auto": "bad"},
        "k2": "nope",
    }}), encoding="utf-8")
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert store["version"] == 2
    assert "k1" in store["profiles"] and "auto" not in store["profiles"]["k1"]
    assert "k2" not in store["profiles"]
    assert any("ignoring invalid 'auto' section in k1" in w for w in warnings)
    assert any("ignoring invalid tuning profile 'k2'" in w for w in warnings)


def test_load_store_recovers_from_bak(tmp_path):
    path = tmp_path / "tuning.json"
    bak = tmp_path / "tuning.json.bak"
    path.write_text("broken", encoding="utf-8")
    bak.write_text(json.dumps({
        "version": 1,
        "profiles": {KEY: {"manual": {"config": GOOD_CFG}}},
    }), encoding="utf-8")
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert KEY in store["profiles"]
    assert any("recovered tuning.json from tuning.json.bak" in w for w in warnings)

    bak.write_text("also broken", encoding="utf-8")
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert store["profiles"] == {}
    assert any("failed to read tuning.json.bak" in w for w in warnings)


def test_save_store_is_atomic_and_creates_bak(tmp_path):
    path = tmp_path / "tuning.json"
    tuning.save_store({"profiles": {KEY: {"manual": {"config": {"batch": 1}}}}}, path)
    assert not (path.with_name("tuning.json.bak")).exists()
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "version": 1,
        "profiles": {KEY: {"manual": {"config": {"batch": 1}}}},
    }
    tuning.save_store({"profiles": {KEY: {"manual": {"config": {"batch": 2}}}}}, path)
    bak = path.with_name("tuning.json.bak")
    assert bak.exists()
    assert json.loads(bak.read_text(encoding="utf-8"))["profiles"][KEY]["manual"]["config"]["batch"] == 1
    assert json.loads(path.read_text(encoding="utf-8"))["profiles"][KEY]["manual"]["config"]["batch"] == 2
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------
def test_make_parse_and_target_from_key():
    key = tuning.make_key("qwen4-35b-a3b", "IQ2_XXS", 1, True, 131072)
    assert key == KEY
    parsed = tuning.parse_key(key)
    assert parsed == {"model_id": "qwen4-35b-a3b", "quant": "IQ2_XXS",
                      "loop": 1, "vision": True, "ctx": 131072}
    assert tuning.make_key("m", "", None, False, 8192) == "m|default|loop1|vision-off|ctx8192"
    target = tuning.target_from_key(key)
    assert target["key"] == KEY and target["kind"] == "qwen4" and target["title"] == "qwen4-35b-a3b"
    assert tuning.target_from_key(key, kind="standard", title="T")["title"] == "T"
    for bad in ("", "a|b|c", "a|b|loopx|vision-on|ctx1",
                "a|b|loop1|vision-on|ctxx", "a|b|loop1|nope|ctx1"):
        assert tuning.parse_key(bad) is None
        assert tuning.target_from_key(bad) is None


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def test_validate_config_accepts_good_and_reports_errors():
    assert tuning.validate_config(GOOD_CFG) == []
    assert tuning.validate_config({"batch": 512, "ubatch": 128, "threads": 4}, "standard") == []
    assert tuning.validate_config({}) == []
    assert tuning.validate_config("x") == ["config must be an object"]

    errs = tuning.validate_config({
        "batch": True, "ubatch": 0, "threads": 999,
        "cache_mib": -1, "kv_resident": "big", "device": "GPU0",
        "mmproj_device": "CUDA", "layer_major": "yes",
        "env": {"A": {"nested": 1}}, "trim": {
            "mode": "sometimes", "above_mb": -5, "emergency_interval_s": 0,
            "emergency_cooldown_s": True,
        },
        "warmup": {"enabled": "yes", "max_tokens": 0},
        "extra_args": "nope",
    })
    joined = "\n".join(errs)
    assert "batch must be an integer" in joined
    assert "ubatch must be 1..131072" in joined
    assert "threads must be 1..512" in joined
    assert "cache_mib must be an integer 0..131072" in joined
    assert "kv_resident must be an integer 0..1048576" in joined
    assert "device must look like CUDA0 or CUDA0,CUDA1" in joined
    assert "mmproj_device must be CPU, CUDA0.., or empty" in joined
    assert "layer_major must be boolean" in joined
    assert "env keys/values must be strings" in joined
    assert "trim.mode must be off, continuous, or after_load" in joined
    assert "trim.above_mb must be a number >= 0.0" in joined
    assert "trim.emergency_interval_s must be a number >= 0.05" in joined
    assert "trim.emergency_cooldown_s must be a number >= 0.0" in joined
    assert "warmup.enabled must be boolean" in joined
    assert "warmup.max_tokens must be 1..4096" in joined
    assert "extra_args must be an array of strings" in joined

    assert "ubatch must be <= batch" in "\n".join(
        tuning.validate_config({"batch": 128, "ubatch": 256}))
    assert tuning.validate_config({"batch": 1.5}) == ["batch must be an integer"]
    # Qwen4-only knobs are ignored for standard models
    assert tuning.validate_config({"cache_mib": "x", "device": "GPU"}, "standard") == []
    assert tuning.validate_config({"env": {"A": 1}}) == []  # scalar values stringified
    assert tuning.validate_config({"device": "CUDA0,CUDA1"}) == []
    assert tuning.validate_config({"mmproj_device": "CPU"}) == []
    assert tuning.validate_config({"trim": {"mode": "after_load", "above_mb": 7500}}) == []
    assert tuning.validate_config({"warmup": {"enabled": True, "max_tokens": 64}}) == []


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------
def test_hardware_fingerprint_is_stable_order_independent_and_sensitive():
    fp1 = tuning.hardware_fingerprint(HW_A)
    assert len(fp1) == 24 and fp1 == tuning.hardware_fingerprint(HW_A)
    reordered = dict(HW_A, gpus=list(reversed(HW_A["gpus"])))
    assert tuning.hardware_fingerprint(reordered) == fp1
    assert tuning.hardware_fingerprint(dict(HW_A, ram_total_gb=32.0)) != fp1
    changed_gpu = dict(HW_A, gpus=[
        dict(HW_A["gpus"][0], vram_total_mib=16384),
        HW_A["gpus"][1],
    ])
    assert tuning.hardware_fingerprint(changed_gpu) != fp1
    assert tuning.hardware_fingerprint({"ram_total_gb": 0}) == tuning.hardware_fingerprint({})


def test_artifact_fingerprint_manifest_and_size_sensitivity(tmp_path):
    a = tmp_path / "a.gguf"
    b = tmp_path / "b.gguf"
    a.write_bytes(b"1234")
    b.write_bytes(b"xy")
    manifest = tuning.artifact_manifest({"model": a, "server": b, "skip": None})
    assert manifest["fingerprint"] == tuning.artifact_fingerprint({"server": b, "model": a})
    assert manifest["files"]["model"] == {"path": str(a), "size": 4}
    assert "skip" not in manifest["files"]
    a.write_bytes(b"12345")
    assert tuning.artifact_fingerprint({"model": a, "server": b}) != manifest["fingerprint"]
    missing = tmp_path / "missing.bin"
    m2 = tuning.artifact_manifest({"model": missing})
    assert m2["files"]["model"]["size"] is None
    fp_missing = tuning.artifact_fingerprint({"model": missing})
    assert fp_missing == tuning.artifact_fingerprint({"model": tmp_path / "sub" / "missing.bin"})
    assert fp_missing != manifest["fingerprint"]
    assert tuning.artifact_fingerprint({}) != fp_missing


def test_detect_hardware_uses_cache_and_clear(monkeypatch):
    calls = {"n": 0}

    def fake_smi():
        calls["n"] += 1
        return [{"index": 0, "name": "GPU", "vram_total_mib": 4096}]

    monkeypatch.setattr(tuning, "_run_nvidia_smi", fake_smi)
    hw1 = tuning.detect_hardware(force=True)
    hw2 = tuning.detect_hardware()
    assert calls["n"] == 1
    assert hw1["fingerprint"] == hw2["fingerprint"]
    assert hw1["gpus"][0]["name"] == "GPU"
    assert "cpu_threads" in hw1 and "ram_total_gb" in hw1
    tuning.clear_hardware_cache()
    tuning.detect_hardware()
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# resolution precedence
# ---------------------------------------------------------------------------
def test_resolve_baseline_when_no_profile(tmp_path):
    res = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, path=tmp_path / "tuning.json")
    assert res["source"] == "baseline"
    assert res["config"] is None
    assert res["metrics"] is None
    assert res["auto"] is None and res["manual"] is None
    assert not res["auto_ok"] and not res["manual_ok"]
    assert res["hardware_fingerprint"] == "hw-A"
    assert res["warnings"] == []


def test_resolve_manual_takes_precedence_and_warns_on_other_hardware(tmp_path):
    path = tmp_path / "tuning.json"
    tuning.save_manual_profile(KEY, TARGET, GOOD_CFG, hardware=HW_A, path=path)
    tuning.save_auto_profile(KEY, TARGET, {"batch": 1024}, METRICS_62, HW_A, ART_1, path=path)

    res = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, artifact="art-1", path=path)
    assert res["source"] == "manual"
    assert res["config"] == GOOD_CFG
    assert res["manual_ok"] and res["manual_hardware_match"] is True
    assert res["auto_ok"] is True
    assert res["warnings"] == []

    res_b = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_B, artifact="art-1", path=path)
    assert res_b["source"] == "manual"
    assert res_b["config"] == GOOD_CFG
    assert res_b["manual_hardware_match"] is False
    assert any("manual profile was created on different hardware; applying anyway" in w
               for w in res_b["warnings"])


def test_resolve_auto_requires_matching_hardware_and_artifacts(tmp_path):
    path = tmp_path / "tuning.json"
    tuning.save_auto_profile(KEY, TARGET, GOOD_CFG, METRICS_60, HW_A, ART_1, path=path)

    ok = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, artifact="art-1", path=path)
    assert ok["source"] == "auto"
    assert ok["config"] == GOOD_CFG
    assert ok["metrics"] == METRICS_60
    assert ok["auto_ok"] is True and ok["warnings"] == []

    wrong_hw = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_B, artifact="art-1", path=path)
    assert wrong_hw["source"] == "baseline"
    assert wrong_hw["auto_ok"] is False
    assert any("different hardware" in w for w in wrong_hw["warnings"])

    wrong_art = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, artifact="art-2", path=path)
    assert wrong_art["source"] == "baseline"
    assert any("different model/engine files" in w for w in wrong_art["warnings"])

    # Auto profiles without a stored fingerprint are treated as matching.
    store = tuning.load_store(path)
    store["profiles"][KEY]["auto"] = {"config": GOOD_CFG, "metrics": METRICS_60}
    tuning.save_store(store, path)
    unfp = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, artifact="whatever", path=path)
    assert unfp["source"] == "auto"


def test_resolve_invalid_manual_falls_through_to_auto_or_baseline(tmp_path):
    path = tmp_path / "tuning.json"
    bad_manual = {"manual": {"config": {"batch": "not-an-int"}}}
    tuning.save_store({"profiles": {KEY: {**bad_manual}}}, path)
    res = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, path=path)
    assert res["source"] == "baseline"
    assert res["manual_ok"] is False
    assert res["manual_errors"] == ["batch must be an integer"]
    assert any("manual profile config is invalid" in w for w in res["warnings"])

    tuning.save_auto_profile(KEY, TARGET, GOOD_CFG, METRICS_60, HW_A, ART_1, path=path)
    store = tuning.load_store(path)
    store["profiles"][KEY]["manual"] = {"config": {"batch": "not-an-int"}}
    tuning.save_store(store, path)
    res2 = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, artifact="art-1", path=path)
    assert res2["source"] == "auto"
    assert res2["manual_ok"] is False and res2["auto_ok"] is True

    # invalid auto also falls back to baseline with warning
    store["profiles"][KEY]["auto"] = {"config": {"batch": 0}}
    store["profiles"][KEY].pop("manual")
    tuning.save_store(store, path)
    res3 = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, artifact="art-1", path=path)
    assert res3["source"] == "baseline"
    assert res3["auto_ok"] is False
    assert any("auto profile config is invalid" in w for w in res3["warnings"])


def test_resolve_reports_store_load_warnings(tmp_path):
    path = tmp_path / "tuning.json"
    path.write_text("broken", encoding="utf-8")
    res = tuning.resolve_active_profile(KEY, "qwen4", hardware=HW_A, path=path)
    assert res["source"] == "baseline"
    assert any("failed to read tuning.json" in w for w in res["warnings"])


def test_resolve_without_explicit_hardware_uses_detect_hardware(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "detect_hardware", lambda force=False: dict(HW_A))
    path = tmp_path / "tuning.json"
    tuning.save_auto_profile(KEY, TARGET, GOOD_CFG, METRICS_60, HW_A, ART_1, path=path)
    res = tuning.resolve_active_profile(KEY, "qwen4", artifact="art-1", path=path)
    assert res["source"] == "auto"


# ---------------------------------------------------------------------------
# metrics / saving / reset
# ---------------------------------------------------------------------------
def test_metrics_better():
    assert tuning.metrics_better(METRICS_62, METRICS_60) is True
    assert tuning.metrics_better(METRICS_60, METRICS_62) is False
    assert tuning.metrics_better(METRICS_60, METRICS_60_LOWMIN) is True
    assert tuning.metrics_better(METRICS_60_LOWMIN, METRICS_60) is False
    assert tuning.metrics_better(METRICS_60, None) is True
    assert tuning.metrics_better(None, METRICS_60) is False
    assert tuning.metrics_better({"decode_tok_s_avg": "x"}, METRICS_60) is False
    assert tuning.metrics_better(METRICS_60, {"decode_tok_s_avg": "x"}) is True
    assert tuning.metrics_better({"decode_tok_s_avg": 60.0}, {"decode_tok_s_avg": 60.0}) is False


def test_save_auto_profile_regression_protection_and_manual_preservation(tmp_path):
    path = tmp_path / "tuning.json"
    tuning.save_manual_profile(KEY, TARGET, GOOD_CFG, metrics=METRICS_60, hardware=HW_A, path=path)

    assert tuning.save_auto_profile(KEY, TARGET, {"batch": 1024}, METRICS_60,
                                    HW_A, ART_1, path=path) is True
    store = tuning.load_store(path)
    entry = store["profiles"][KEY]
    assert entry["manual"]["config"] == GOOD_CFG
    assert entry["auto"]["metrics"] == METRICS_60
    assert entry["auto"]["hardware_fingerprint"] == "hw-A"
    assert entry["auto"]["artifact_fingerprint"] == "art-1"
    assert entry["target"]["kind"] == "qwen4"

    # Worse on same hardware/artifacts is refused and does not touch the file.
    before = path.read_text(encoding="utf-8")
    assert tuning.save_auto_profile(KEY, TARGET, {"batch": 512}, METRICS_60_LOWMIN,
                                    HW_A, ART_1, path=path) is False
    assert path.read_text(encoding="utf-8") == before

    # Equal performance is also not an improvement.
    assert tuning.save_auto_profile(KEY, TARGET, {"batch": 512}, METRICS_60,
                                    HW_A, ART_1, path=path) is False

    # Better performance replaces auto and keeps manual untouched.
    assert tuning.save_auto_profile(KEY, TARGET, {"batch": 2048}, METRICS_62,
                                    HW_A, ART_1, mode="full", path=path) is True
    entry = tuning.load_store(path)["profiles"][KEY]
    assert entry["auto"]["config"] == {"batch": 2048}
    assert entry["auto"]["mode"] == "full"
    assert entry["manual"]["config"] == GOOD_CFG

    # Different hardware/artifacts skips regression protection.
    assert tuning.save_auto_profile(KEY, TARGET, {"batch": 4096}, METRICS_60,
                                    HW_B, ART_1, path=path) is True
    assert tuning.load_store(path)["profiles"][KEY]["auto"]["hardware_fingerprint"] == "hw-B"
    assert tuning.save_auto_profile(KEY, TARGET, {"batch": 8192}, METRICS_60,
                                    HW_B, ART_2, path=path) is True
    assert tuning.load_store(path)["profiles"][KEY]["auto"]["artifact_fingerprint"] == "art-2"

    # force overwrites even a worse result on matching hardware/artifacts.
    tuning.save_auto_profile(KEY, TARGET, {"batch": 1024}, METRICS_60,
                             HW_B, ART_2, path=path)
    assert tuning.save_auto_profile(KEY, TARGET, {"batch": 512}, METRICS_60_LOWMIN,
                                    HW_B, ART_2, force=True, path=path) is True
    assert tuning.load_store(path)["profiles"][KEY]["auto"]["config"] == {"batch": 512}


def test_save_auto_profile_rejects_invalid_config(tmp_path):
    with pytest.raises(ValueError, match="invalid tuning config"):
        tuning.save_auto_profile(KEY, TARGET, {"batch": 0}, METRICS_60, HW_A, ART_1,
                                 path=tmp_path / "tuning.json")
    assert not (tmp_path / "tuning.json").exists()


def test_save_manual_profile_rejects_invalid_and_preserves_auto(tmp_path):
    path = tmp_path / "tuning.json"
    with pytest.raises(ValueError, match="invalid tuning config"):
        tuning.save_manual_profile(KEY, TARGET, {"batch": -1}, path=path)
    tuning.save_auto_profile(KEY, TARGET, {"batch": 1024}, METRICS_60, HW_A, ART_1, path=path)
    tuning.save_manual_profile(KEY, TARGET, GOOD_CFG, hardware=HW_B, path=path)
    entry = tuning.load_store(path)["profiles"][KEY]
    assert entry["manual"]["config"] == GOOD_CFG
    assert entry["manual"]["metrics"] is None
    assert entry["manual"]["hardware_fingerprint"] == "hw-B"
    assert entry["auto"]["config"] == {"batch": 1024}
    # Default hardware path uses detect_hardware when not provided
    tuning.save_manual_profile(KEY, TARGET, {"batch": 2048}, path=path)
    entry = tuning.load_store(path)["profiles"][KEY]
    assert entry["manual"]["hardware_fingerprint"]


def test_reset_profile_and_all_auto(tmp_path, monkeypatch):
    path = tmp_path / "tuning.json"
    monkeypatch.setenv("HIKARI_TUNING_JSON", str(path))
    tuning.save_manual_profile(KEY, TARGET, GOOD_CFG, hardware=HW_A)
    tuning.save_auto_profile(KEY, TARGET, {"batch": 1024}, METRICS_60, HW_A, ART_1)
    other = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144"
    tuning.save_auto_profile(other, {"kind": "standard"}, {"batch": 512}, METRICS_60, HW_A, ART_1)

    assert tuning.reset_profile("missing", which="manual") is False
    assert tuning.reset_profile(KEY, which="bogus") is False
    assert tuning.reset_profile(KEY, which="auto") is True
    entry = tuning.load_store()["profiles"][KEY]
    assert "auto" not in entry and "manual" in entry
    assert tuning.reset_profile(KEY, which="auto") is False

    assert tuning.reset_profile(KEY, which="manual") is True
    assert KEY not in tuning.load_store()["profiles"]

    assert tuning.reset_all_auto() == 1
    assert tuning.load_store()["profiles"] == {}
    assert tuning.reset_all_auto() == 0

    # reset all removes both sections of a profile
    tuning.save_manual_profile(KEY, TARGET, GOOD_CFG, hardware=HW_A)
    tuning.save_auto_profile(KEY, TARGET, {"batch": 1024}, METRICS_60, HW_A, ART_1)
    assert tuning.reset_profile(KEY, which="all") is True
    assert KEY not in tuning.load_store()["profiles"]


def test_list_entries_with_status_filters_and_metadata(tmp_path):
    path = tmp_path / "tuning.json"
    tuning.save_manual_profile(KEY, TARGET, GOOD_CFG, hardware=HW_A, path=path)
    other = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144"
    tuning.save_auto_profile(other, {"kind": "standard"}, {"batch": 512}, METRICS_60, HW_A, ART_1, path=path)
    entries = tuning.list_entries_with_status(
        [KEY], kind_by_key={KEY: "qwen4", other: "standard"}, hardware=HW_A, path=path,
    )
    assert list(entries) == [KEY]
    info = entries[KEY]
    assert info["key"] == KEY
    assert info["target"]["model_id"] == "qwen4-35b-a3b"
    assert info["active_source"] == "manual"
    assert info["manual_ok"] is True and info["auto_ok"] is False
    assert info["warnings"] == []
    assert "manual_errors" in info
    all_entries = tuning.list_entries_with_status(hardware=HW_A, path=path)
    assert set(all_entries) == {KEY, other}
    # profile without target falls back to parse_key
    tuning.save_store({"profiles": {KEY: {"manual": {"config": GOOD_CFG}}}}, path)
    parsed_entry = tuning.list_entries_with_status([KEY], hardware=HW_A, path=path)[KEY]
    assert parsed_entry["target"]["loop"] == 1


# ---------------------------------------------------------------------------
# config helpers
# ---------------------------------------------------------------------------
def test_normalize_trim_warmup_merge_and_hash():
    assert tuning.normalize_trim(None) == {
        "mode": "off", "above_mb": 5000.0, "emergency_mb": 10000.0,
        "emergency_interval_s": 2.0, "emergency_cooldown_s": 30.0,
    }
    assert tuning.normalize_trim({"mode": "after_load", "above_mb": 7500})["above_mb"] == 7500
    assert tuning.normalize_warmup(None) == {"enabled": True, "max_tokens": 64}
    assert tuning.normalize_warmup({"enabled": False}) == {"enabled": False, "max_tokens": 64}

    merged = tuning.merge_config(
        {"batch": 4096, "env": {"A": "1", "B": "2"}, "trim": {"mode": "continuous", "above_mb": 5000}},
        {"ubatch": 1024, "env": {"B": "3", "C": "4"}, "trim": {"mode": "off"}},
    )
    assert merged == {
        "batch": 4096, "ubatch": 1024,
        "env": {"A": "1", "B": "3", "C": "4"},
        "trim": {"mode": "off", "above_mb": 5000},
    }
    base = {"env": {"A": "1"}}
    assert tuning.merge_config(base, None) == base and base == {"env": {"A": "1"}}
    assert tuning.merge_config(None, {"batch": 1}) == {"batch": 1}
    assert tuning.config_hash({"a": 1, "b": 2}) == tuning.config_hash({"b": 2, "a": 1})
    assert tuning.config_hash({"a": 1}) != tuning.config_hash({"a": 2})


# ---------------------------------------------------------------------------
# candidate generation
# ---------------------------------------------------------------------------
def _sig(cfg):
    return json.dumps(cfg, sort_keys=True)


def test_qwen4_candidates_quick_two_gpu_vision():
    baseline = {
        "cache_mib": 3584, "batch": 4096, "ubatch": 4096, "threads": 8,
        "device": "CUDA0", "mmproj_device": "CPU", "layer_major": False,
        "kv_resident": 8192,
        "env": {"LLAMA_QSA_COMPACT_INDEXER": "1", "GGML_CUDA_KV_RESIDENT_GATHER": "1"},
        "trim": {"mode": "after_load", "above_mb": 7500.0},
        "warmup": {"enabled": True, "max_tokens": 64},
    }
    cands = tuning.generate_candidates(TARGET, HW_A, baseline, "quick")
    assert 2 <= len(cands) <= 8
    assert cands[0] == baseline
    sigs = [_sig(c) for c in cands]
    assert len(sigs) == len(set(sigs))
    assert all(c["trim"] == baseline["trim"] and c["warmup"] == baseline["warmup"] for c in cands)

    guess = cands[1]
    # cache bounded by 8GB GPU: int(8192*0.75 - 1500) = 4644 -> highest ladder <= is 4608
    assert guess["cache_mib"] == 4608
    assert guess["ubatch"] == 2048
    assert guess["mmproj_device"] == "CUDA1"
    assert guess["device"] == "CUDA0,CUDA1"
    assert guess["layer_major"] is True
    assert guess["env"]["LLAMA_LM_HOST_FAST"] == "1"
    assert guess["env"]["GGML_CUDA_HC_PROMPT_FUSE"] == "1"
    assert guess["env"]["LLAMA_MOE_LAYER_MAJOR_SERVER"] == "1"
    assert guess["env"]["LLAMA_MOE_LAYER_MAJOR"] == "1"
    # mmproj placement exploration includes both CUDA1 and CPU somewhere
    placements = {c["mmproj_device"] for c in cands}
    assert "CUDA1" in placements and "CPU" in placements
    # cache alternatives below the max are present
    caches = {c["cache_mib"] for c in cands}
    assert caches <= {4608, 4096, 3584, 3072, 2816, 2048, 1536, 1024}
    assert len(caches) >= 2
    assert any(c.get("threads") != 8 for c in cands)


def test_qwen4_candidates_quick_caps_and_mmproj_variants():
    low_hw = {"cpu_threads": 8, "gpus": [
        {"index": 0, "name": "RTX 2080 SUPER", "vram_total_mib": 8192, "vram_free_mib": 7000},
        {"index": 1, "name": "GTX 1650", "vram_total_mib": 2048, "vram_free_mib": 1500},
    ]}
    base = {"cache_mib": 3584, "batch": 4096, "ubatch": 4096, "threads": 8,
            "device": "CUDA0", "mmproj_device": "CPU", "layer_major": False,
            "env": {}, "trim": {"mode": "off"}, "warmup": {"enabled": False}}
    cands = tuning.generate_candidates(TARGET, low_hw, base, "quick")
    # GPU1 has < 3072 MiB so CUDA1 must not be proposed; CPU remains
    opts = tuning._qwen4_mmproj_options(TARGET, low_hw, base)
    assert "CUDA1" not in opts and "CPU" in opts
    assert all(c["mmproj_device"] != "CUDA1" for c in cands)

    capped = tuning.generate_candidates(TARGET, HW_A, base, "quick", max_candidates=3)
    assert len(capped) == 3
    assert capped[0] == base

    # Text-only target never proposes GPU mmproj placement
    text_target = dict(TARGET, vision=False)
    text_base = dict(base, mmproj_device="")
    cands_text = tuning.generate_candidates(text_target, HW_A, text_base, "quick")
    assert tuning._qwen4_mmproj_options(text_target, HW_A, text_base) == [""]
    assert all(c["mmproj_device"] == "" for c in cands_text)
    assert all(c["device"] == "CUDA0" for c in cands_text)

    # Single big GPU vision -> CUDA0 placement is feasible
    big = {"cpu_threads": 16, "gpus": [
        {"index": 0, "name": "RTX 5090", "vram_total_mib": 32768, "vram_free_mib": 30000},
    ]}
    assert tuning._qwen4_mmproj_options(TARGET, big, base) == ["CUDA0", "CPU"]
    assert tuning._qwen4_mmproj_options(TARGET, {"gpus": []}, base) == ["CPU"]
    # Baseline placement is kept at the front when not otherwise offered
    base_cuda1 = dict(base, mmproj_device="CUDA1")
    assert tuning._qwen4_mmproj_options(TARGET, {"gpus": []}, base_cuda1)[0] == "CUDA1"

    # No GPUs: candidate generation still works and dedupes.
    no_gpu = tuning.generate_candidates(TARGET, {"cpu_threads": 4, "gpus": []}, base, "quick")
    assert no_gpu[0] == base
    assert len(no_gpu) == len({_sig(c) for c in no_gpu})
    assert all(c["cache_mib"] >= 512 for c in no_gpu)


def test_qwen4_candidates_full_sweeps_all_knobs_with_cap():
    base = {"cache_mib": 3584, "batch": 4096, "ubatch": 4096, "threads": 8,
            "device": "CUDA0", "mmproj_device": "CPU", "layer_major": False,
            "env": {"LLAMA_QSA_COMPACT_INDEXER": "1"},
            "trim": {"mode": "after_load"}, "warmup": {"enabled": True}}
    full = tuning.generate_candidates(TARGET, HW_A, base, "full")
    assert len(full) <= 36
    assert full[0] == base
    assert len(full) == len({_sig(c) for c in full})
    assert all(c["trim"] == base["trim"] and c["warmup"] == base["warmup"] for c in full)
    placements = {c["mmproj_device"] for c in full}
    assert {"CUDA1", "CPU"} <= placements
    assert {c["cache_mib"] for c in full} >= {4608, 4096, 3584, 3072, 1024}
    assert any(c["layer_major"] for c in full) and any(not c["layer_major"] for c in full)
    # batch/ubatch sweep included
    pairs = {(c["batch"], c["ubatch"]) for c in full}
    assert (2048, 1024) in pairs or (4096, 2048) in pairs
    assert all(c["ubatch"] <= c["batch"] for c in full)


def test_thread_and_cache_option_helpers():
    assert tuning._thread_options({"cpu_threads": 8}, 4) == [4, 8]
    assert tuning._thread_options({"cpu_threads": 8}, 8) == [8, 4]
    assert tuning._thread_options({"cpu_threads": 4}, 8) == [8, 2, 4]
    cache_opts = tuning._cache_options(HW_A, {"cache_mib": 4096})
    assert cache_opts == sorted(cache_opts, reverse=True)
    assert max(cache_opts) == 4608
    assert 4096 in cache_opts and 1024 in cache_opts
    # baseline cache outside ladder but feasible is retained
    assert 3000 in tuning._cache_options(HW_A, {"cache_mib": 3000})
    # tiny GPU caps the ladder
    tiny = {"gpus": [{"index": 0, "vram_total_mib": 2048, "vram_free_mib": 1800}]}
    # max_by_total = 1536-1500=36, free=1530 -> max 36 -> no ladder entries, keeps baseline
    assert tuning._cache_options(tiny, {"cache_mib": 512}) == [512]
    assert tuning._gpu_list({"gpus": [{"index": 1, "name": "B", "vram_total_mib": 100},
                                      {"index": 0, "name": "A", "total_mib": 200}]}) == [
        {"index": 0, "name": "A", "total": 200, "free": 0},
        {"index": 1, "name": "B", "total": 100, "free": 0},
    ]


def test_standard_candidates_quick_and_full():
    base = {"batch": 512, "ubatch": 128, "threads": 4}
    hw = {"cpu_threads": 8, "gpus": []}
    target = {"kind": "standard", "vision": False}
    quick = tuning.generate_candidates(target, hw, base, "quick")
    assert 2 <= len(quick) <= 8
    assert quick[0] == base
    assert len(quick) == len({_sig(c) for c in quick})
    for c in quick:
        assert set(c) == {"batch", "ubatch", "threads"}
        assert isinstance(c["batch"], int) and isinstance(c["ubatch"], int) and isinstance(c["threads"], int)
        assert 1 <= c["ubatch"] <= c["batch"]
    assert quick[1]["batch"] == 1024 and quick[1]["ubatch"] == 256 and quick[1]["threads"] == 8
    assert tuning.generate_candidates(target, hw, base, "quick", max_candidates=2) == quick[:2]

    full = tuning.generate_candidates(target, hw, base, "full")
    assert len(full) <= 28
    assert full[0] == base
    assert len(full) == len({_sig(c) for c in full})
    assert all(1 <= c["ubatch"] <= c["batch"] for c in full)
    assert any(c["threads"] == 8 for c in full)
    assert any(c["batch"] >= 2048 for c in full)


# ---------------------------------------------------------------------------
# named tunings
# ---------------------------------------------------------------------------
def test_named_tunings_store_roundtrip_and_normalization(tmp_path):
    path = tmp_path / "tuning.json"
    target = dict(TARGET, key=KEY, kind="qwen4", title="Custom Target")
    rec = tuning.save_named_tuning(
        "My Tune", target, GOOD_CFG, METRICS_60,
        mode="medium", job_id="job1", hardware={"fingerprint": "hw-leaf"}, path=path,
    )
    assert rec["name"] == "My Tune"
    assert rec["model_id"] == "qwen4-35b-a3b"
    assert rec["target"]["key"] == KEY
    assert rec["config"] == GOOD_CFG and rec["metrics"] == METRICS_60
    assert rec["mode"] == "medium" and rec["job_id"] == "job1"
    assert rec["hardware_fingerprint"] == "hw-leaf"
    assert rec["created_at"]
    assert tuning.list_named_tunings(path=path) == [rec]
    assert tuning.list_named_tunings("qwen4-35b-a3b", path=path) == [rec]
    assert tuning.list_named_tunings("other-model", path=path) == []
    assert tuning.get_named_tuning("qwen4-35b-a3b", "My Tune", path=path) == rec
    assert tuning.get_named_tuning("qwen4-35b-a3b", "missing", path=path) is None

    # Profiles and named tunings coexist.
    tuning.save_manual_profile(KEY, target, GOOD_CFG, hardware=HW_A, path=path)
    store = tuning.load_store(path)
    assert store["named_tunings"][0]["name"] == "My Tune"
    assert "manual" in store["profiles"][KEY]

    # Adding the same model+name replaces it; other names remain.
    tuning.save_named_tuning("Second", target, {"batch": 1}, {}, path=path)
    rec2 = tuning.save_named_tuning("My Tune", target, {"batch": 1024}, None, path=path)
    assert rec2["config"] == {"batch": 1024} and rec2["metrics"] == {}
    assert [i["name"] for i in tuning.list_named_tunings(path=path)] == ["Second", "My Tune"]

    # Validation errors.
    with pytest.raises(ValueError):
        tuning.save_named_tuning("", target, GOOD_CFG, path=path)
    with pytest.raises(ValueError):
        tuning.save_named_tuning("x" * 81, target, GOOD_CFG, path=path)
    with pytest.raises(ValueError):
        tuning.save_named_tuning("n", "bad", GOOD_CFG, path=path)
    with pytest.raises(ValueError):
        tuning.save_named_tuning("n", {"key": "bad-key"}, GOOD_CFG, path=path)
    with pytest.raises(ValueError):
        tuning.save_named_tuning("n", target, "bad", path=path)
    with pytest.raises(ValueError):
        tuning.save_named_tuning("n", dict(target, kind="weird"), GOOD_CFG, path=path)

    # Removal by model_id + name.
    assert tuning.remove_named_tuning("qwen4-35b-a3b", "Second", path=path) is True
    assert tuning.remove_named_tuning("qwen4-35b-a3b", "Second", path=path) is False
    assert tuning.remove_named_tuning("other", "My Tune", path=path) is False
    assert [i["name"] for i in tuning.list_named_tunings(path=path)] == ["My Tune"]
    assert tuning.remove_named_tuning("qwen4-35b-a3b", "My Tune", path=path) is True
    assert "named_tunings" not in tuning.load_store(path)
    assert "manual" in tuning.load_store(path)["profiles"][KEY]

    # Malformed / invalid named tuning entries are ignored with warnings.
    path.write_text(json.dumps({
        "version": 1,
        "profiles": {},
        "named_tunings": [
            {"name": "", "target": {"key": KEY}, "config": {}},
            {"name": "BadKey", "target": {"key": "bad-key"}, "config": {}},
            {"name": "BadCfg", "target": {"key": KEY}, "config": "bad"},
            {"name": "T", "target": {"key": KEY, "kind": "weird"}, "config": {"batch": 1}},
            {"name": "U", "target": {"key": KEY}, "config": {"batch": 2}},
        ],
    }), encoding="utf-8")
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert [i["name"] for i in store["named_tunings"]] == ["T", "U"]
    assert store["named_tunings"][0]["target"]["kind"] == "qwen4"
    assert any("invalid named tuning" in w for w in warnings)
    path.write_text(json.dumps({"profiles": {}, "named_tunings": "bad"}), encoding="utf-8")
    store, warnings = tuning.load_store(path, with_warnings=True)
    assert "named_tunings" not in store
    assert any("not a list or object" in w for w in warnings)
