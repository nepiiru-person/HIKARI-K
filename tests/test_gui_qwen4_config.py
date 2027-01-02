import json
from pathlib import Path

import pytest

import hikari.gui as gui
import hikari.tuning as tuning

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "backups" / "pre_tuning_20261229_qwen4_iq2_loop1_vision_ctx131072.json"
MANUAL_KEY = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072"
MANUAL_CONFIG = {
    "cache_mib": 4608,
    "batch": 4096,
    "ubatch": 2048,
    "threads": 8,
    "device": "CUDA0,CUDA1",
    "mmproj_device": "CUDA1",
    "layer_major": True,
    "kv_resident": 8192,
    "env": {
        "LLAMA_QSA_COMPACT_INDEXER": "1",
        "GGML_CUDA_KV_RESIDENT_GATHER": "1",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "LLAMA_LM_HOST_FAST": "1",
        "GGML_CUDA_HC_PROMPT_FUSE": "1",
        "LLAMA_MOE_LAYER_MAJOR_SERVER": "1",
        "LLAMA_MOE_LAYER_MAJOR": "1",
    },
    "trim": {
        "mode": "after_load",
        "above_mb": 7500.0,
        "emergency_mb": 10000.0,
        "emergency_interval_s": 2.0,
        "emergency_cooldown_s": 30.0,
    },
    "warmup": {"enabled": True, "max_tokens": 64},
}


def _after(args, flag):
    return args[args.index(flag) + 1]


def _seed_manual(monkeypatch, *, tail: str = "") -> None:
    hw = {"fingerprint": "test-hw"}
    monkeypatch.setattr(tuning, "detect_hardware", lambda force=False: dict(hw))
    target = tuning.parse_key(MANUAL_KEY)
    target.update({"key": MANUAL_KEY, "kind": "qwen4", "title": ""})
    tuning.save_manual_profile(MANUAL_KEY, target, MANUAL_CONFIG, hardware=hw)


def _normalized_snapshot_args(port: int = 8765) -> list[str]:
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    args = list(snap["server_args"])
    idx = args.index("--port")
    args[idx + 1] = str(port)
    return args


def test_qwen4_profiles_payload_exposes_one_configurable_entry():
    payload = gui.profiles_payload()
    names = [p["name"] for p in payload]
    assert not any(n.startswith("qwen4-35b-a3b-") for n in names)
    qwen4 = next(p for p in payload if p["name"] == gui.QWEN4_FAMILY_NAME)
    assert qwen4["configurable"] == "qwen4"
    assert qwen4["max_ctx"] == 163840
    assert [v["quant"] for v in qwen4["variants"]] == ["IQ2_XXS", "IQ1_S", "IQ4_XS"]
    assert all("profile" not in v for v in qwen4["variants"])
    assert [l["value"] for l in qwen4["loops"]] == [1, 2, 3]
    assert qwen4["default_variant"] == "IQ2_XXS"
    assert qwen4["default_loop"] == 3
    assert qwen4["default_vision"] is False


def test_qwen4_dynamic_args_and_env():
    # Empty tuning store: portable baseline for long vision (no PC-specific values).
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 163840, True, 1)
    assert cfg["tuning_source"] == "baseline"
    args = gui.qwen4_server_args(8766, cfg)
    assert _after(args, "--loop") == "1"
    assert "--loop-file" not in args
    assert _after(args, "--moe-cache-mib") == "3584"
    assert _after(args, "--batch-size") == "4096"
    assert _after(args, "--ubatch-size") == "4096"
    assert _after(args, "--kv-resident") == "8192"
    assert _after(args, "--threads") == "8"
    assert _after(args, "--device") == "CUDA0"
    assert "--split-mode" not in args
    assert "--main-gpu" not in args
    assert "--no-mmproj-offload" in args
    assert "--mmproj-offload" not in args
    assert "--mmproj-device" not in args
    assert _after(args, "--mtmd-batch-max-tokens") == "4096"
    assert "--mmproj" in args
    assert cfg["trim_mode"] == "continuous"
    assert cfg["trim_above_mb"] == 5000.0
    assert cfg["trim_after_load"] is False
    assert cfg["warmup"] is False
    assert cfg["layer_major"] is False
    assert gui.qwen4_warmup_specs(cfg) == []
    env = gui.qwen4_server_env(cfg)
    assert env == {
        "LLAMA_QSA_COMPACT_INDEXER": "1",
        "GGML_CUDA_KV_RESIDENT_GATHER": "1",
    }

    # IQ1 loop2 long vision baseline: cache4096, loop-file present.
    cfg = gui.resolve_qwen4_config("IQ1_S", 163840, True, 2)
    args = gui.qwen4_server_args(8766, cfg)
    assert _after(args, "--loop") == "2"
    assert "--loop-file" in args
    assert _after(args, "--moe-cache-mib") == "4096"
    assert _after(args, "--batch-size") == "4096"
    assert _after(args, "--ubatch-size") == "4096"
    assert _after(args, "--device") == "CUDA0"
    assert "--split-mode" not in args
    assert "--no-mmproj-offload" in args
    assert _after(args, "--mtmd-batch-max-tokens") == "4096"
    assert cfg["trim_above_mb"] == 5000.0
    assert cfg["trim_after_load"] is False
    assert cfg["warmup"] is False
    assert gui.qwen4_warmup_specs(cfg) == []
    env = gui.qwen4_server_env(cfg)
    assert "LLAMA_LM_HOST_FAST" not in env
    assert "GGML_CUDA_HC_PROMPT_FUSE" not in env
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "LLAMA_MOE_LAYER_MAJOR_SERVER" not in env

    # IQ1 loop3 long vision baseline uses generic cache3584.
    cfg = gui.resolve_qwen4_config("IQ1_S", 163840, True, 3)
    assert cfg["cache_mib"] == 3584

    # Short vision baseline: cache1792, threads4, no offload flags/mtmd long option.
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 32768, True, 2)
    args = gui.qwen4_server_args(8766, cfg)
    assert cfg["mode"] == "vision_short"
    assert _after(args, "--moe-cache-mib") == "1792"
    assert _after(args, "--threads") == "4"
    assert "--no-mmproj-offload" not in args
    assert "--mmproj-offload" not in args
    assert "--split-mode" not in args
    assert "--mmproj" in args
    assert "--mtmd-batch-max-tokens" not in args

    # Text-only baseline: no mmproj, cache3584.
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 163840, False, 3)
    args = gui.qwen4_server_args(8766, cfg)
    assert "--mmproj" not in args
    assert _after(args, "--moe-cache-mib") == "3584"
    assert cfg["mode"] == "text"

    with pytest.raises(ValueError, match="loop must be 1, 2, or 3"):
        gui.resolve_qwen4_config("IQ2_XXS", 163840, True, 4)


def test_qwen4_manual_profile_reproduces_pre_tuning_snapshot(monkeypatch):
    _seed_manual(monkeypatch)
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 131072, True, 1)
    assert cfg["tuning_source"] == "manual"
    assert cfg["tuning_key"] == MANUAL_KEY
    assert cfg["tuning_warnings"] == []
    assert cfg["cache_mib"] == 4608
    assert cfg["batch"] == 4096 and cfg["ubatch"] == 2048 and cfg["threads"] == 8
    assert cfg["device"] == "CUDA0,CUDA1"
    assert cfg["mmproj_device"] == "CUDA1"
    assert cfg["gpu1_mmproj"] is True
    assert cfg["layer_major"] is True
    assert cfg["kv_resident"] == 8192
    assert cfg["trim_above_mb"] == 7500.0
    assert cfg["trim_after_load"] is True
    assert cfg["trim_mode"] == "after_load"
    assert cfg["trim_emergency_mb"] == 10000.0
    assert cfg["trim_emergency_interval_s"] == 2.0
    assert cfg["trim_emergency_cooldown_s"] == 30.0
    assert cfg["warmup"] is True
    assert cfg["warmup_max_tokens"] == 64
    specs = gui.qwen4_warmup_specs(cfg)
    assert len(specs) == snap["warmup_prompt_count"] == 14
    args = gui.qwen4_server_args(8765, cfg)
    assert args == snap["server_args"]
    assert gui.qwen4_server_env(cfg) == snap["env"]


def test_qwen4_api_model_object_has_id_and_metadata(monkeypatch):
    obj = gui._model_object(gui.QWEN4_FAMILY_NAME, False)
    assert obj["id"] == "qwen4-35b-a3b"
    assert obj["object"] == "model"
    monkeypatch.setattr(gui.MANAGER, "ctx", 163840)
    monkeypatch.setattr(gui.MANAGER, "options", {
        "quant": "IQ2_XXS", "loop": 1, "vision": True,
    })
    loaded = gui._model_object(gui.QWEN4_FAMILY_NAME, True)
    assert loaded["id"] == "qwen4-35b-a3b"
    assert loaded["loaded"] is True
    assert loaded["context_length"] == 163840
    assert loaded["quantization"] == "IQ2_XXS"
    assert loaded["loop"] == 1 and loaded["vision"] is True
    assert "variant_profile" not in loaded


def test_qwen4_public_model_id_is_single_and_unified(monkeypatch):
    monkeypatch.setattr(gui, "_detect_loaded_name", lambda: "")
    monkeypatch.setattr(gui, "_model_is_available", lambda model: True)
    ids = [m["id"] for m in gui._models_payload()["data"]]
    assert ids.count(gui.QWEN4_FAMILY_NAME) == 1
    assert not any(i.startswith(gui.QWEN4_FAMILY_NAME + "-") for i in ids)

    monkeypatch.setattr(gui, "_detect_loaded_name", lambda: gui.QWEN4_FAMILY_NAME)
    monkeypatch.setattr(gui.MANAGER, "ctx", 163840)
    monkeypatch.setattr(gui.MANAGER, "options", {"quant": "IQ1_S", "loop": 2, "vision": True})
    data = gui._models_payload()["data"]
    qwen4 = next(m for m in data if m["id"] == gui.QWEN4_FAMILY_NAME)
    assert qwen4["loaded"] is True
    assert qwen4["quantization"] == "IQ1_S"
    assert not any(i["id"].startswith(gui.QWEN4_FAMILY_NAME + "-") for i in data)
    assert gui._matches_loaded("qwen4-35b-a3b-iq1s-loop-vision", gui.QWEN4_FAMILY_NAME)
    assert gui._matches_loaded(gui.QWEN4_FAMILY_NAME, "qwen4-35b-a3b-iq2-xxs-loop")
    assert not gui._matches_loaded("another-model", gui.QWEN4_FAMILY_NAME)


def test_qwen4_canonical_storage_profile_resolution():
    assert gui.resolve_storage_profile("qwen4-35b-a3b", "IQ2_XXS") == "qwen4-35b-a3b-iq2-xxs-loop-vision"
    assert gui.resolve_storage_profile("qwen4-35b-a3b", "IQ1_S") == "qwen4-35b-a3b-iq1s-loop-vision"
    assert gui.resolve_storage_profile("qwen4-35b-a3b", "IQ4_XS") == "qwen4-35b-a3b-iq4xs-loop-vision"
    assert gui.resolve_storage_profile("qwen35-4b", "IQ1_S") == "qwen35-4b"
    with pytest.raises(ValueError):
        gui.resolve_storage_profile("qwen4-35b-a3b", "NOPE")


def _patch_server_start(monkeypatch, tmp_path):
    captured = {}

    class FakeProc:
        pid = 4321

        def poll(self):
            return None

    def fake_popen(args, cwd=None, env=None, **kwargs):
        captured["args"] = args
        captured["env"] = env
        return FakeProc()

    trim_calls = []
    monkeypatch.setattr(gui, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(gui.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(gui.ServerManager, "_start_trim_watchdog",
                        lambda self, pid, mb, **kw: trim_calls.append((pid, mb, kw)))
    monkeypatch.setattr(gui.ServerManager, "_start_qwen4_warmup",
                        lambda self, specs, **kw: captured.update(warmup=specs, warmup_kw=kw))
    monkeypatch.setattr(gui.ServerManager, "healthy", lambda self: False)
    monkeypatch.setattr(gui, "is_profile_available", lambda name: True)
    return captured, trim_calls


def test_qwen4_server_start_builds_configurable_command(tmp_path, monkeypatch):
    captured, trim_calls = _patch_server_start(monkeypatch, tmp_path)
    mmproj = tmp_path / "mmproj.gguf"
    loop_gguf = tmp_path / "loop.gguf"
    loop_server = tmp_path / "llama-server.exe"
    for f in (mmproj, loop_gguf, loop_server):
        f.write_bytes(b"x")
    monkeypatch.setattr(gui, "QWEN4_MMPROJ", mmproj)
    monkeypatch.setattr(gui, "QWEN4_LOOP_GGUF", loop_gguf)
    monkeypatch.setattr(gui, "QWEN4_LOOP_SERVER", loop_server)

    manager = gui.ServerManager(8766)
    try:
        # Empty tuning store: portable baseline values.
        res = manager.start(
            gui.QWEN4_FAMILY_NAME, 163840, quant="IQ2_XXS", vision=True, loop=1
        )
        assert res["ok"], res
        assert res["profile"] == gui.QWEN4_FAMILY_NAME
        assert res["quant"] == "IQ2_XXS" and res["vision"] is True and res["loop"] == 1
        assert res["cache_mib"] == 3584 and res["batch"] == 4096 and res["ubatch"] == 4096
        assert res["threads"] == 8 and res["device"] == "CUDA0"
        assert res["mmproj_device"] == "CPU"
        assert res["trim_above_mb"] == 5000.0 and res["trim_after_load"] is False
        assert res["trim_mode"] == "continuous"
        assert res["warmup"] is False
        assert res["tuning_source"] == "baseline"
        assert manager.profile_name == gui.QWEN4_FAMILY_NAME
        assert manager.options["mode"] == "vision_long"
        assert "variant_profile" not in manager.options
        assert _after(captured["args"], "--loop") == "1"
        assert "--loop-file" not in captured["args"]
        assert _after(captured["args"], "--moe-cache-mib") == "3584"
        assert _after(captured["args"], "--batch-size") == "4096"
        assert _after(captured["args"], "--ubatch-size") == "4096"
        assert _after(captured["args"], "--device") == "CUDA0"
        assert "--split-mode" not in captured["args"]
        assert "--no-mmproj-offload" in captured["args"]
        assert "--mmproj-device" not in captured["args"]
        assert _after(captured["args"], "--mtmd-batch-max-tokens") == "4096"
        assert "--mmproj" in captured["args"]
        assert "warmup" not in captured
        assert trim_calls == [(4321, 5000.0, {})]
        assert captured["env"]["GGML_CUDA_KV_RESIDENT_GATHER"] == "1"
        assert captured["env"]["LLAMA_QSA_COMPACT_INDEXER"] == "1"
        assert captured["env"].get("CUDA_VISIBLE_DEVICES") == "0"
        assert "LLAMA_LM_HOST_FAST" not in captured["env"]
        assert "GGML_CUDA_HC_PROMPT_FUSE" not in captured["env"]
        assert "LLAMA_MOE_LAYER_MAJOR_SERVER" not in captured["env"]
        assert "LLAMA_MOE_LAYER_MAJOR" not in captured["env"]

        manager.proc = None
        bad = manager.start(
            gui.QWEN4_FAMILY_NAME, 163840, quant="IQ2_XXS", vision=True, loop=4
        )
        assert not bad["ok"] and "loop must be 1, 2, or 3" in bad["error"]
    finally:
        for f in (manager.log_out, manager.log_err):
            if f:
                f.close()
        manager.proc = None


def test_qwen4_server_start_applies_manual_tuning_snapshot(tmp_path, monkeypatch):
    _seed_manual(monkeypatch)
    captured, trim_calls = _patch_server_start(monkeypatch, tmp_path)
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    manager = gui.ServerManager(8765)
    try:
        res = manager.start(
            gui.QWEN4_FAMILY_NAME, 131072, quant="IQ2_XXS", vision=True, loop=1
        )
        assert res["ok"], res
        assert res["cache_mib"] == 4608 and res["batch"] == 4096 and res["ubatch"] == 2048
        assert res["threads"] == 8 and res["device"] == "CUDA0,CUDA1"
        assert res["mmproj_device"] == "CUDA1" and res["gpu1_mmproj"] is True
        assert res["trim_mode"] == "after_load"
        assert res["trim_above_mb"] == 7500.0 and res["trim_after_load"] is True
        assert res["warmup"] is True
        assert res["tuning_source"] == "manual"
        assert res["tuning_key"] == MANUAL_KEY
        assert captured["args"] == snap["server_args"]
        assert len(captured["warmup"]) == 14
        assert captured["warmup_kw"]["trim_after_load"] is True
        assert captured["warmup_kw"]["max_tokens"] == 64
        assert trim_calls == [(4321, 10000.0, {"interval": 2.0, "cooldown": 30.0})]
        for key, value in snap["env"].items():
            assert captured["env"][key] == value
    finally:
        for f in (manager.log_out, manager.log_err):
            if f:
                f.close()
        manager.proc = None


def test_qwen4_server_start_applies_named_tuning_override(tmp_path, monkeypatch):
    captured, trim_calls = _patch_server_start(monkeypatch, tmp_path)
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    target = {
        "key": MANUAL_KEY, "model_id": "qwen4-35b-a3b", "quant": "IQ2_XXS",
        "loop": 1, "vision": True, "ctx": 131072, "kind": "qwen4", "title": "Named",
    }
    tuning.save_named_tuning(
        "My Qwen4", target, MANUAL_CONFIG,
        {"decode_tok_s_avg": 66.0, "decode_tok_s_min": 60.0},
        mode="full", job_id="job-q", hardware={"fingerprint": "test-hw"},
    )
    manager = gui.ServerManager(8765)
    try:
        res = manager.start(
            gui.QWEN4_FAMILY_NAME, 131072, quant="IQ2_XXS", vision=True, loop=1,
            tuning_name="My Qwen4",
        )
        assert res["ok"], res
        assert res["tuning_source"] == "named"
        assert res["tuning_name"] == "My Qwen4"
        assert res["cache_mib"] == 4608 and res["batch"] == 4096 and res["ubatch"] == 2048
        assert res["threads"] == 8 and res["device"] == "CUDA0,CUDA1"
        assert res["mmproj_device"] == "CUDA1" and res["gpu1_mmproj"] is True
        assert res["trim_mode"] == "after_load" and res["trim_above_mb"] == 7500.0
        assert res["warmup"] is True
        assert captured["args"] == snap["server_args"]
        assert len(captured["warmup"]) == 14
        assert captured["warmup_kw"]["trim_after_load"] is True
        assert captured["warmup_kw"]["max_tokens"] == 64
        assert trim_calls == [(4321, 10000.0, {"interval": 2.0, "cooldown": 30.0})]
        for key, value in snap["env"].items():
            assert captured["env"][key] == value

        # Minimal request derives quant/loop/vision/ctx from the named target.
        manager.proc = None
        res2 = manager.start(gui.QWEN4_FAMILY_NAME, 0, tuning_name="My Qwen4")
        assert res2["ok"], res2
        assert res2["quant"] == "IQ2_XXS" and res2["loop"] == 1
        assert res2["vision"] is True and res2["ctx"] == 131072
        assert captured["args"] == snap["server_args"]

        manager.proc = None
        missing = manager.start(
            gui.QWEN4_FAMILY_NAME, 131072, quant="IQ2_XXS", vision=True, loop=1,
            tuning_name="No Such Tuning",
        )
        assert missing == {"ok": False, "error": "named tuning not found: No Such Tuning"}
    finally:
        for f in (manager.log_out, manager.log_err):
            if f:
                f.close()
        manager.proc = None


def test_qwen4_server_start_applies_named_memory_profile(tmp_path, monkeypatch):
    captured, trim_calls = _patch_server_start(monkeypatch, tmp_path)
    target = {
        "key": MANUAL_KEY, "model_id": "qwen4-35b-a3b", "quant": "IQ2_XXS",
        "loop": 1, "vision": True, "ctx": 131072, "kind": "qwen4", "title": "Memory",
    }
    mem_cfg = dict(
        MANUAL_CONFIG,
        env={
            **MANUAL_CONFIG["env"],
            "LLAMA_MOE_CACHE_MATERIALIZE": "0",
            "LLAMA_MOE_CACHE_DEVICE": "0",
        },
        trim={
            "mode": "continuous", "above_mb": 500.0,
            "emergency_mb": 10000.0, "emergency_interval_s": 2.0,
            "emergency_cooldown_s": 30.0,
        },
        warmup={"enabled": False, "max_tokens": 64},
    )
    tuning.save_named_tuning(
        "省メモリ8GB", target, mem_cfg,
        {"decode_tok_s_avg": 32.28}, mode="memory", job_id="mem",
        hardware={"fingerprint": "test-hw"},
    )
    manager = gui.ServerManager(8765)
    try:
        res = manager.start(
            gui.QWEN4_FAMILY_NAME, 131072, quant="IQ2_XXS", vision=True, loop=1,
            tuning_name="省メモリ8GB",
        )
        assert res["ok"], res
        assert res["tuning_source"] == "named"
        assert res["tuning_name"] == "省メモリ8GB"
        assert res["cache_mib"] == 4608 and res["batch"] == 4096 and res["ubatch"] == 2048
        assert res["threads"] == 8 and res["device"] == "CUDA0,CUDA1"
        assert res["mmproj_device"] == "CUDA1"
        assert res["trim_mode"] == "continuous"
        assert res["trim_above_mb"] == 500.0
        assert res["trim_after_load"] is False
        assert res["warmup"] is False
        assert captured["env"]["LLAMA_MOE_CACHE_MATERIALIZE"] == "0"
        assert captured["env"]["LLAMA_MOE_CACHE_DEVICE"] == "0"
        assert captured["env"]["LLAMA_LM_HOST_FAST"] == "1"
        assert "warmup" not in captured
        assert trim_calls == [(4321, 500.0, {})]
        assert "--mmproj-offload" in captured["args"]
        assert "--mmproj-device" in captured["args"]
    finally:
        for f in (manager.log_out, manager.log_err):
            if f:
                f.close()
        manager.proc = None


def test_qwen4_config_extra_args_are_appended():
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 131072, True, 1)
    cfg["tuning_config"] = {**cfg["tuning_config"], "extra_args": ["--no-host", "--no-repack"]}
    args = gui.qwen4_server_args(8765, cfg)
    assert args[-2:] == ["--no-host", "--no-repack"]
    # Direct top-level extra_args (used by some callers/tests) also works.
    cfg2 = gui.resolve_qwen4_config("IQ2_XXS", 131072, True, 1)
    cfg2["extra_args"] = ["--foo"]
    assert gui.qwen4_server_args(8765, cfg2)[-1] == "--foo"
