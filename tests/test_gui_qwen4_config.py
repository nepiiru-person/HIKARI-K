from pathlib import Path

import pytest

import hikari.gui as gui


def _after(args, flag):
    return args[args.index(flag) + 1]


def test_qwen4_profiles_payload_exposes_one_configurable_entry():
    payload = gui.profiles_payload()
    names = [p["name"] for p in payload]
    assert not any(n.startswith("qwen4-35b-a3b-") for n in names)
    qwen4 = next(p for p in payload if p["name"] == gui.QWEN4_FAMILY_NAME)
    assert qwen4["configurable"] == "qwen4"
    assert qwen4["max_ctx"] == 163840
    assert [v["quant"] for v in qwen4["variants"]] == ["IQ2_XXS", "IQ1_S"]
    assert all("profile" not in v for v in qwen4["variants"])
    assert [l["value"] for l in qwen4["loops"]] == [1, 2, 3]
    assert qwen4["default_variant"] == "IQ2_XXS"
    assert qwen4["default_loop"] == 3
    assert qwen4["default_vision"] is False


def test_qwen4_dynamic_args_and_env():
    # IQ2 loop1 long vision: tuned defaults from the benchmark.
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 163840, True, 1)
    args = gui.qwen4_server_args(8766, cfg)
    assert _after(args, "--loop") == "1"
    assert "--loop-file" not in args
    assert _after(args, "--moe-cache-mib") == "4608"
    assert _after(args, "--batch-size") == "8192"
    assert _after(args, "--threads") == "8"
    assert "--no-mmproj-offload" in args
    assert "--mmproj" in args
    env = gui.qwen4_server_env(cfg)
    assert env["GGML_CUDA_KV_RESIDENT_GATHER"] == "1"
    assert env["LLAMA_LM_HOST_FAST"] == "1"
    assert env["GGML_CUDA_HC_PROMPT_FUSE"] == "1"

    # IQ1 loop2 long vision: cache4096, loop-file present.
    cfg = gui.resolve_qwen4_config("IQ1_S", 163840, True, 2)
    args = gui.qwen4_server_args(8766, cfg)
    assert _after(args, "--loop") == "2"
    assert "--loop-file" in args
    assert _after(args, "--moe-cache-mib") == "4096"
    assert _after(args, "--batch-size") == "4096"
    env = gui.qwen4_server_env(cfg)
    assert "LLAMA_LM_HOST_FAST" not in env
    assert "GGML_CUDA_HC_PROMPT_FUSE" not in env

    # IQ1 loop3 long vision uses cache3584 (measured best for loop3).
    cfg = gui.resolve_qwen4_config("IQ1_S", 163840, True, 3)
    assert cfg["cache_mib"] == 3584

    # Short vision: GPU mmproj, cache1792, threads4, no mtmd long option.
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 32768, True, 2)
    args = gui.qwen4_server_args(8766, cfg)
    assert cfg["mode"] == "vision_short"
    assert _after(args, "--moe-cache-mib") == "1792"
    assert _after(args, "--threads") == "4"
    assert "--no-mmproj-offload" not in args
    assert "--mmproj" in args
    assert "--mtmd-batch-max-tokens" not in args

    # Text-only: no mmproj, cache3584.
    cfg = gui.resolve_qwen4_config("IQ2_XXS", 163840, False, 3)
    args = gui.qwen4_server_args(8766, cfg)
    assert "--mmproj" not in args
    assert _after(args, "--moe-cache-mib") == "3584"
    assert cfg["mode"] == "text"

    with pytest.raises(ValueError, match="loop must be 1, 2, or 3"):
        gui.resolve_qwen4_config("IQ2_XXS", 163840, True, 4)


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
    assert not gui._matches_loaded("qwen35-4b", gui.QWEN4_FAMILY_NAME)


def test_qwen4_canonical_storage_profile_resolution():
    assert gui.resolve_storage_profile("qwen4-35b-a3b", "IQ2_XXS") == "qwen4-35b-a3b-iq2-xxs-loop-vision"
    assert gui.resolve_storage_profile("qwen4-35b-a3b", "IQ1_S") == "qwen4-35b-a3b-iq1s-loop-vision"
    assert gui.resolve_storage_profile("qwen35-4b", "IQ1_S") == "qwen35-4b"
    with pytest.raises(ValueError):
        gui.resolve_storage_profile("qwen4-35b-a3b", "NOPE")


def test_qwen4_server_start_builds_configurable_command(tmp_path, monkeypatch):
    captured = {}

    class FakeProc:
        pid = 4321

        def poll(self):
            return None

    def fake_popen(args, cwd=None, env=None, **kwargs):
        captured["args"] = args
        captured["env"] = env
        return FakeProc()

    monkeypatch.setattr(gui, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(gui.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(gui.ServerManager, "_start_trim_watchdog", lambda self, pid, mb: None)
    monkeypatch.setattr(gui.ServerManager, "healthy", lambda self: False)

    manager = gui.ServerManager(8766)
    try:
        res = manager.start(
            gui.QWEN4_FAMILY_NAME, 163840, quant="IQ2_XXS", vision=True, loop=1
        )
        assert res["ok"], res
        assert res["profile"] == gui.QWEN4_FAMILY_NAME
        assert res["quant"] == "IQ2_XXS" and res["vision"] is True and res["loop"] == 1
        assert res["cache_mib"] == 4608 and res["batch"] == 8192
        assert manager.profile_name == gui.QWEN4_FAMILY_NAME
        assert manager.options["mode"] == "vision_long"
        assert "variant_profile" not in manager.options
        assert _after(captured["args"], "--loop") == "1"
        assert "--loop-file" not in captured["args"]
        assert "--mmproj" in captured["args"]
        assert captured["env"]["LLAMA_LM_HOST_FAST"] == "1"
        assert captured["env"]["GGML_CUDA_HC_PROMPT_FUSE"] == "1"
        assert captured["env"]["GGML_CUDA_KV_RESIDENT_GATHER"] == "1"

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
