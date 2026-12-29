import json

import pytest

import hikari.gui as gui
import hikari.tuner as tuner
import hikari.tuning as tuning

KEY1 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072"
KEY2 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-off|ctx131072"
KEY3 = "qwen4-35b-a3b|IQ1_S|loop3|vision-off|ctx131072"
KEY_STD = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144"
KEY_CUSTOM = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx131072"
HW = {
    "fingerprint": "hw-gui",
    "os": "Windows",
    "machine": "AMD64",
    "cpu": "Test CPU",
    "cpu_threads": 8,
    "ram_total_gb": 16.0,
    "gpus": [
        {"index": 0, "name": "RTX 2080 SUPER", "vram_total_mib": 8192},
    ],
}
LAST_RUN = {
    "id": "job-1",
    "state": "done",
    "mode": "quick",
    "key": KEY1,
    "message": "done",
    "finished_at": "2026-12-29T12:00:00+09:00",
    "best": {"index": 1, "metrics": {"decode_tok_s_avg": 64.0}, "config": {"batch": 4096}},
}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "detect_hardware", lambda force=False: dict(HW))
    monkeypatch.setattr(tuner, "logs_root", lambda: tmp_path / "tuning_logs")
    tuner.reset_job_for_tests()
    yield
    tuner.reset_job_for_tests()


class _FakeProc:
    def __init__(self, alive=True):
        self.alive = alive

    def poll(self):
        return None if self.alive else 0


class _FakeManager:
    def __init__(self, *, proc=None, healthy=False, stop_res=None):
        self.proc = proc
        self._healthy = healthy
        self.stop_res = stop_res if stop_res is not None else {"ok": True}
        self.stop_calls = 0

    def healthy(self):
        return self._healthy

    def stop(self):
        self.stop_calls += 1
        return dict(self.stop_res)


class _HandlerHarness:
    do_GET = gui.Handler.do_GET
    do_POST = gui.Handler.do_POST

    def __init__(self, path, body=None, *, bad_body=False):
        self.path = path
        self._body_obj = body
        self.bad_body = bad_body
        self.responses = []

    def _json(self, data, status=200):
        self.responses.append((status, data))
        return data

    def _error(self, message, status=400):
        self.responses.append((status, {"ok": False, "error": message}))

    def _body(self):
        if self.bad_body:
            raise ValueError("broken")
        return dict(self._body_obj or {})


def _standard_start_patch(monkeypatch, tmp_path):
    calls = []
    trim_calls = []

    class FakeProc:
        pid = 4321

        def poll(self):
            return None

    def fake_popen(args, cwd=None, env=None, **kwargs):
        calls.append({"args": list(args), "env": dict(env or {})})
        return FakeProc()

    monkeypatch.setattr(gui, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(gui.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(gui.ServerManager, "healthy", lambda self: False)
    monkeypatch.setattr(
        gui.ServerManager, "_start_trim_watchdog",
        lambda self, pid, mb, **kw: trim_calls.append((pid, mb, kw)),
    )
    monkeypatch.setattr(gui, "is_profile_available", lambda name: True)
    return calls, trim_calls


def _start_standard(calls, profile="qwen3.5-4b", ctx=262144, **kwargs):
    manager = gui.ServerManager(8765)
    try:
        res = manager.start(profile, ctx, **kwargs)
        options = dict(manager.options)
    finally:
        for f in (manager.log_out, manager.log_err):
            if f:
                f.close()
        manager.proc = None
    call = calls[-1] if calls else None
    return res, options, call


# ---------------------------------------------------------------------------
# tuning_payload
# ---------------------------------------------------------------------------
def test_tuning_payload_empty_store():
    payload = gui.tuning_payload()
    assert payload["path"] == str(tuning.tuning_path())
    assert payload["exists"] is False
    assert payload["store_warnings"] == []
    assert payload["last_run"] is None
    assert payload["logs_dir"] == str(tuner.logs_root())
    assert payload["status"] == {"running": False, "job": None}
    assert payload["hardware"]["fingerprint"] == "hw-gui"
    assert [t["key"] for t in payload["targets"]] == [KEY1, KEY2, KEY3, KEY_STD]
    entries = payload["entries"]
    assert set(entries) == {KEY1, KEY2, KEY3, KEY_STD}
    for key, info in entries.items():
        assert info["key"] == key
        assert info["active_source"] == "baseline"
        assert info["auto"] is None and info["manual"] is None
        assert info["auto_ok"] is False and info["manual_ok"] is False
        assert isinstance(info["baseline"], dict) and isinstance(info["config"], dict)
        assert info["target"]["key"] == key
        assert info["warnings"] == []
        assert "resolve_error" not in info
    # Long vision portable baseline.
    assert entries[KEY1]["config"]["cache_mib"] == 3584
    assert entries[KEY1]["config"]["mmproj_device"] == "CPU"
    assert entries[KEY1]["config"]["trim"]["mode"] == "continuous"
    # Standard baseline.
    assert entries[KEY_STD]["config"] == {"batch": 512, "ubatch": 128, "threads": 4}


def test_tuning_payload_seeded_profiles_last_run_and_custom_key():
    t1 = tuning.target_from_key(KEY1, kind="qwen4")
    art1 = tuner.prepare_target(t1, hardware=HW)["artifacts"]
    tuning.save_manual_profile(
        KEY1, t1,
        {"cache_mib": 2048, "batch": 1024, "ubatch": 512},
        metrics={"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3},
        hardware=HW,
    )
    t2 = tuning.target_from_key(KEY2, kind="qwen4")
    art2 = tuner.prepare_target(t2, hardware=HW)["artifacts"]
    tuning.save_auto_profile(
        KEY2, t2,
        {"cache_mib": 1792, "batch": 1024, "ubatch": 512},
        {"decode_tok_s_avg": 58.0, "decode_tok_s_min": 52.0},
        HW, art2, mode="full",
    )
    tc = tuning.target_from_key(KEY_CUSTOM, kind="standard")
    tuning.save_manual_profile(
        KEY_CUSTOM, tc,
        {"batch": 768, "ubatch": 128, "threads": 6},
        hardware=HW,
    )
    logs = tuner.logs_root()
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "last_run.json").write_text(json.dumps(LAST_RUN), encoding="utf-8")

    payload = gui.tuning_payload()
    assert payload["exists"] is True
    assert payload["store_warnings"] == []
    assert payload["last_run"] == LAST_RUN
    entries = payload["entries"]
    assert set(entries) == {KEY1, KEY2, KEY3, KEY_STD, KEY_CUSTOM}

    info1 = entries[KEY1]
    assert info1["active_source"] == "manual"
    assert info1["manual_ok"] is True and info1["auto_ok"] is False
    assert info1["manual"]["config"]["cache_mib"] == 2048
    assert info1["metrics"] == {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3}
    assert info1["baseline"]["cache_mib"] == 3584
    assert info1["config"]["cache_mib"] == 2048
    assert info1["config"]["batch"] == 1024 and info1["config"]["ubatch"] == 512
    assert info1["config"]["threads"] == 8  # baseline value survives the merge
    assert info1["config"]["trim"]["mode"] == "continuous"
    assert info1["target"]["model_id"] == "qwen4-35b-a3b"
    assert info1["target"]["ctx"] == 131072
    assert info1["target"]["vision"] is True
    assert info1["artifact_fingerprint"] == art1["fingerprint"]
    assert art1["fingerprint"] != art2["fingerprint"]  # vision manifest differs
    assert info1["warnings"] == []

    info2 = entries[KEY2]
    assert info2["active_source"] == "auto"
    assert info2["auto_ok"] is True
    assert info2["auto"]["mode"] == "full"
    assert info2["metrics"] == {"decode_tok_s_avg": 58.0, "decode_tok_s_min": 52.0}
    assert info2["config"]["cache_mib"] == 1792
    assert info2["config"]["batch"] == 1024 and info2["config"]["ubatch"] == 512
    assert info2["auto"]["hardware_fingerprint"] == "hw-gui"
    assert info2["auto"]["artifact_fingerprint"] == art2["fingerprint"]

    info3 = entries[KEY3]
    assert info3["active_source"] == "baseline"
    assert info3["config"]["cache_mib"] == 3584
    assert info3["config"]["batch"] == 4096 and info3["config"]["ubatch"] == 4096

    infos = entries[KEY_STD]
    assert infos["active_source"] == "baseline"
    assert infos["config"] == {"batch": 512, "ubatch": 128, "threads": 4}

    infoc = entries[KEY_CUSTOM]
    assert infoc["active_source"] == "manual"
    assert infoc["manual_ok"] is True
    assert infoc["baseline"] == {"batch": 512, "ubatch": 128, "threads": 4}
    assert infoc["config"] == {"batch": 768, "ubatch": 128, "threads": 6}
    assert infoc["target"]["model_id"] == "qwen3.5-4b"
    assert infoc["target"]["ctx"] == 131072
    assert infoc["target"]["title"] == "qwen3.5-4b Q4_K_M Vision OFF ctx131072"


def test_tuning_payload_store_warnings_and_resolve_errors(monkeypatch):
    tuning.tuning_path().parent.mkdir(parents=True, exist_ok=True)
    tuning.tuning_path().write_text(json.dumps({
        "version": 1,
        "profiles": {
            KEY1: {"manual": "not-an-object"},
        },
    }), encoding="utf-8")
    payload = gui.tuning_payload()
    assert any("ignoring invalid 'manual' section" in w for w in payload["store_warnings"])
    assert set(payload["entries"]) == {KEY1, KEY2, KEY3, KEY_STD}
    assert payload["entries"][KEY1]["active_source"] == "baseline"

    tuning.tuning_path().unlink()
    def boom(target, **kwargs):
        raise RuntimeError("files missing")

    monkeypatch.setattr(gui.tuner_mod, "prepare_target", boom)
    payload = gui.tuning_payload()
    for info in payload["entries"].values():
        assert info["resolve_error"] == "files missing"
        assert "config" not in info
        assert isinstance(info["warnings"], list)


def test_kind_for_key_fallbacks():
    assert gui._kind_for_key(KEY1) == "qwen4"
    assert gui._kind_for_key(KEY_STD) == "standard"
    assert gui._kind_for_key("qwen4-99b|IQ2_XXS|loop1|vision-on|ctx4096") == "qwen4"
    assert gui._kind_for_key("unknown-model|Q4_K_M|loop1|vision-off|ctx4096") == "standard"
    assert gui._kind_for_key("bad-key") == "standard"


# ---------------------------------------------------------------------------
# request helpers
# ---------------------------------------------------------------------------
def test_start_tuning_request_validation_running_and_unloaded(monkeypatch):
    mgr = _FakeManager()
    monkeypatch.setattr(gui, "MANAGER", mgr)
    starts = []

    def fake_start(target, mode="quick", **kwargs):
        starts.append((target, mode, kwargs))
        return {"ok": True, "job": {"id": "job-1", "state": "running"}}

    monkeypatch.setattr(tuner, "start_tuning", fake_start)
    monkeypatch.setattr(tuner, "status_payload", lambda: {
        "running": True, "job": {"id": "job-1", "state": "running"},
    })

    monkeypatch.setattr(tuner, "is_running", lambda: True)
    res = gui.start_tuning_request({"key": "bad-key"})
    assert res["ok"] is False and res["needs_confirmation"] is False
    assert "already running" in res["error"]

    monkeypatch.setattr(tuner, "is_running", lambda: False)
    res = gui.start_tuning_request({"key": "bad-key"})
    assert res == {"ok": False, "error": "invalid tuning profile key"}
    res = gui.start_tuning_request({"target": {"model_id": "nope-model-xyz"}})
    assert res["ok"] is False and "unknown model/profile" in res["error"]

    res = gui.start_tuning_request({"key": KEY_STD})
    assert res["ok"] is True and res["running"] is True
    assert res["job"] == {"id": "job-1", "state": "running"}  # status overrides raw job
    assert starts[-1][0]["key"] == KEY_STD
    assert starts[-1][1] == "quick"
    assert starts[-1][2] == {}

    res = gui.start_tuning_request({
        "target": {"key": KEY1},
        "mode": "full",
        "max_candidates": 0,
        "finalists": True,
    })
    assert res["ok"] is True
    target, mode, kwargs = starts[-1]
    assert target["key"] == KEY1
    assert mode == "full"
    assert kwargs == {"max_candidates": 1}  # bool finalists ignored, 0 clamped to 1

    res = gui.start_tuning_request({
        "profile": "qwen3.5-4b",
        "max_candidates": -4,
        "finalists": 2,
    })
    assert res["ok"] is True
    target, mode, kwargs = starts[-1]
    assert target["key"] == KEY_STD
    assert mode == "quick"
    assert kwargs == {"max_candidates": 1, "finalists": 2}

    res = gui.start_tuning_request({
        "target": {"model_id": "qwen4-35b-a3b", "quant": "IQ1_S", "loop": 3,
                   "vision": False, "ctx": 131072},
        "max_candidates": 5.0,
        "finalists": False,
    })
    assert res["ok"] is True
    assert starts[-1][0]["key"] == KEY3
    assert starts[-1][2] == {}

    # Body without target accepts a None target (tuner resolves the default).
    res = gui.start_tuning_request({})
    assert res["ok"] is True
    assert starts[-1][0] is None

    # Light/medium/full levels and ctx/quant variant search are forwarded.
    res = gui.start_tuning_request({
        "key": KEY1, "mode": "light", "search_variants": True,
    })
    assert res["ok"] is True
    target, mode, kwargs = starts[-1]
    assert target["key"] == KEY1
    assert mode == "light"
    assert kwargs == {"search_variants": True}

    res = gui.start_tuning_request({
        "key": KEY1, "mode": "medium", "find_ctx_quant": True,
    })
    assert res["ok"] is True
    assert starts[-1][1] == "medium"
    assert starts[-1][2] == {"search_variants": True}

    res = gui.start_tuning_request({
        "key": KEY1, "mode": "full", "search_variants": False,
    })
    assert res["ok"] is True
    assert starts[-1][1] == "full"
    assert starts[-1][2] == {}


def test_start_tuning_request_loaded_managed_and_external(monkeypatch):
    starts = []
    monkeypatch.setattr(
        tuner, "start_tuning",
        lambda target, mode="quick", **kw: starts.append((target, mode)) or {
            "ok": True, "job": {"id": "j"}},
    )
    monkeypatch.setattr(tuner, "is_running", lambda: False)
    monkeypatch.setattr(tuner, "status_payload", lambda: {"running": True, "job": {"id": "j"}})

    # Managed model: confirmation required before stopping.
    mgr = _FakeManager(proc=_FakeProc(alive=True), healthy=False)
    monkeypatch.setattr(gui, "MANAGER", mgr)
    res = gui.start_tuning_request({"key": KEY1, "mode": "quick"})
    assert res["ok"] is False and res["needs_confirmation"] is True and res["loaded"] is True
    assert "confirm" in res["error"]
    assert mgr.stop_calls == 0 and starts == []

    res = gui.start_tuning_request({"key": KEY1, "mode": "quick", "confirm_stop": True})
    assert res["ok"] is True and res["running"] is True
    assert mgr.stop_calls == 1
    assert len(starts) == 1 and starts[0][1] == "quick"

    # Stop failure aborts before starting the job.
    starts.clear()
    mgr2 = _FakeManager(
        proc=_FakeProc(alive=True), healthy=False,
        stop_res={"ok": False, "error": "boom"},
    )
    monkeypatch.setattr(gui, "MANAGER", mgr2)
    res = gui.start_tuning_request({"key": KEY1, "confirm_stop": True})
    assert res == {"ok": False, "error": "failed to stop loaded model: boom"}
    assert mgr2.stop_calls == 1 and starts == []

    # External server: confirm -> explicit error, never calls stop().
    starts.clear()
    mgr3 = _FakeManager(proc=None, healthy=True)
    monkeypatch.setattr(gui, "MANAGER", mgr3)
    res = gui.start_tuning_request({"key": KEY1})
    assert res["needs_confirmation"] is True and res["loaded"] is True
    res = gui.start_tuning_request({"key": KEY1, "confirm_stop": True})
    assert res["ok"] is False and res["needs_confirmation"] is False and res["loaded"] is True
    assert "external" in res["error"]
    assert mgr3.stop_calls == 0 and starts == []

    # Tuner-reported failure is passed through unchanged.
    mgr4 = _FakeManager(proc=None, healthy=False)
    monkeypatch.setattr(gui, "MANAGER", mgr4)
    monkeypatch.setattr(tuner, "start_tuning", lambda *a, **k: {
        "ok": False, "error": "preflight failed: missing files"})
    res = gui.start_tuning_request({"key": KEY1})
    assert res == {"ok": False, "error": "preflight failed: missing files"}


def test_save_manual_tuning_request_validation_save_and_metrics(monkeypatch):
    assert gui.save_manual_tuning_request({}) == {"ok": False, "error": "target is required"}
    assert gui.save_manual_tuning_request({"key": "bad-key", "config": {}}) == {
        "ok": False, "error": "invalid tuning profile key",
    }
    res = gui.save_manual_tuning_request({"key": KEY1})
    assert res == {"ok": False, "error": "config must be a JSON object"}
    res = gui.save_manual_tuning_request({"key": KEY1, "config": [1, 2]})
    assert res == {"ok": False, "error": "config must be a JSON object"}
    res = gui.save_manual_tuning_request({"key": KEY1, "config": {"batch": 0}})
    assert res["ok"] is False and res["error"].startswith("invalid config: ")
    res = gui.save_manual_tuning_request({
        "key": KEY1, "config": {"batch": 512, "ubatch": 1024},
    })
    assert res["ok"] is False and "ubatch must be <= batch" in res["error"]

    cfg = {"cache_mib": 2048, "batch": 1024, "ubatch": 512, "threads": 6}
    res = gui.save_manual_tuning_request({"key": KEY1, "config": cfg})
    assert res == {"ok": True, "key": KEY1, "target": res["target"], "config": cfg}
    assert res["target"]["key"] == KEY1
    assert res["target"]["kind"] == "qwen4"
    manual = tuning.load_store()["profiles"][KEY1]["manual"]
    assert manual["config"] == cfg
    assert manual["metrics"] is None
    assert manual["hardware_fingerprint"] == "hw-gui"

    # Explicit metrics are saved as given.
    res = gui.save_manual_tuning_request({
        "key": KEY1, "config": cfg,
        "metrics": {"decode_tok_s_avg": 61.5, "decode_tok_s_min": 55.0},
    })
    assert res["ok"] is True
    manual = tuning.load_store()["profiles"][KEY1]["manual"]
    assert manual["metrics"] == {"decode_tok_s_avg": 61.5, "decode_tok_s_min": 55.0}

    # Identical config preserves existing metrics when none are supplied.
    res = gui.save_manual_tuning_request({"key": KEY1, "config": dict(cfg)})
    assert res["ok"] is True
    manual = tuning.load_store()["profiles"][KEY1]["manual"]
    assert manual["metrics"] == {"decode_tok_s_avg": 61.5, "decode_tok_s_min": 55.0}

    # Changing the config drops stale metrics.
    changed = {"cache_mib": 3072, "batch": 1024, "ubatch": 512, "threads": 6}
    res = gui.save_manual_tuning_request({"key": KEY1, "config": changed})
    assert res["ok"] is True
    manual = tuning.load_store()["profiles"][KEY1]["manual"]
    assert manual["config"] == changed
    assert manual["metrics"] is None

    # Target body via key / model fields also resolves for standard models.
    res = gui.save_manual_tuning_request({
        "target": {"key": KEY_STD},
        "config": {"batch": 1024, "ubatch": 256, "threads": 8},
    })
    assert res["ok"] is True and res["target"]["key"] == KEY_STD
    assert res["target"]["kind"] == "standard"
    std_manual = tuning.load_store()["profiles"][KEY_STD]["manual"]
    assert std_manual["config"] == {"batch": 1024, "ubatch": 256, "threads": 8}

    res = gui.save_manual_tuning_request({
        "model_id": "qwen3.5-4b", "quant": "Q4_K_M", "vision": False,
        "ctx": 131072, "config": {"batch": 256},
    })
    assert res["ok"] is True and res["target"]["key"] == KEY_CUSTOM
    assert tuning.load_store()["profiles"][KEY_CUSTOM]["manual"]["config"] == {"batch": 256}


def test_save_manual_tuning_request_save_exceptions(monkeypatch):
    def raise_value(*a, **k):
        raise ValueError("invalid tuning config: nope")

    monkeypatch.setattr(gui.tuning_mod, "save_manual_profile", raise_value)
    res = gui.save_manual_tuning_request({"key": KEY1, "config": {"batch": 512}})
    assert res == {"ok": False, "error": "invalid tuning config: nope"}

    def raise_runtime(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(gui.tuning_mod, "save_manual_profile", raise_runtime)
    res = gui.save_manual_tuning_request({"key": KEY1, "config": {"batch": 512}})
    assert res == {"ok": False, "error": "failed to save manual profile: disk full"}


def test_reset_tuning_request_paths(monkeypatch):
    assert gui.reset_tuning_request({"which": "bogus", "key": KEY1}) == {
        "ok": False, "error": "which must be manual, auto, or all",
    }
    assert gui.reset_tuning_request({}) == {
        "ok": False, "error": "target or key is required",
    }
    assert gui.reset_tuning_request({"which": "manual", "all": True}) == {
        "ok": False, "error": "target or key is required",
    }
    assert gui.reset_tuning_request({"key": "bad-key"}) == {
        "ok": True, "key": "bad-key", "which": "manual", "changed": False,
    }

    t1 = tuning.target_from_key(KEY1, kind="qwen4")
    tuning.save_manual_profile(KEY1, t1, {"batch": 1024, "ubatch": 512}, hardware=HW)
    art = tuner.prepare_target(t1, hardware=HW)["artifacts"]
    tuning.save_auto_profile(
        KEY1, t1, {"batch": 2048, "ubatch": 1024},
        {"decode_tok_s_avg": 60.0}, HW, art,
    )
    ts = tuning.target_from_key(KEY_STD, kind="standard")
    tuning.save_manual_profile(KEY_STD, ts, {"batch": 256}, hardware=HW)
    art_s = tuner.prepare_target(ts, hardware=HW)["artifacts"]
    tuning.save_auto_profile(
        KEY_STD, ts, {"batch": 1024}, {"decode_tok_s_avg": 30.0}, HW, art_s,
    )
    t2 = tuning.target_from_key(KEY2, kind="qwen4")
    art2 = tuner.prepare_target(t2, hardware=HW)["artifacts"]
    tuning.save_auto_profile(
        KEY2, t2, {"cache_mib": 1792}, {"decode_tok_s_avg": 50.0}, HW, art2,
    )

    # Alias "both"/"profile" maps to "all"; target body resolves to the key.
    res = gui.reset_tuning_request({
        "target": {"key": KEY1}, "which": "both",
    })
    assert res == {"ok": True, "key": KEY1, "which": "all", "changed": True}
    assert KEY1 not in tuning.load_store()["profiles"]

    # Missing key entry -> changed False.
    res = gui.reset_tuning_request({"key": KEY1, "which": "manual"})
    assert res == {"ok": True, "key": KEY1, "which": "manual", "changed": False}

    # profile/model selection resolves through _target_from_body.
    res = gui.reset_tuning_request({"profile": "qwen3.5-4b", "which": "manual"})
    assert res == {"ok": True, "key": KEY_STD, "which": "manual", "changed": True}
    store = tuning.load_store()
    assert "manual" not in store["profiles"][KEY_STD]
    assert "auto" in store["profiles"][KEY_STD]

    # all + auto without a key removes every auto section, keeping manual ones.
    tuning.save_manual_profile(KEY_STD, ts, {"batch": 256}, hardware=HW)
    res = gui.reset_tuning_request({"which": "auto", "all": True})
    assert res == {"ok": True, "reset_auto": 2}
    store = tuning.load_store()
    assert set(store["profiles"]) == {KEY_STD}
    assert "manual" in store["profiles"][KEY_STD]

    # all + auto with a key resets only that key.
    art_s2 = tuner.prepare_target(ts, hardware=HW)["artifacts"]
    tuning.save_auto_profile(
        KEY_STD, ts, {"batch": 1024}, {"decode_tok_s_avg": 30.0}, HW, art_s2,
    )
    res = gui.reset_tuning_request({"key": KEY_STD, "which": "auto", "all": True})
    assert res == {"ok": True, "key": KEY_STD, "which": "auto", "changed": True}
    assert "auto" not in tuning.load_store()["profiles"][KEY_STD]

    calls = []
    monkeypatch.setattr(gui.tuning_mod, "reset_profile",
                        lambda key, which="manual": calls.append((key, which)) or True)
    res = gui.reset_tuning_request({"model_id": "qwen3.5-4b", "quant": "Q4_K_M",
                                    "vision": False, "ctx": 262144, "which": "manual"})
    assert res == {"ok": True, "key": KEY_STD, "which": "manual", "changed": True}
    assert calls == [(KEY_STD, "manual")]


# ---------------------------------------------------------------------------
# HTTP handlers
# ---------------------------------------------------------------------------
def test_http_get_tuning_routes(monkeypatch):
    monkeypatch.setattr(gui, "_maybe_reload_models", lambda: None)
    monkeypatch.setattr(gui, "system_status", lambda manager: {"cpu": 1})
    monkeypatch.setattr(gui, "download_snapshot", lambda: {"status": "idle"})
    monkeypatch.setattr(gui, "settings_payload", lambda: {"settings": {"a": 1}})
    mgr = _FakeManager()
    mgr.status = lambda: {"running": False}
    mgr.base_url = "http://127.0.0.1:8766"
    monkeypatch.setattr(gui, "MANAGER", mgr)

    harness = _HandlerHarness("/")
    harness.do_GET()
    status, data = harness.responses[-1]
    assert status == 200 and data["ok"] is True
    assert "tuning" in data["features"]
    assert data["features"] == ["system_prompt", "qwen4_config", "tuning"]

    harness = _HandlerHarness("/api/status")
    harness.do_GET()
    status, data = harness.responses[-1]
    assert status == 200 and data["ok"] is True
    assert data["tuning"] == {"running": False, "job": None}
    assert data["server"] == {"running": False}
    assert data["system"] == {"cpu": 1}
    assert data["download"] == {"status": "idle"}
    assert data["settings"] == {"a": 1}
    assert data["llama_base_url"] == "http://127.0.0.1:8766"

    sentinel = {"path": "x", "targets": [], "entries": {"k": {"active_source": "baseline"}}}
    monkeypatch.setattr(gui, "tuning_payload", lambda: sentinel)
    harness = _HandlerHarness("/api/tuning")
    harness.do_GET()
    status, data = harness.responses[-1]
    assert status == 200
    assert data == {"ok": True, **sentinel}

    monkeypatch.setattr(tuner, "status_payload", lambda: {
        "running": True, "job": {"id": "j", "state": "running"},
    })
    harness = _HandlerHarness("/api/tuning/status")
    harness.do_GET()
    status, data = harness.responses[-1]
    assert status == 200
    assert data == {"ok": True, "running": True, "job": {"id": "j", "state": "running"}}

    harness = _HandlerHarness("/api/does-not-exist")
    harness.do_GET()
    assert harness.responses[-1] == (404, {"ok": False, "error": "not found"})


def test_http_post_tuning_start_status_mapping(monkeypatch):
    monkeypatch.setattr(tuner, "is_running", lambda: False)
    monkeypatch.setattr(gui, "start_tuning_request", lambda body: {
        "ok": True, "job": {"id": "j"}})
    harness = _HandlerHarness("/api/tuning/start", {"key": KEY1})
    harness.do_POST()
    assert harness.responses[-1] == (200, {"ok": True, "job": {"id": "j"}})

    monkeypatch.setattr(gui, "start_tuning_request", lambda body: {
        "ok": False, "error": "bad target"})
    harness = _HandlerHarness("/api/tuning/start", {"key": "bad-key"})
    harness.do_POST()
    assert harness.responses[-1] == (400, {"ok": False, "error": "bad target"})

    monkeypatch.setattr(gui, "start_tuning_request", lambda body: {
        "ok": False, "needs_confirmation": True, "loaded": True, "error": "confirm"})
    harness = _HandlerHarness("/api/tuning/start", {"key": KEY1})
    harness.do_POST()
    assert harness.responses[-1][0] == 409
    assert harness.responses[-1][1]["needs_confirmation"] is True

    # Failure without needs_confirmation is 409 while another job is running.
    monkeypatch.setattr(gui, "start_tuning_request", lambda body: {
        "ok": False, "error": "a tuning job is already running"})
    monkeypatch.setattr(tuner, "is_running", lambda: True)
    harness = _HandlerHarness("/api/tuning/start", {"key": KEY1})
    harness.do_POST()
    assert harness.responses[-1] == (409, {
        "ok": False, "error": "a tuning job is already running"})

    # /api/server/start is blocked while tuning runs.
    harness = _HandlerHarness("/api/server/start", {"profile": "qwen35-4b", "ctx": 4096})
    harness.do_POST()
    assert harness.responses[-1][0] == 409
    assert "tuning is running" in harness.responses[-1][1]["error"]


def test_http_post_tuning_cancel_manual_reset_and_bad_json(monkeypatch):
    monkeypatch.setattr(tuner, "cancel_tuning", lambda: True)
    monkeypatch.setattr(tuner, "status_payload", lambda: {
        "running": False, "job": {"id": "j", "state": "cancelled"},
    })
    harness = _HandlerHarness("/api/tuning/cancel", {})
    harness.do_POST()
    assert harness.responses[-1] == (200, {
        "ok": True, "cancelled": True, "running": False,
        "job": {"id": "j", "state": "cancelled"},
    })

    monkeypatch.setattr(tuner, "cancel_tuning", lambda: False)
    harness = _HandlerHarness("/api/tuning/cancel", {})
    harness.do_POST()
    assert harness.responses[-1][0] == 200
    assert harness.responses[-1][1]["cancelled"] is False

    cfg = {"cache_mib": 2048, "batch": 1024, "ubatch": 512}
    harness = _HandlerHarness("/api/tuning/manual", {"key": KEY1, "config": cfg})
    harness.do_POST()
    status, data = harness.responses[-1]
    assert status == 200 and data["ok"] is True and data["key"] == KEY1
    assert tuning.load_store()["profiles"][KEY1]["manual"]["config"] == cfg

    harness = _HandlerHarness("/api/tuning/manual", {"key": KEY1, "config": []})
    harness.do_POST()
    assert harness.responses[-1] == (400, {
        "ok": False, "error": "config must be a JSON object"})

    harness = _HandlerHarness("/api/tuning/reset", {"key": KEY1, "which": "manual"})
    harness.do_POST()
    assert harness.responses[-1] == (200, {
        "ok": True, "key": KEY1, "which": "manual", "changed": True})
    assert KEY1 not in tuning.load_store()["profiles"]

    harness = _HandlerHarness("/api/tuning/reset", {"key": KEY1, "which": "bogus"})
    harness.do_POST()
    assert harness.responses[-1] == (400, {
        "ok": False, "error": "which must be manual, auto, or all"})

    harness = _HandlerHarness("/api/tuning/cancel", bad_body=True)
    harness.do_POST()
    assert harness.responses[-1][0] == 400
    assert harness.responses[-1][1]["error"].startswith("bad json:")


# ---------------------------------------------------------------------------
# standard ServerManager.start tuning resolution
# ---------------------------------------------------------------------------
def test_standard_server_start_portable_manual_auto_and_mismatch(tmp_path, monkeypatch):
    calls, trim_calls = _standard_start_patch(monkeypatch, tmp_path)
    target = tuning.target_from_key(KEY_STD, kind="standard")

    # 1) Empty store -> portable baseline {batch:512, ubatch:128, threads:4}.
    res, options, call = _start_standard(calls, quant="Q4_K_M")
    assert res["ok"], res
    assert res["profile"] == "qwen3.5-4b"
    assert res["ctx"] == 262144
    assert res["quant"] == "Q4_K_M"
    assert res["vision"] is False and res["mode"] == "text"
    assert res["batch"] == 512 and res["ubatch"] == 128 and res["threads"] == 4
    assert res["tuning_source"] == "baseline"
    assert res["tuning_key"] == KEY_STD
    assert res["tuning_warnings"] == []
    assert options["tuning_source"] == "baseline"
    assert options["tuning_key"] == KEY_STD
    args = call["args"]
    assert args[args.index("--batch-size") + 1] == "512"
    assert args[args.index("--ubatch-size") + 1] == "128"
    assert args[args.index("--threads") + 1] == "4"
    assert args[args.index("--ctx-size") + 1] == "262144"
    assert args[args.index("-ngl") + 1] == "all"
    assert "--mmproj" not in args
    assert "--jinja" in args and "--metrics" in args and "--no-webui" in args
    assert call["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert call["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert trim_calls == []

    # 2) Manual profile overrides baseline values.
    tuning.save_manual_profile(
        KEY_STD, target, {"batch": 1024, "ubatch": 256, "threads": 8}, hardware=HW)
    res, options, call = _start_standard(calls, quant="Q4_K_M")
    assert res["ok"], res
    assert res["batch"] == 1024 and res["ubatch"] == 256 and res["threads"] == 8
    assert res["tuning_source"] == "manual"
    assert res["tuning_warnings"] == []
    args = call["args"]
    assert args[args.index("--batch-size") + 1] == "1024"
    assert args[args.index("--ubatch-size") + 1] == "256"
    assert args[args.index("--threads") + 1] == "8"

    # 3) Manual profile created on other hardware still applies, with warning.
    tuning.save_manual_profile(
        KEY_STD, target, {"batch": 768, "ubatch": 192, "threads": 6},
        hardware={"fingerprint": "other-hw"},
    )
    res, options, call = _start_standard(calls, quant="Q4_K_M")
    assert res["ok"], res
    assert res["batch"] == 768 and res["ubatch"] == 192 and res["threads"] == 6
    assert res["tuning_source"] == "manual"
    assert any("different hardware" in w and "applying anyway" in w
               for w in res["tuning_warnings"])
    assert options["tuning_warnings"] == res["tuning_warnings"]

    # 4) Remove manual: matching auto profile applies.
    tuning.reset_profile(KEY_STD, which="manual")
    artifacts = tuner.prepare_target(target, hardware=HW)["artifacts"]
    tuning.save_auto_profile(
        KEY_STD, target, {"batch": 1024, "ubatch": 256, "threads": 8},
        {"decode_tok_s_avg": 41.5, "decode_tok_s_min": 39.0},
        HW, artifacts, mode="quick",
    )
    res, options, call = _start_standard(calls, quant="Q4_K_M")
    assert res["ok"], res
    assert res["batch"] == 1024 and res["ubatch"] == 256 and res["threads"] == 8
    assert res["tuning_source"] == "auto"
    assert res["tuning_warnings"] == []
    assert options["tuning_source"] == "auto"

    # 5) Auto measured on other hardware is ignored -> baseline + warning.
    tuning.save_auto_profile(
        KEY_STD, target, {"batch": 2048, "ubatch": 512, "threads": 8},
        {"decode_tok_s_avg": 45.0}, {"fingerprint": "other-hw"}, artifacts,
    )
    res, options, call = _start_standard(calls, quant="Q4_K_M")
    assert res["ok"], res
    assert res["batch"] == 512 and res["ubatch"] == 128 and res["threads"] == 4
    assert res["tuning_source"] == "baseline"
    assert any("auto profile was measured on different hardware" in w
               for w in res["tuning_warnings"])

    # 6) Auto measured with different model/engine artifacts is ignored too.
    tuning.save_auto_profile(
        KEY_STD, target, {"batch": 2048, "ubatch": 512, "threads": 8},
        {"decode_tok_s_avg": 45.0}, HW, {"fingerprint": "other-artifacts"},
    )
    res, options, call = _start_standard(calls, quant="Q4_K_M")
    assert res["ok"], res
    assert res["batch"] == 512 and res["tuning_source"] == "baseline"
    assert any("different model/engine files" in w for w in res["tuning_warnings"])

    # 7) Invalid manual falls through to matching auto (or baseline).
    tuning.save_auto_profile(
        KEY_STD, target, {"batch": 1024, "ubatch": 256, "threads": 8},
        {"decode_tok_s_avg": 41.5}, HW, artifacts,
    )
    store = tuning.load_store()
    store["profiles"][KEY_STD]["manual"] = {
        "config": {"batch": 0}, "hardware_fingerprint": "hw-gui",
    }
    tuning.save_store(store)
    res, options, call = _start_standard(calls, quant="Q4_K_M")
    assert res["ok"], res
    assert res["tuning_source"] == "auto"
    assert res["batch"] == 1024 and res["ubatch"] == 256 and res["threads"] == 8
    assert any("manual profile config is invalid" in w for w in res["tuning_warnings"])


# ---------------------------------------------------------------------------
# custom tuning targets
# ---------------------------------------------------------------------------
def test_tuning_payload_includes_custom_targets_and_entries():
    target = tuning.target_from_key(KEY_CUSTOM, kind="standard")
    target["title"] = "Custom Target"
    stored = tuning.add_custom_target(target)
    assert stored["key"] == KEY_CUSTOM

    payload = gui.tuning_payload()
    assert [t["key"] for t in payload["custom_targets"]] == [KEY_CUSTOM]
    assert payload["custom_targets"][0]["title"] == "Custom Target"
    info = payload["entries"][KEY_CUSTOM]
    assert info["key"] == KEY_CUSTOM
    assert info["active_source"] == "baseline"
    assert info["target"]["model_id"] == "qwen3.5-4b"
    assert info["target"]["ctx"] == 131072
    assert info["config"]["batch"] == 512
    # Preset targets still present alongside custom targets.
    assert {KEY1, KEY2, KEY3, KEY_STD} <= set(payload["entries"])
    # A stored profile for the custom key is reflected in its entry.
    tuning.save_manual_profile(
        KEY_CUSTOM, target, {"batch": 768, "ubatch": 128, "threads": 6}, hardware=HW)
    info = gui.tuning_payload()["entries"][KEY_CUSTOM]
    assert info["active_source"] == "manual"
    assert info["config"]["batch"] == 768 and info["config"]["threads"] == 6


def test_add_and_remove_tuning_target_requests(monkeypatch):
    target = tuning.target_from_key(KEY_CUSTOM, kind="standard")
    res = gui.add_tuning_target_request({"target": target})
    assert res["ok"] is True
    assert res["target"]["key"] == KEY_CUSTOM
    assert res["target"]["kind"] == "standard"
    assert [t["key"] for t in res["custom_targets"]] == [KEY_CUSTOM]

    # Key-only body resolves through _target_from_body.
    res = gui.add_tuning_target_request({"key": KEY1})
    assert res["ok"] is True and res["target"]["key"] == KEY1
    assert [t["key"] for t in res["custom_targets"]] == [KEY_CUSTOM, KEY1]

    assert gui.add_tuning_target_request({}) == {"ok": False, "error": "target is required"}
    res = gui.add_tuning_target_request({"target": {"model_id": "nope-model-xyz"}})
    assert res["ok"] is False and "unknown model/profile" in res["error"]
    orig_add = gui.tuning_mod.add_custom_target
    monkeypatch.setattr(gui.tuning_mod, "add_custom_target",
                        lambda target: (_ for _ in ()).throw(ValueError("bad target")))
    assert gui.add_tuning_target_request({"target": target}) == {
        "ok": False, "error": "bad target"}
    monkeypatch.setattr(gui.tuning_mod, "add_custom_target",
                        lambda target: (_ for _ in ()).throw(RuntimeError("disk full")))
    assert gui.add_tuning_target_request({"target": target}) == {
        "ok": False, "error": "failed to save tuning target: disk full"}
    monkeypatch.setattr(gui.tuning_mod, "add_custom_target", orig_add)
    # Ensure fixture store is clean for the next assertions.
    tuning.remove_custom_target(KEY_CUSTOM)
    tuning.remove_custom_target(KEY1)
    tuning.add_custom_target(target)

    res = gui.remove_tuning_target_request({"key": KEY_CUSTOM})
    assert res == {
        "ok": True, "key": KEY_CUSTOM, "removed": True, "custom_targets": [],
    }
    res = gui.remove_tuning_target_request({"key": KEY_CUSTOM})
    assert res["ok"] is True and res["removed"] is False
    assert gui.remove_tuning_target_request({}) == {"ok": False, "error": "key is required"}
    monkeypatch.setattr(gui.tuning_mod, "remove_custom_target",
                        lambda key: (_ for _ in ()).throw(RuntimeError("boom")))
    assert gui.remove_tuning_target_request({"key": KEY_CUSTOM}) == {
        "ok": False, "error": "failed to remove tuning target: boom"}


def test_http_post_tuning_target_routes():
    target = tuning.target_from_key(KEY_CUSTOM, kind="standard")
    harness = _HandlerHarness("/api/tuning/target/add", {"target": target})
    harness.do_POST()
    status, data = harness.responses[-1]
    assert status == 200 and data["ok"] is True
    assert data["target"]["key"] == KEY_CUSTOM
    assert [t["key"] for t in data["custom_targets"]] == [KEY_CUSTOM]

    harness = _HandlerHarness("/api/tuning/target/add", {})
    harness.do_POST()
    assert harness.responses[-1] == (400, {"ok": False, "error": "target is required"})

    harness = _HandlerHarness("/api/tuning/target/remove", {"key": KEY_CUSTOM})
    harness.do_POST()
    status, data = harness.responses[-1]
    assert status == 200 and data["ok"] is True and data["removed"] is True
    assert data["custom_targets"] == []

    harness = _HandlerHarness("/api/tuning/target/remove", {})
    harness.do_POST()
    assert harness.responses[-1] == (400, {"ok": False, "error": "key is required"})
