import argparse
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import tune  # noqa: E402
import hikari.tuner as tuner  # noqa: E402
import hikari.tuning as tuning  # noqa: E402

KEY1 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072"
KEY2 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-off|ctx131072"
KEY_STD = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144"
HW = {
    "fingerprint": "hw-cli",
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
    "title": "Qwen4 IQ2_XXS loop1 Vision ON",
    "key": KEY1,
    "message": "done",
    "finished_at": "2026-12-29T12:00:00+09:00",
    "best": {
        "index": 2,
        "metrics": {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3},
        "config": {"batch": 4096},
    },
    "saved": True,
    "log_dir": "logs/tuning/job-1",
}


@pytest.fixture(autouse=True)
def _isolate_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "detect_hardware", lambda force=False: dict(HW))
    monkeypatch.setattr(tuner, "logs_root", lambda: tmp_path / "tuning_logs")
    tuner.reset_job_for_tests()
    yield
    tuner.reset_job_for_tests()


class _Resp:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code

    def json(self):
        return self._data


class _FakeStdin:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty


def _args(**kw):
    base = {
        "preset": "", "key": "", "model": "", "quant": "",
        "loop": None, "vision": None, "ctx": None,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def _seed_profiles():
    t1 = tune.build_target(_args(preset="1"))
    ts = tune.build_target(_args(preset="4"))
    t2 = tune.build_target(_args(preset="2"))
    art1 = tuner.prepare_target(t1, hardware=HW)["artifacts"]
    arts = tuner.prepare_target(ts, hardware=HW)["artifacts"]
    art2 = tuner.prepare_target(t2, hardware=HW)["artifacts"]
    tuning.save_manual_profile(KEY1, t1, {"cache_mib": 2048, "batch": 1024, "ubatch": 512},
                               metrics={"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3},
                               hardware=HW)
    tuning.save_auto_profile(
        KEY1, t1, {"cache_mib": 3072, "batch": 2048, "ubatch": 1024},
        {"decode_tok_s_avg": 60.0, "decode_tok_s_min": 55.0},
        HW, art1, path=None,
    )
    tuning.save_manual_profile(KEY_STD, ts, {"batch": 256, "ubatch": 64, "threads": 2},
                               hardware=HW)
    tuning.save_auto_profile(
        KEY_STD, ts, {"batch": 1024, "ubatch": 256, "threads": 8},
        {"decode_tok_s_avg": 30.0, "decode_tok_s_min": 28.0},
        HW, arts,
    )
    tuning.save_auto_profile(
        KEY2, t2, {"cache_mib": 1792, "batch": 1024, "ubatch": 512},
        {"decode_tok_s_avg": 50.0, "decode_tok_s_min": 45.0},
        HW, art2,
    )


# ---------------------------------------------------------------------------
# target selection
# ---------------------------------------------------------------------------
def test_build_target_variants_and_errors():
    target = tune.build_target(_args(preset="1"))
    assert target["key"] == KEY1
    assert target["title"] == "Qwen4 IQ2_XXS loop1 Vision ON"

    assert tune.build_target(_args(preset="2"))["key"] == KEY2
    assert tune.build_target(_args(preset="qwen3.5"))["key"] == KEY_STD
    assert tune.build_target(_args(preset=KEY_STD))["key"] == KEY_STD

    with pytest.raises(ValueError, match="ambiguous"):
        tune.build_target(_args(preset="Qwen4"))
    with pytest.raises(ValueError, match="out of range"):
        tune.build_target(_args(preset="99"))
    with pytest.raises(ValueError, match="unknown preset"):
        tune.build_target(_args(preset="does-not-exist"))

    by_key = tune.build_target(_args(key=KEY_STD))
    assert by_key["key"] == KEY_STD and by_key["kind"] == "standard"
    custom_key = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx131072"
    exact = tune.build_target(_args(key=custom_key))
    assert exact["key"] == custom_key and exact["ctx"] == 131072
    with pytest.raises(ValueError, match="invalid tuning profile key"):
        tune.build_target(_args(key="bad-key"))

    by_model = tune.build_target(_args(
        model="qwen4-35b-a3b", quant="IQ1_S", loop=2, vision="on", ctx=65536,
    ))
    assert by_model["key"] == "qwen4-35b-a3b|IQ1_S|loop2|vision-on|ctx65536"
    with pytest.raises(ValueError, match="unknown model/profile"):
        tune.build_target(_args(model="nope-model-xyz"))

    with pytest.raises(ValueError, match="target is required"):
        tune.build_target(_args())
    assert tune.build_target(_args(), required=False) is None


def test_helpers_apply_sets_config_arg_and_metrics_brief(tmp_path, monkeypatch, capsys):
    assert tune._parse_set_value("true") is True
    assert tune._parse_set_value("123") == 123
    assert tune._parse_set_value("[1, 2]") == [1, 2]
    assert tune._parse_set_value("hello") == "hello"

    cfg = tune._apply_sets({"env": "broken"}, ["env.LLAMA_X=on", "trim.mode=after_load",
                                                "trim.above_mb=7500"])
    assert cfg == {
        "env": {"LLAMA_X": "on"},
        "trim": {"mode": "after_load", "above_mb": 7500},
    }
    with pytest.raises(ValueError, match="bad --set"):
        tune._apply_sets({}, ["novalue"])
    with pytest.raises(ValueError, match="bad --set"):
        tune._apply_sets({}, ["=1"])

    path = tmp_path / "manual.json"
    path.write_text('{"batch": 512}', encoding="utf-8")
    assert tune._read_config_arg("@%s" % path) == {"batch": 512}
    assert tune._read_config_arg(str(path)) == {"batch": 512}
    assert tune._read_config_arg('{"ubatch": 128}') == {"ubatch": 128}
    with pytest.raises(ValueError, match="invalid JSON config"):
        tune._read_config_arg("{broken")
    with pytest.raises(ValueError, match="config JSON must be an object"):
        tune._read_config_arg("[1, 2]")

    monkeypatch.setattr(sys, "stdin", io.StringIO('{"threads": 3}'))
    assert tune._read_config_arg("-") == {"threads": 3}

    assert tune._metric_brief(None) == ""
    assert tune._metric_brief({}) == ""
    assert tune._metric_brief({"decode_tok_s_avg": 62.346, "decode_tok_s_min": 57.0}) == (
        "62.35 tok/s (min 57.00)"
    )
    assert tune._metric_brief({"decode_tok_s_avg": 62.346}) == "62.35 tok/s"
    assert tune._source_label("weird") == "weird"
    assert tune._source_label("") == "baseline"
    assert "hw-cli" in tune._hardware_line(HW)
    assert "RTX 2080 SUPER" in tune._hardware_line(HW)

    tune._print_job_summary({"state": "cancelled"})
    out = capsys.readouterr().out
    assert "state     : cancelled" in out

    tune._print_job_summary({
        "state": "error", "mode": "full", "target": {"title": "Target T"},
        "key": KEY1, "message": "boom", "error": "failed", "saved": False,
    })
    out = capsys.readouterr().out
    assert "target    : Target T" in out
    assert "message   : boom" in out
    assert "saved     : no" in out
    assert "error     : failed" in out


# ---------------------------------------------------------------------------
# list / show / status / last
# ---------------------------------------------------------------------------
def test_cli_list_and_show(capsys, monkeypatch):
    assert tune.main(["list"]) == 0
    out = capsys.readouterr().out
    assert f"tuning.json: {tuning.tuning_path()} (missing)" in out
    assert "hw-cli" in out and "4. Qwen3.5 4B Q4_K_M ctx262144" in out
    assert "active=baseline" in out

    assert tune.main(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exists"] is False
    assert [t["key"] for t in payload["targets"]] == [
        KEY1, KEY2,
        "qwen4-35b-a3b|IQ1_S|loop3|vision-off|ctx131072",
        KEY_STD,
    ]
    assert payload["last_run"] is None
    assert set(payload["entries"]) >= {KEY1, KEY2, KEY_STD}

    assert tune.main(["show", "--preset", "1"]) == 0
    out = capsys.readouterr().out
    assert "source : baseline" in out
    assert "config :" in out and '"cache_mib": 3584' in out

    assert tune.main(["show", "--preset", "4", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["key"] == KEY_STD
    assert payload["active_source"] == "baseline"
    assert payload["config"] == {"batch": 512, "ubatch": 128, "threads": 4}

    # Seeded manual + auto + last_run, including a non-preset stored profile.
    _seed_profiles()
    logs = tuner.logs_root()
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "last_run.json").write_text(json.dumps(LAST_RUN), encoding="utf-8")

    assert tune.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "active=manual" in out
    assert "auto=yes" in out and "manual=yes" in out
    assert "manual_avg=64.20 tok/s (min 58.30)" in out
    assert "last run:" in out and "best: #2 64.20 tok/s (min 58.30)" in out

    assert tune.main(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["last_run"]["id"] == "job-1"
    assert payload["entries"][KEY1]["active_source"] == "manual"

    assert tune.main(["show", "--preset", "1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["active_source"] == "manual"
    assert payload["config"]["cache_mib"] == 2048
    assert payload["config"]["batch"] == 1024
    assert payload["metrics"] == {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3}

    assert tune.main(["show", "--preset", "2", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["active_source"] == "auto"
    assert payload["config"]["cache_mib"] == 1792
    assert payload["metrics"]["decode_tok_s_avg"] == 50.0

    assert tune.main(["show", "--preset", "99"]) == 2
    assert "out of range" in capsys.readouterr().err

    monkeypatch.setattr(tuner, "prepare_target", lambda *a, **k: (_ for _ in ()).throw(
        ValueError("missing required files: x")))
    assert tune.main(["show", "--preset", "1"]) == 1
    assert "preflight failed" in capsys.readouterr().err


def test_kind_by_key_fallback_and_entries():
    custom_std = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx131072"
    custom_q4 = "qwen4-35b-a3b|IQ1_S|loop2|vision-off|ctx65536"
    tuning.save_store({
        "version": 1,
        "profiles": {
            custom_std: {"manual": {"config": {"batch": 128}}},
            custom_q4: {"manual": {"config": {"batch": 256}}},
        },
    })
    presets = tuner.scoped_presets()
    kinds = tune._kind_by_key(presets)
    assert kinds[KEY1] == "qwen4"
    assert kinds[KEY_STD] == "standard"
    assert kinds[custom_std] == "standard"
    assert kinds[custom_q4] == "qwen4"

    entries = tune._entries(HW, presets)
    assert custom_std in entries
    assert entries[custom_std]["active_source"] == "manual"
    assert KEY1 in entries  # preset with no stored profile still gets an entry


def test_cli_manual_set_config_dryrun_show_and_metrics(tmp_path, monkeypatch, capsys):
    assert tune.main(["manual", "--preset", "1", "--show"]) == 0
    out = capsys.readouterr().out
    assert "source : baseline" in out and "manual : (none)" in out

    assert tune.main(["manual", "--preset", "1", "--show", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["key"] == KEY1
    assert payload["manual"] is None and payload["manual_config"] is None

    assert tune.main(["manual", "--preset", "1"]) == 2
    assert "nothing to change" in capsys.readouterr().err

    assert tune.main(["manual", "--preset", "1", "--set", "cache_mib=4608",
                      "--set", "env.LLAMA_X=on", "--set", "layer_major=true",
                      "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry-run: manual config not saved" in out
    assert not tuning.tuning_path().exists()

    assert tune.main(["manual", "--preset", "1", "--set", "cache_mib=4608",
                      "--set", "env.LLAMA_X=on", "--set", "layer_major=true",
                      "--set", "trim.mode=after_load", "--set", "trim.above_mb=7500",
                      "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["key"] == KEY1
    store = tuning.load_store()
    manual = store["profiles"][KEY1]["manual"]
    assert manual["config"]["cache_mib"] == 4608
    assert manual["config"]["env"] == {"LLAMA_X": "on"}
    assert manual["config"]["layer_major"] is True
    assert manual["config"]["trim"] == {"mode": "after_load", "above_mb": 7500}

    assert tune.main(["manual", "--preset", "1", "--show", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["active_source"] == "manual"
    assert payload["manual_config"] == manual["config"]

    config_file = tmp_path / "manual.json"
    config_file.write_text(json.dumps({"cache_mib": 2048, "batch": 512, "ubatch": 256}),
                           encoding="utf-8")
    assert tune.main(["manual", "--preset", "1", "--config", "@%s" % config_file]) == 0
    out = capsys.readouterr().out
    assert f"saved manual profile: {KEY1}" in out
    cfg = tuning.load_store()["profiles"][KEY1]["manual"]["config"]
    assert cfg == {"cache_mib": 2048, "batch": 512, "ubatch": 256}

    monkeypatch.setattr(sys, "stdin", io.StringIO('{"batch": 300}'))
    assert tune.main(["manual", "--preset", "1", "--config", "-",
                      "--set", "ubatch=100"]) == 0
    capsys.readouterr()
    cfg = tuning.load_store()["profiles"][KEY1]["manual"]["config"]
    assert cfg == {"batch": 300, "ubatch": 100}

    # --from-active uses the resolved manual config, then applies sets.
    assert tune.main(["manual", "--preset", "1", "--from-active",
                      "--set", "threads=6"]) == 0
    capsys.readouterr()
    cfg = tuning.load_store()["profiles"][KEY1]["manual"]["config"]
    assert cfg == {"batch": 300, "ubatch": 100, "threads": 6}

    # --from-active with no active profile starts from the portable baseline.
    assert tune.main(["manual", "--preset", "3", "--from-active",
                      "--set", "threads=6"]) == 0
    capsys.readouterr()
    key3 = "qwen4-35b-a3b|IQ1_S|loop3|vision-off|ctx131072"
    cfg3 = tuning.load_store()["profiles"][key3]["manual"]["config"]
    assert cfg3["threads"] == 6
    assert cfg3["cache_mib"] == 3584
    assert cfg3["batch"] == 4096 and cfg3["ubatch"] == 4096

    # Invalid / malformed input returns 2 and leaves the store intact.
    before = tuning.tuning_path().read_text(encoding="utf-8")
    assert tune.main(["manual", "--preset", "1", "--set", "baditem"]) == 2
    assert "bad --set" in capsys.readouterr().err
    assert tune.main(["manual", "--preset", "1", "--set", "cache_mib=notint"]) == 2
    assert "invalid config:" in capsys.readouterr().err
    assert tune.main(["manual", "--preset", "1", "--config", "[]"]) == 2
    assert "config JSON must be an object" in capsys.readouterr().err
    assert tune.main(["manual", "--preset", "1", "--set", "ubatch=999999",
                      "--set", "batch=512"]) == 2
    assert "ubatch must be <= batch" in capsys.readouterr().err
    assert tune.main(["manual"]) == 2
    assert "target is required" in capsys.readouterr().err
    assert tuning.tuning_path().read_text(encoding="utf-8") == before

    # Metrics are preserved only when the config is unchanged; explicit
    # metrics override whatever was stored.
    target = tune.build_target(_args(preset="1"))
    cfg = {"cache_mib": 4096, "batch": 2048, "ubatch": 1024, "threads": 6}
    tuning.save_manual_profile(KEY1, target, cfg,
                               metrics={"decode_tok_s_avg": 61.25}, hardware=HW)
    assert tune.main(["manual", "--preset", "1", "--set", "cache_mib=4096",
                      "--set", "batch=2048", "--set", "ubatch=1024",
                      "--set", "threads=6"]) == 0
    capsys.readouterr()
    assert tuning.load_store()["profiles"][KEY1]["manual"]["metrics"] == {
        "decode_tok_s_avg": 61.25,
    }
    assert tune.main(["manual", "--preset", "1", "--set", "batch=1024",
                      "--set", "ubatch=512"]) == 0
    capsys.readouterr()
    manual = tuning.load_store()["profiles"][KEY1]["manual"]
    assert manual["metrics"] is None
    assert manual["config"]["batch"] == 1024 and manual["config"]["ubatch"] == 512


def test_cli_reset_status_last_cancel(capsys, monkeypatch):
    _seed_profiles()

    assert tune.main(["reset", "--preset", "1", "--which", "manual", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ok": True, "key": KEY1, "which": "manual", "changed": True}
    store = tuning.load_store()
    assert "manual" not in store["profiles"][KEY1]
    assert "auto" in store["profiles"][KEY1]

    assert tune.main(["reset", "--preset", "1", "--which", "auto"]) == 0
    out = capsys.readouterr().out
    assert f"reset {KEY1} (auto)" in out
    assert KEY1 not in tuning.load_store()["profiles"]

    assert tune.main(["reset", "--preset", "1", "--which", "manual"]) == 0
    assert "nothing to reset" in capsys.readouterr().out

    assert tune.main(["reset", "--preset", "99"]) == 2
    assert "out of range" in capsys.readouterr().err

    assert tune.cmd_reset(argparse.Namespace(
        which="bogus", all_auto=False, json=False, preset="1", key="",
        model="", quant="", loop=None, vision=None, ctx=None,
    )) == 2
    assert "--which must be manual, auto, or all" in capsys.readouterr().err

    # --all-auto removes every auto section but keeps manual profiles.
    assert tune.main(["reset", "--all-auto", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ok": True, "reset_auto": 2}
    store = tuning.load_store()
    assert set(store["profiles"]) == {KEY_STD}
    assert "manual" in store["profiles"][KEY_STD]
    assert "auto" not in store["profiles"][KEY_STD]
    assert tune.main(["reset", "--all-auto"]) == 0
    assert "removed auto profiles: 0" in capsys.readouterr().out

    # last: missing -> 1, then text + json.
    assert tune.main(["last"]) == 1
    assert "no tuning run recorded yet" in capsys.readouterr().err
    logs = tuner.logs_root()
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "last_run.json").write_text(json.dumps(LAST_RUN), encoding="utf-8")
    assert tune.main(["last"]) == 0
    out = capsys.readouterr().out
    assert "state     : done" in out
    assert "best      : #2 64.20 tok/s (min 58.30)" in out
    assert "saved     : yes" in out
    assert tune.main(["last", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == "job-1"
    (logs / "last_run.json").write_text("not json", encoding="utf-8")
    assert tune.main(["last"]) == 1
    capsys.readouterr()

    # status: idle with last run, then running job.
    assert tune.main(["status", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"status": {"running": False, "job": None}, "last_run": None}
    (logs / "last_run.json").write_text(json.dumps(LAST_RUN), encoding="utf-8")
    assert tune.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "running: no" in out and "last run:" in out
    monkeypatch.setattr(tuner, "status_payload", lambda: {
        "running": True,
        "job": {
            "state": "running", "stage": "screening", "message": "working",
            "total_screen": 8, "completed_screen": 3,
            "total_finalists": 3, "completed_finalists": 0,
            "log_dir": "logs/tuning/job-2", "current": {"detail": "cand"},
        },
    })
    assert tune.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "running: yes" in out
    assert "screen 3/8" in out and "finalists 0/3" in out
    assert "(cand)" in out and "log_dir: logs/tuning/job-2" in out

    # cancel: local via tuner.cancel_tuning.
    monkeypatch.setattr(tuner, "cancel_tuning", lambda: False)
    assert tune.main(["cancel"]) == 0
    assert "no running tuning job" in capsys.readouterr().out
    monkeypatch.setattr(tuner, "cancel_tuning", lambda: True)
    assert tune.main(["cancel", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["cancelled"] is True
    assert payload["running"] is True


def test_cli_api_status_and_cancel(monkeypatch, capsys):
    seen = []

    def fake_get(url, timeout=None):
        seen.append(("GET", url))
        return _Resp({"running": False, "job": None})

    monkeypatch.setattr(tune.requests, "get", fake_get)
    assert tune.main(["status", "--api", "http://127.0.0.1:8770", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == {"running": False, "job": None}
    assert seen == [("GET", "http://127.0.0.1:8770/api/tuning/status")]

    def fail_get(url, timeout=None):
        raise RuntimeError("down")

    monkeypatch.setattr(tune.requests, "get", fail_get)
    assert tune.main(["status", "--api", "http://127.0.0.1:8770"]) == 1
    assert "API request failed" in capsys.readouterr().err

    posts = []

    def fake_post(url, json=None, timeout=None):
        posts.append((url, json))
        return _Resp({"ok": True, "cancelled": True, "running": False, "job": None})

    monkeypatch.setattr(tune.requests, "post", fake_post)
    assert tune.main(["cancel", "--api", "http://127.0.0.1:8770/", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cancelled"] is True
    assert posts == [("http://127.0.0.1:8770/api/tuning/cancel", {})]

    def fail_post(url, json=None, timeout=None):
        raise RuntimeError("down")

    monkeypatch.setattr(tune.requests, "post", fail_post)
    assert tune.main(["cancel", "--api", "http://127.0.0.1:8770"]) == 1
    assert "API request failed" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# start
# ---------------------------------------------------------------------------
def test_cli_start_local_refuses_healthy_ports_and_watches_job(monkeypatch, capsys):
    started = []
    monkeypatch.setattr(tune, "_port_healthy", lambda port: port == tune.LLAMA_PORT)
    monkeypatch.setattr(tune.tuner, "start_tuning", lambda *a, **k: started.append((a, k)) or {
        "ok": True, "job": {"id": "never"}})
    assert tune.main(["start", "--preset", "1"]) == 2
    err = capsys.readouterr().err
    assert "already healthy" in err and str(tune.LLAMA_PORT) in err
    assert started == []

    monkeypatch.setattr(tune, "_port_healthy", lambda port: port == tune.OPENAI_PORT)
    assert tune.main(["start", "--preset", "1", "--mode", "full"]) == 2
    err = capsys.readouterr().err
    assert str(tune.OPENAI_PORT) in err
    assert started == []

    monkeypatch.setattr(tune, "_port_healthy", lambda port: False)
    monkeypatch.setattr(tune.tuner, "start_tuning", lambda *a, **k: {
        "ok": False, "error": "preflight failed: missing files"})
    assert tune.main(["start", "--preset", "1"]) == 1
    assert "start failed: preflight failed: missing files" in capsys.readouterr().err

    calls = []

    def fake_start(target, mode, **kwargs):
        calls.append((target, mode, kwargs))
        return {"ok": True, "job": {"id": "job-99"}}

    monkeypatch.setattr(tune.tuner, "start_tuning", fake_start)
    watched = []

    def fake_watch(fetch, cancel):
        watched.append((fetch, cancel))
        return {"state": "done", "mode": "full", "key": KEY1, "best": {
            "index": 1, "metrics": {"decode_tok_s_avg": 63.0}, "config": {"batch": 4096},
        }, "saved": True}

    monkeypatch.setattr(tune, "_watch_job", fake_watch)
    assert tune.main(["start", "--preset", "1", "--mode", "full",
                      "--max-candidates", "5", "--finalists", "2"]) == 0
    out = capsys.readouterr().out
    assert "tuning started: job-99 (full)" in out
    assert "best      : #1 63.00 tok/s" in out
    assert "saved     : yes" in out
    assert calls[0][1] == "full"
    assert calls[0][2] == {"max_candidates": 5, "finalists": 2}
    assert calls[0][0]["key"] == KEY1
    assert watched[0][0] is tuner.status_payload
    assert watched[0][1] is tuner.cancel_tuning

    monkeypatch.setattr(tune, "_watch_job", lambda fetch, cancel: {"state": "cancelled"})
    assert tune.main(["start", "--preset", "1"]) == 1
    assert "state     : cancelled" in capsys.readouterr().out

    assert tune.main(["start", "--preset", "99"]) == 2
    assert "out of range" in capsys.readouterr().err


def test_cli_start_via_api_confirmation_paths(monkeypatch, capsys):
    posts = []
    gets = []

    def install_post(responses):
        def fake_post(url, json=None, timeout=None):
            posts.append((url, dict(json or {})))
            idx = min(len(posts) - 1, len(responses) - 1)
            data = responses[idx]
            if isinstance(data, Exception):
                raise data
            return _Resp(data)
        monkeypatch.setattr(tune.requests, "post", fake_post)

    def fake_get(url, timeout=None):
        gets.append(url)
        return _Resp({"running": False, "job": {
            "state": "done", "mode": "full", "key": KEY1,
            "best": {"index": 0, "metrics": {"decode_tok_s_avg": 64.0},
                     "config": {"batch": 4096}},
            "saved": True, "log_dir": "logs/tuning/j1",
        }})

    monkeypatch.setattr(tune.requests, "get", fake_get)

    # Non-TTY: needs_confirmation becomes an error, no retry.
    install_post([{"ok": False, "needs_confirmation": True}])
    monkeypatch.setattr(tune.sys, "stdin", _FakeStdin(False))
    assert tune.main(["start", "--preset", "1", "--mode", "full",
                      "--max-candidates", "5", "--finalists", "2",
                      "--api", "http://127.0.0.1:8770"]) == 2
    assert "a model is loaded; stop it first or pass --yes" in capsys.readouterr().err
    assert len(posts) == 1
    url, body = posts[0]
    assert url == "http://127.0.0.1:8770/api/tuning/start"
    assert body["target"]["key"] == KEY1
    assert body["mode"] == "full"
    assert body["max_candidates"] == 5 and body["finalists"] == 2
    assert "confirm_stop" not in body

    # TTY "no" cancels.
    posts.clear()
    install_post([{"ok": False, "needs_confirmation": True}])
    monkeypatch.setattr(tune.sys, "stdin", _FakeStdin(True))
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert tune.main(["start", "--preset", "1", "--api", "http://127.0.0.1:8770"]) == 2
    assert "cancelled" in capsys.readouterr().out
    assert len(posts) == 1

    # TTY yes retries with confirm_stop and watches the job.
    posts.clear()
    gets.clear()
    install_post([
        {"ok": False, "needs_confirmation": True},
        {"ok": True, "job": {"id": "j1"}},
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert tune.main(["start", "--preset", "1", "--mode", "full",
                      "--api", "http://127.0.0.1:8770"]) == 0
    out = capsys.readouterr().out
    assert len(posts) == 2
    assert "confirm_stop" not in posts[0][1]
    assert posts[1][1]["confirm_stop"] is True
    assert "tuning started: j1 (full)" in out
    assert "best      : #0 64.00 tok/s" in out
    assert gets and gets[0].endswith("/api/tuning/status")

    # --yes confirms immediately without prompting.
    posts.clear()
    install_post([{"ok": True, "job": {"id": "j2"}}])
    assert tune.main(["start", "--preset", "1", "--yes",
                      "--api", "http://127.0.0.1:8770"]) == 0
    capsys.readouterr()
    assert len(posts) == 1 and posts[0][1]["confirm_stop"] is True

    # Non-confirmation failure returns 1 with the server error.
    posts.clear()
    install_post([{"ok": False, "error": "a tuning job is already running"}])
    assert tune.main(["start", "--preset", "1", "--yes",
                      "--api", "http://127.0.0.1:8770"]) == 1
    assert "start failed: a tuning job is already running" in capsys.readouterr().err

    # API transport failures.
    posts.clear()
    install_post([RuntimeError("connection refused")])
    assert tune.main(["start", "--preset", "1", "--api", "http://127.0.0.1:8770"]) == 1
    assert "API request failed" in capsys.readouterr().err

    posts.clear()
    install_post([
        {"ok": False, "needs_confirmation": True},
        RuntimeError("second failure"),
    ])
    monkeypatch.setattr(tune.sys, "stdin", _FakeStdin(True))
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert tune.main(["start", "--preset", "1", "--api", "http://127.0.0.1:8770"]) == 1
    assert "API request failed" in capsys.readouterr().err

    # EOF while prompting is treated as "no".
    posts.clear()
    install_post([{"ok": False, "needs_confirmation": True}])

    def eof_input(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof_input)
    assert tune.main(["start", "--preset", "1", "--api", "http://127.0.0.1:8770"]) == 2
    assert "cancelled" in capsys.readouterr().out


def test_cli_start_search_variants_and_levels(monkeypatch, capsys):
    monkeypatch.setattr(tune, "_port_healthy", lambda port: False)
    calls = []

    def fake_start(target, mode, **kwargs):
        calls.append((target, mode, kwargs))
        return {"ok": True, "job": {"id": "job-v"}}

    monkeypatch.setattr(tune.tuner, "start_tuning", fake_start)
    job = {
        "state": "done",
        "mode": "light",
        "saved": True,
        "search_variants": True,
        "best": {"index": 1, "metrics": {"decode_tok_s_avg": 61.0},
                 "config": {"batch": 1024}},
        "best_key": "qwen4-35b-a3b|IQ1_S|loop1|vision-on|ctx65536",
        "best_target": {"quant": "IQ1_S", "ctx": 65536,
                        "key": "qwen4-35b-a3b|IQ1_S|loop1|vision-on|ctx65536"},
    }
    monkeypatch.setattr(tune, "_watch_job", lambda fetch, cancel: job)
    assert tune.main(["start", "--preset", "1", "--mode", "light",
                      "--search-variants", "--name", "CLI Tune"]) == 0
    out = capsys.readouterr().out
    assert calls[0][1] == "light"
    assert calls[0][2] == {
        "max_candidates": None, "finalists": None,
        "search_variants": True, "name": "CLI Tune",
    }
    assert "best target: IQ1_S / ctx65536" in out
    assert "best      : #1 61.00 tok/s" in out

    # Default mode is medium; --find-ctx-quant is an alias for --search-variants.
    posts = []
    gets = []

    def fake_post(url, json=None, timeout=None):
        posts.append((url, dict(json or {})))
        return _Resp({"ok": True, "job": {"id": "job-api"}})

    def fake_get(url, timeout=None):
        gets.append(url)
        return _Resp({"running": False, "job": dict(job)})

    monkeypatch.setattr(tune.requests, "post", fake_post)
    monkeypatch.setattr(tune.requests, "get", fake_get)
    assert tune.main(["start", "--preset", "1", "--find-ctx-quant",
                      "--name", "API Tune",
                      "--api", "http://127.0.0.1:8770"]) == 0
    out = capsys.readouterr().out
    body = posts[0][1]
    assert body["mode"] == "medium"
    assert body["search_variants"] is True
    assert body["name"] == "API Tune"
    assert "tuning started: job-api (medium)" in out
    assert "best target: IQ1_S / ctx65536" in out


def test_watch_job_progress_dedupe_and_ctrl_c(monkeypatch, capsys):
    statuses = [
        {"running": True, "job": {"state": "running", "stage": "screening",
                                  "message": "same"}},
        {"running": True, "job": {"state": "running", "stage": "screening",
                                  "message": "same"}},
        {"running": False, "job": {"state": "done", "mode": "quick"}},
    ]
    sleeps = []
    monkeypatch.setattr(tune.time, "sleep", lambda s: sleeps.append(s))
    job = tune._watch_job(lambda: statuses.pop(0), lambda: None)
    assert job["state"] == "done"
    out = capsys.readouterr().out
    assert out.count("[running] screening") == 1
    assert "[done]" in out
    assert sleeps == [1.0, 1.0] or sleeps == [1.0, 1.0, 1.0]  # loop status sequence

    # Empty status with no job ends immediately.
    monkeypatch.setattr(tune.time, "sleep", lambda s: None)
    assert tune._watch_job(lambda: {"running": False}, lambda: None) == {}

    # Ctrl+C requests cancellation and waits for the job to stop.
    state = {"n": 0, "cancel": 0}

    def fetch():
        state["n"] += 1
        if state["n"] == 1:
            raise KeyboardInterrupt
        return {"running": False, "job": {"state": "cancelled"}}

    def cancel():
        state["cancel"] += 1

    job = tune._watch_job(fetch, cancel)
    assert state["cancel"] == 1
    assert job == {"state": "cancelled"}
    assert "cancelling..." in capsys.readouterr().err

    # Cancel failure is reported, not raised.
    state2 = {"n": 0}

    def fetch2():
        state2["n"] += 1
        if state2["n"] == 1:
            raise KeyboardInterrupt
        return {"running": False, "job": {"state": "cancelled"}}

    def bad_cancel():
        raise RuntimeError("boom")

    job = tune._watch_job(fetch2, bad_cancel)
    assert job["state"] == "cancelled"
    assert "cancel failed: boom" in capsys.readouterr().err
