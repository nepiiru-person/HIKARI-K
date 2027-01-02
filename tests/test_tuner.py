import json
import threading
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest
import requests

import hikari.launch as launch
import hikari.model_registry as model_registry
import hikari.profiles as profiles_mod
import hikari.tuner as tuner
import hikari.tuning as tuning

KEY = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072"
STD_KEY = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144"
HW = {
    "fingerprint": "hw-job",
    "os": "Windows", "machine": "AMD64", "cpu": "Test CPU",
    "cpu_threads": 8, "ram_total_gb": 16.0,
    "gpus": [
        {"index": 0, "name": "RTX 2080 SUPER", "vram_total_mib": 8192,
         "vram_free_mib": 7000},
        {"index": 1, "name": "GTX 1650", "vram_total_mib": 4096,
         "vram_free_mib": 3000},
    ],
}
BASELINE_Q4 = {
    "cache_mib": 3584, "batch": 4096, "ubatch": 4096, "threads": 8,
    "device": "CUDA0", "mmproj_device": "CPU", "layer_major": False,
    "kv_resident": 8192,
    "env": {"LLAMA_QSA_COMPACT_INDEXER": "1", "GGML_CUDA_KV_RESIDENT_GATHER": "1"},
    "trim": {"mode": "continuous", "above_mb": 5000.0},
    "warmup": {"enabled": False, "max_tokens": 64},
}
FIXED_TRIM = {
    "mode": "after_load", "above_mb": 7500.0, "emergency_mb": 10000.0,
    "emergency_interval_s": 2.0, "emergency_cooldown_s": 30.0,
}
FIXED_WARMUP = {"enabled": True, "max_tokens": 64}
ART = {"fingerprint": "art-job", "files": {}}


@pytest.fixture(autouse=True)
def _isolate_tuner(tmp_path, monkeypatch):
    monkeypatch.setattr(tuner, "logs_root", lambda: tmp_path / "tuning_logs")
    tuner.reset_job_for_tests()
    yield
    tuner.reset_job_for_tests()


def _q4_target(**over):
    target = {
        "key": KEY,
        "model_id": "qwen4-35b-a3b",
        "quant": "IQ2_XXS",
        "loop": 1,
        "vision": True,
        "ctx": 131072,
        "kind": "qwen4",
        "title": "Test Qwen4",
    }
    target.update(over)
    return target


def _std_target(**over):
    target = {
        "key": STD_KEY,
        "model_id": "qwen3.5-4b",
        "quant": "Q4_K_M",
        "loop": 1,
        "vision": False,
        "ctx": 262144,
        "kind": "standard",
        "title": "Test Qwen3.5",
    }
    target.update(over)
    return target


def _prepared(target=None, **over):
    target = target or _q4_target()
    prepared = {
        "target": deepcopy(target),
        "key": target["key"],
        "kind": target.get("kind", "qwen4"),
        "title": target.get("title", "Prepared"),
        "hardware": deepcopy(HW),
        "baseline": deepcopy(BASELINE_Q4),
        "baseline_portable": deepcopy(BASELINE_Q4),
        "fixed_trim": deepcopy(FIXED_TRIM),
        "fixed_warmup": deepcopy(FIXED_WARMUP),
        "artifacts": deepcopy(ART),
        "warnings": [],
    }
    prepared.update(over)
    return prepared


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------
def test_scoped_presets_and_scope_check():
    presets = tuner.scoped_presets()
    assert [p["title"] for p in presets] == [
        "Qwen4 IQ2_XXS loop1 Vision ON",
        "Qwen4 IQ2_XXS loop1 Vision OFF",
        "Qwen4 IQ1_S loop3 text-only",
        "Qwen3.5 4B Q4_K_M ctx262144",
    ]
    assert [p["key"] for p in presets] == [
        KEY,
        "qwen4-35b-a3b|IQ2_XXS|loop1|vision-off|ctx131072",
        "qwen4-35b-a3b|IQ1_S|loop3|vision-off|ctx131072",
        STD_KEY,
    ]
    assert [p["kind"] for p in presets] == ["qwen4", "qwen4", "qwen4", "standard"]
    assert all(p.get("scoped") is True for p in presets)
    assert tuner.is_scoped_target(presets[0]) is True
    assert tuner.is_scoped_target(presets[3]) is True
    assert tuner.is_scoped_target({"key": "other"}) is False


def test_resolve_target_normalization_and_errors():
    default = tuner.resolve_target(None)
    assert default["model_id"] == "qwen4-35b-a3b"
    assert default["kind"] == "qwen4"
    assert default["quant"] == "IQ2_XXS"
    assert default["loop"] == 3
    assert default["vision"] is True
    assert default["ctx"] == 131072
    assert default["key"] == tuning.make_key("qwen4-35b-a3b", "IQ2_XXS", 3, True, 131072)
    assert "Qwen4-35b-a3b" not in default["title"]
    assert default["title"] == "qwen4-35b-a3b IQ2_XXS loop3 Vision ON ctx131072"

    explicit = tuner.resolve_target({
        "target": {"model_id": "qwen4-35b-a3b", "quant": "IQ1_S",
                   "loop": 3, "vision": True, "ctx": 131072},
    })
    assert explicit["key"] == "qwen4-35b-a3b|IQ1_S|loop3|vision-on|ctx131072"
    assert explicit["kind"] == "qwen4"

    off = tuner.resolve_target({"model_id": "qwen4-35b-a3b", "quant": "IQ2_XXS",
                                "loop": 1, "vision": "off", "ctx": "131072"})
    assert off["vision"] is False
    assert off["key"] == "qwen4-35b-a3b|IQ2_XXS|loop1|vision-off|ctx131072"

    by_profile = tuner.resolve_target("qwen4-35b-a3b-iq2-xxs-loop")
    assert by_profile["model_id"] == "qwen4-35b-a3b"
    assert by_profile["quant"] == "IQ2_XXS"
    assert by_profile["loop"] == 3

    std = tuner.resolve_target({"model_id": "qwen3.5-4b", "quant": "Q4_K_M", "ctx": 262144})
    assert std["key"] == STD_KEY and std["kind"] == "standard" and std["loop"] == 1
    assert std["title"] == "qwen3.5-4b Q4_K_M Vision OFF ctx262144"
    # Vision is coerced off when the model does not support it.
    assert tuner.resolve_target({"model_id": "qwen3.5-4b", "vision": True})["vision"] is False
    # Profile alias resolves to the same model.
    assert tuner.resolve_target({"model_id": "qwen35-4b"})["key"] == STD_KEY

    with pytest.raises(ValueError, match="unknown model/profile: nope-model-xyz"):
        tuner.resolve_target({"model_id": "nope-model-xyz"})
    with pytest.raises(ValueError, match="unknown quantization for qwen4-35b-a3b: BAD"):
        tuner.resolve_target({"model_id": "qwen4-35b-a3b", "quant": "BAD"})
    with pytest.raises(ValueError, match="loop must be 1, 2, or 3"):
        tuner.resolve_target({"model_id": "qwen4-35b-a3b", "loop": 4})


def test_resolve_target_legacy_profile_branch(monkeypatch):
    legacy = SimpleNamespace(gguf="models/custom-qwen4/weights.gguf", quant="Q4_K_M",
                             ctx=32768)
    monkeypatch.setattr(model_registry, "load_doc", lambda: {"models": []})
    monkeypatch.setattr(profiles_mod, "reload", lambda: None)
    monkeypatch.setattr(profiles_mod, "get_profile", lambda name: legacy)
    target = tuner.resolve_target({"model_id": "custom-model", "quant": "Q4_K_M",
                                   "vision": "yes", "ctx": 16384})
    assert target["kind"] == "qwen4"
    assert target["key"] == "custom-model|Q4_K_M|loop1|vision-on|ctx16384"
    assert target["title"] == "custom-model Q4_K_M loop1 Vision ON ctx16384"


# ---------------------------------------------------------------------------
# preparation
# ---------------------------------------------------------------------------
def test_prepare_target_qwen4_baseline_and_artifacts():
    target = tuner.scoped_presets()[0]
    prepared = tuner.prepare_target(target, hardware=HW)
    assert prepared["key"] == KEY
    assert prepared["kind"] == "qwen4"
    assert prepared["profile_name"] == "qwen4-35b-a3b-iq2-xxs-loop-vision"
    assert prepared["active_source"] == "baseline"
    assert prepared["warnings"] == []
    assert prepared["hardware"] == HW
    base = prepared["baseline"]
    assert base["cache_mib"] == 3584 and base["mmproj_device"] == "CPU"
    assert prepared["fixed_trim"]["mode"] == "continuous"
    assert prepared["fixed_trim"]["above_mb"] == 5000.0
    assert prepared["fixed_warmup"] == {"enabled": False, "max_tokens": 64}
    assert base["trim"] == prepared["fixed_trim"]
    assert base["warmup"] == prepared["fixed_warmup"]
    assert prepared["baseline_portable"]["trim"]["mode"] == "continuous"
    assert set(prepared["artifacts"]["files"]) == {"server", "model", "engram", "mmproj"}
    assert len(prepared["artifacts"]["fingerprint"]) == 24

    # Loop > 1 includes the loop gguf; text-only omits mmproj.
    text = tuner.prepare_target(tuner.scoped_presets()[2], hardware=HW)
    assert set(text["artifacts"]["files"]) == {"server", "model", "engram", "loop_gguf"}


def test_prepare_target_uses_active_profile_for_fixed_trim_and_warmup(tmp_path):
    tuning.save_manual_profile(
        KEY, _q4_target(), {"trim": FIXED_TRIM, "warmup": FIXED_WARMUP},
        hardware={"fingerprint": "other-hw"},
    )
    prepared = tuner.prepare_target(tuner.scoped_presets()[0], hardware=HW)
    assert prepared["active_source"] == "manual"
    assert any("manual profile was created on different hardware" in w
               for w in prepared["warnings"])
    assert prepared["fixed_trim"] == FIXED_TRIM
    assert prepared["fixed_warmup"] == FIXED_WARMUP
    assert prepared["baseline"]["trim"] == FIXED_TRIM
    assert prepared["baseline"]["warmup"] == FIXED_WARMUP
    # Portable baseline stays untouched.
    assert prepared["baseline_portable"]["trim"]["mode"] == "continuous"
    assert prepared["baseline_portable"]["warmup"]["enabled"] is False


def test_prepare_target_qwen4_missing_files(monkeypatch, tmp_path):
    missing = tmp_path / "missing-server.exe"
    monkeypatch.setattr(launch, "qwen4_default_paths", lambda: {
        "server": missing,
        "mmproj": launch.QWEN4_DEFAULT_MMPROJ,
        "loop_gguf": launch.QWEN4_DEFAULT_LOOP_GGUF,
        "engram": launch.QWEN4_DEFAULT_ENGRAM,
    })
    with pytest.raises(ValueError, match="missing required files:") as excinfo:
        tuner.prepare_target(tuner.scoped_presets()[0], hardware=HW)
    assert "server:" in str(excinfo.value)


def test_prepare_target_standard_baseline_and_errors(monkeypatch, tmp_path):
    prepared = tuner.prepare_target(tuner.scoped_presets()[3], hardware=HW)
    assert prepared["key"] == STD_KEY
    assert prepared["kind"] == "standard"
    assert prepared["profile_name"] == "qwen35-4b"
    assert prepared["baseline"] == {"batch": 512, "ubatch": 128, "threads": 4}
    assert prepared["baseline_portable"] == prepared["baseline"]
    assert prepared["fixed_trim"] is None and prepared["fixed_warmup"] is None
    assert prepared["active_source"] == "baseline"
    assert set(prepared["artifacts"]["files"]) == {"model", "server"}
    assert prepared["variant"] is None

    bad_server = tmp_path / "nope-server.exe"
    profile = SimpleNamespace(
        gguf=str(launch.ROOT / "models" / "qwen35-4b" / "Qwen3.5-4B-Q4_K_M.gguf"),
        ctx=262144, quant="Q4_K_M", server=str(bad_server), mmproj=None,
        batch=512, ubatch=128,
    )
    monkeypatch.setattr(profiles_mod, "get_profile", lambda name: profile)
    with pytest.raises(ValueError, match="missing required files: server:"):
        tuner.prepare_target(tuner.scoped_presets()[3], hardware=HW)

    # Vision requested for a standard target without a projector configured.
    vision_target = _std_target(vision=True, key="qwen3.5-4b|Q4_K_M|loop1|vision-on|ctx262144")
    monkeypatch.setattr(tuner, "resolve_target", lambda raw: deepcopy(vision_target))
    with pytest.raises(ValueError, match="vision projector is not configured"):
        tuner.prepare_target(vision_target, hardware=HW)


# ---------------------------------------------------------------------------
# bench parsing / metrics
# ---------------------------------------------------------------------------
def test_parse_pass_variants():
    info = tuner._parse_pass({
        "timings": {"predicted_per_second": 62.3456, "prompt_per_second": 100.25,
                    "prompt_n": 50, "predicted_n": 128},
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }, 2.5)
    assert info == {
        "decode_tok_s": 62.346, "prefill_tok_s": 100.25,
        "elapsed_s": 2.5, "prompt_tokens": 50, "completion_tokens": 128,
    }
    # derive from predicted_ms
    info2 = tuner._parse_pass({
        "timings": {"predicted_ms": 2000.0, "predicted_n": 100},
        "usage": {"prompt_tokens": 10},
    }, 5.0)
    assert info2["decode_tok_s"] == 50.0
    assert info2["prefill_tok_s"] is None
    # derive from elapsed
    info3 = tuner._parse_pass({"usage": {"completion_tokens": 40}}, 4.0)
    assert info3["decode_tok_s"] == 10.0
    assert info3["prompt_tokens"] == 0
    # no decode information
    info4 = tuner._parse_pass({}, 1.0)
    assert info4["decode_tok_s"] == 0.0 and info4["prefill_tok_s"] is None
    info5 = tuner._parse_pass({"timings": {"predicted_per_second": -1,
                                           "prompt_per_second": 0}}, 1.0)
    assert info5["decode_tok_s"] == 0.0 and info5["prefill_tok_s"] is None


def test_aggregate_metrics_and_norm_metrics():
    passes = [
        {"decode_tok_s": 60.0, "prefill_tok_s": 100.0},
        {"decode_tok_s": 70.0, "prefill_tok_s": 120.0},
        {"decode_tok_s": 0.0, "prefill_tok_s": None},
    ]
    samples = [
        {"ram_rss_mb": 5000.0, "vram": [{"index": 0, "used_mib": 6000, "total_mib": 8192},
                                       {"index": 1, "used_mib": 2000, "total_mib": 4096}]},
        {"ram_rss_mb": 6500.0, "vram": [{"index": 0, "used_mib": 7000, "total_mib": 8192},
                                       {"index": 1, "used_mib": 2500, "total_mib": 4096}]},
    ]
    metrics = tuner._aggregate_metrics(passes, 12.345, samples)
    assert metrics == {
        "decode_tok_s_avg": 65.0,
        "decode_tok_s_min": 60.0,
        "decode_tok_s_max": 70.0,
        "prefill_tok_s_avg": 110.0,
        "load_s": 12.35,
        "passes": 3,
        "ram_peak_mb": 6500.0,
        "vram_peak_mib": [
            {"index": 0, "used_mib": 7000, "total_mib": 8192},
            {"index": 1, "used_mib": 2500, "total_mib": 4096},
        ],
    }
    assert tuner._aggregate_metrics([]) == {"passes": 0}

    # _norm_metrics: flat fields, rounding, defaults
    norm = tuner._norm_metrics({"decode_tok_s": 61.2345, "load_s": 3.0}, [], None)
    assert norm == {"decode_tok_s_avg": 61.234, "decode_tok_s_min": 61.234,
                    "decode_tok_s_max": 61.234, "load_s": 3.0}
    norm2 = tuner._norm_metrics({"metrics": {"decode_tok_s_avg": 55.0},
                                 "decode_tok_s_min": 40.0}, [], 7.891)
    assert norm2 == {"decode_tok_s_avg": 55.0, "decode_tok_s_min": 40.0,
                     "decode_tok_s_max": 55.0, "load_s": 7.89}
    norm3 = tuner._norm_metrics({}, [{"decode_tok_s": 50.0}, {"decode_tok_s": 70.0}], 4.0)
    assert norm3 == {"decode_tok_s_avg": 60.0, "decode_tok_s_min": 50.0,
                     "decode_tok_s_max": 70.0, "load_s": 4.0, "passes": 2}
    assert tuner._norm_metrics({}, [], None) == {}


def test_normalize_result_rank_and_metrics_for_save():
    ok = tuner._normalize_result({
        "ok": True, "decode_tok_s_avg": 61.5, "load_s": 9.0,
        "warnings": ["w"], "logs": {"out": "o", "err": "e"},
        "screen_metrics": {"decode_tok_s_avg": 50.0},
        "finalist_error": "earlier",
    }, {"batch": 1024}, 3, "finalist")
    assert ok["ok"] is True and ok["skipped"] is False and ok["error"] == ""
    assert ok["index"] == 3 and ok["stage"] == "finalist"
    assert ok["config"] == {"batch": 1024}
    assert ok["metrics"]["decode_tok_s_avg"] == 61.5
    assert ok["metrics"]["decode_tok_s_min"] == 61.5
    assert ok["metrics"]["load_s"] == 9.0
    assert ok["load_s"] == 9.0
    assert ok["warnings"] == ["w"] and ok["logs"] == {"out": "o", "err": "e"}
    assert ok["screen_metrics"] == {"decode_tok_s_avg": 50.0}
    assert ok["finalist_error"] == "earlier"

    no_metric = tuner._normalize_result({"ok": True}, {"batch": 1}, 0, "screening")
    assert no_metric["ok"] is False and no_metric["skipped"] is True
    assert no_metric["error"] == "no decode metric"

    skipped = tuner._normalize_result({"ok": True, "skipped": True, "error": "OOM",
                                       "decode_tok_s_avg": 99.0}, {}, 1, "screening")
    assert skipped["ok"] is False and skipped["skipped"] is True
    assert skipped["error"] == "OOM"

    weird = tuner._normalize_result("not a dict", {}, 2, "screening")
    assert weird["ok"] is False and weird["skipped"] is True

    results = [
        {"index": 0, "metrics": {"decode_tok_s_avg": 60.0, "decode_tok_s_min": 50.0}},
        {"index": 1, "metrics": {"decode_tok_s_avg": 60.0, "decode_tok_s_min": 55.0}},
        {"index": 2, "metrics": {"decode_tok_s_avg": 70.0, "decode_tok_s_min": 40.0}},
        {"index": 3, "metrics": {"decode_tok_s_avg": "bad"}},
    ]
    ranked = sorted(results, key=tuner._rank_key)
    assert [r["index"] for r in ranked] == [2, 1, 0, 3]
    assert tuner._rank_key({"index": 5, "metrics": {"decode_tok_s_avg": 60.0}}) == (-60.0, -60.0, 5)
    assert tuner._rank_key({"index": 6, "metrics": {}}) == (0.0, 0.0, 6)

    saved = tuner._metrics_for_save(
        {"metrics": {"decode_tok_s_avg": 62.0}, "stage": "finalist"}, "quick")
    assert saved["source"] == "auto-tune:quick"
    assert saved["final_stage"] == "finalist"
    assert saved["measured_at"]
    assert saved["decode_tok_s_avg"] == 62.0


# ---------------------------------------------------------------------------
# candidate launch building
# ---------------------------------------------------------------------------
def test_build_candidate_launch_qwen4_and_standard():
    prepared = tuner.prepare_target(tuner.scoped_presets()[0], hardware=HW)
    cfg_like, args, env, warmup_specs, warmup_tokens = tuner._build_candidate_launch(
        prepared, {"cache_mib": 4096, "device": "CUDA0,CUDA1", "mmproj_device": "CUDA1",
                   "env": {"CUSTOM_FLAG": "1"}, "trim": FIXED_TRIM,
                   "warmup": FIXED_WARMUP}, 9999,
    )
    assert args[args.index("--port") + 1] == "9999"
    assert args[args.index("--moe-cache-mib") + 1] == "4096"
    assert args[args.index("--device") + 1] == "CUDA0,CUDA1"
    assert args[args.index("--mmproj-device") + 1] == "CUDA1"
    assert "--split-mode" in args
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["CUSTOM_FLAG"] == "1"
    assert env["LLAMA_QSA_COMPACT_INDEXER"] == "1"
    assert cfg_like["tuning_source"] == "tuning-candidate"
    # Fixed warmup carried on the candidate config (after_load/64 policy).
    assert len(warmup_specs) == 14
    assert warmup_tokens == 64

    std_prepared = tuner.prepare_target(tuner.scoped_presets()[3], hardware=HW)
    cfg4, args4, env4, ws4, wt4 = tuner._build_candidate_launch(
        std_prepared, {"batch": 1024, "ubatch": 256, "threads": 8}, 9998,
    )
    assert args4[args4.index("--port") + 1] == "9998"
    assert args4[args4.index("--batch-size") + 1] == "1024"
    assert args4[args4.index("--ubatch-size") + 1] == "256"
    assert args4[args4.index("--threads") + 1] == "8"
    assert env4 == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"}
    assert ws4 == [] and wt4 == 0
    assert cfg4["config"] == {"batch": 1024, "ubatch": 256, "threads": 8}
    assert cfg4["tuning_source"] == "tuning-candidate"


# ---------------------------------------------------------------------------
# run_candidate
# ---------------------------------------------------------------------------
class _FakeProc:
    def __init__(self, code=None):
        self.pid = 1234
        self.returncode = code
        self._code = code
        self.kwargs = None

    def poll(self):
        return self._code


def _patched_run(monkeypatch, tmp_path, *, cfg_like=None, warmup_specs=None,
                 warmup_tokens=0, popen=None):
    recorded = {"popen": [], "post": [], "terminate": [], "trim": [], "progress": []}
    cfg_like = cfg_like or {"trim": {"mode": "off"}}
    monkeypatch.setattr(tuner, "_build_candidate_launch",
                        lambda prepared, cfg, port: (cfg_like, ["cmd", str(port)],
                                                     {"TEST_ENV": "1"}, warmup_specs or [],
                                                     warmup_tokens))
    monkeypatch.setattr(tuner, "_free_port", lambda: 5555)
    monkeypatch.setattr(tuner, "_terminate", lambda proc: recorded["terminate"].append(proc))
    monkeypatch.setattr(tuner, "_start_trim_policy",
                        lambda pid, cfg: (recorded["trim"].append((pid, cfg)), (None, None))[1])
    monkeypatch.setattr(tuner, "_sample_resources",
                        lambda pid: {"ram_rss_mb": 1000.0 + pid % 10,
                                     "vram": [{"index": 0, "used_mib": 4000, "total_mib": 8192}]})
    monkeypatch.setattr(tuner.subprocess, "Popen", popen or (lambda *a, **kw: _FakeProc()))
    return recorded


def test_run_candidate_healthy_path(monkeypatch, tmp_path):
    recorded = _patched_run(monkeypatch, tmp_path)
    captured_popen = {}

    def fake_popen(args, **kwargs):
        captured_popen["args"] = args
        captured_popen.update(kwargs)
        proc = _FakeProc()
        recorded["popen"].append(proc)
        return proc

    monkeypatch.setattr(tuner.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(tuner, "_healthy", lambda port, timeout=1.5: port == 5555)
    posts = []

    def fake_post(port, messages, max_tokens, timeout, *, model="m", cancel=None):
        posts.append((port, max_tokens, model, timeout))
        idx = len(posts)
        return {"timings": {"predicted_per_second": 60.0 + idx - 1,
                            "prompt_per_second": 100.0,
                            "predicted_n": 128, "prompt_n": 50}}

    monkeypatch.setattr(tuner, "_post_chat", fake_post)
    prepared = {"target": {"model_id": "qwen4-35b-a3b"}}
    res = tuner.run_candidate(
        prepared, {"batch": 1024}, 2, run_dir=tmp_path / "run", index=3,
        stage="screening", progress=recorded["progress"].append,
    )
    assert res["ok"] is True and res["skipped"] is False
    assert res["port"] == 5555
    assert len(res["passes"]) == 2
    assert res["metrics"]["decode_tok_s_avg"] == 60.5
    assert res["metrics"]["decode_tok_s_min"] == 60.0
    assert res["metrics"]["decode_tok_s_max"] == 61.0
    assert res["metrics"]["prefill_tok_s_avg"] == 100.0
    assert res["metrics"]["passes"] == 2
    assert res["metrics"]["ram_peak_mb"] == 1004.0
    assert res["metrics"]["vram_peak_mib"] == [{"index": 0, "used_mib": 4000, "total_mib": 8192}]
    assert "load_s" in res["metrics"] and res["load_s"] >= 0.0
    assert res["warnings"] == []
    assert res["logs"]["out"].endswith("screening_03.out.log")
    assert res["logs"]["err"].endswith("screening_03.err.log")
    assert (tmp_path / "run" / "screening_03.out.log").exists()
    assert (tmp_path / "run" / "screening_03.err.log").exists()
    assert recorded["progress"] == [
        "launching on port 5555", "benchmark pass 1/2", "benchmark pass 2/2",
    ]
    assert recorded["popen"] and recorded["terminate"] == recorded["popen"]
    assert recorded["trim"] == [(1234, {"trim": {"mode": "off"}})]
    assert captured_popen["args"] == ["cmd", "5555"]
    assert captured_popen["env"]["PYTHONUTF8"] == "1"
    assert captured_popen["env"]["TEST_ENV"] == "1"
    assert captured_popen["cwd"] == tuner.ROOT
    assert [p[1] for p in posts] == [128, 128]
    assert all(p[0] == 5555 and p[2] == "qwen4-35b-a3b" for p in posts)


def test_run_candidate_warmup_warnings_and_failures(monkeypatch, tmp_path):
    recorded = _patched_run(monkeypatch, tmp_path, warmup_specs=[("p1", "hi"), ("p2", "yo")],
                            warmup_tokens=32)
    monkeypatch.setattr(tuner, "_healthy", lambda port, timeout=1.5: True)
    calls = []

    def fake_post(port, messages, max_tokens, timeout, *, model="m", cancel=None):
        calls.append(max_tokens)
        if len(calls) == 1:
            raise RuntimeError("warm fail")
        if len(calls) <= 2:
            return {}
        return {"timings": {"predicted_per_second": 55.0}}

    monkeypatch.setattr(tuner, "_post_chat", fake_post)
    prepared = {"target": {"model_id": "qwen4-35b-a3b"}}
    res = tuner.run_candidate(
        prepared, {}, 1, run_dir=tmp_path / "run", index=0, stage="finalist",
        progress=recorded["progress"].append,
    )
    assert res["ok"] is True
    assert res["warnings"] == ["warmup p1: warm fail"]
    assert calls == [32, 32, 128]
    assert "warming up (2 prompts)" in recorded["progress"]
    assert res["metrics"]["decode_tok_s_avg"] == 55.0


def test_run_candidate_load_and_pass_failures(monkeypatch, tmp_path):
    prepared = {"target": {"model_id": "qwen4-35b-a3b"}}

    # Server exits during load
    _patched_run(monkeypatch, tmp_path)
    monkeypatch.setattr(tuner.subprocess, "Popen", lambda *a, **kw: _FakeProc(code=7))
    res = tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "r1", index=0, stage="screening")
    assert res["ok"] is False and res["skipped"] is True
    assert "server exited during load (code 7)" in res["error"]
    assert res["load_s"] >= 0.0

    # Load timeout
    (tmp_path / "r2").mkdir()
    _patched_run(monkeypatch, tmp_path)
    monkeypatch.setenv("HIKARI_TUNING_LOAD_TIMEOUT", "0.05")
    monkeypatch.setattr(tuner, "_healthy", lambda port, timeout=1.5: False)
    res2 = tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "r2", index=1, stage="screening")
    assert res2["ok"] is False and res2["skipped"] is True
    assert "did not become healthy within" in res2["error"]

    # Benchmark pass failure
    monkeypatch.delenv("HIKARI_TUNING_LOAD_TIMEOUT", raising=False)
    _patched_run(monkeypatch, tmp_path)
    monkeypatch.setattr(tuner, "_healthy", lambda port, timeout=1.5: True)
    monkeypatch.setattr(tuner, "_post_chat",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    res3 = tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "r3", index=2, stage="screening")
    assert res3["ok"] is False and res3["skipped"] is True
    assert res3["error"] == "benchmark pass 1 failed: boom"

    # Missing decode timings
    _patched_run(monkeypatch, tmp_path)
    monkeypatch.setattr(tuner, "_healthy", lambda port, timeout=1.5: True)
    monkeypatch.setattr(tuner, "_post_chat", lambda *a, **kw: {"timings": {}})
    res4 = tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "r4", index=3, stage="screening")
    assert res4["ok"] is False and res4["skipped"] is True
    assert res4["error"] == "server response did not contain decode timings"


def test_run_candidate_cancel_and_unexpected_errors(monkeypatch, tmp_path):
    prepared = {"target": {"model_id": "qwen4-35b-a3b"}}
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(tuner._Cancelled):
        tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "c1", index=0,
                            stage="screening", cancel=cancel)

    # cancel raised from _post_chat during a pass propagates
    _patched_run(monkeypatch, tmp_path)
    monkeypatch.setattr(tuner, "_healthy", lambda port, timeout=1.5: True)
    monkeypatch.setattr(tuner, "_post_chat",
                        lambda *a, **kw: (_ for _ in ()).throw(tuner._Cancelled()))
    with pytest.raises(tuner._Cancelled):
        tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "c2", index=0,
                            stage="screening", cancel=threading.Event())

    # build failure becomes a skipped result
    recorded = {"terminate": []}
    monkeypatch.setattr(tuner, "_build_candidate_launch",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("bad config")))
    monkeypatch.setattr(tuner, "_terminate", lambda proc: recorded["terminate"].append(proc))
    res = tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "c3", index=0, stage="screening")
    assert res == {"ok": False, "skipped": True, "error": "bad config"}
    assert recorded["terminate"] == [None]

    # spawn failure becomes a skipped result
    _patched_run(monkeypatch, tmp_path, popen=lambda *a, **kw: (_ for _ in ()).throw(
        OSError("spawn failed")))
    res2 = tuner.run_candidate(prepared, {}, 1, run_dir=tmp_path / "c4", index=0, stage="screening")
    assert res2["ok"] is False and res2["skipped"] is True
    assert res2["error"] == "spawn failed"


# ---------------------------------------------------------------------------
# job engine
# ---------------------------------------------------------------------------
def test_start_tuning_job_full_flow():
    prepared_calls = []

    def prepare(target, **kw):
        prepared_calls.append((target, kw))
        return _prepared(target)

    calls = []
    lock = threading.Lock()

    def runner(prep, cfg, passes, *, run_dir, index, stage, cancel, progress):
        with lock:
            calls.append({"stage": stage, "passes": passes, "index": index,
                          "cfg": deepcopy(cfg)})
        assert Path(run_dir) == Path(tuner.logs_root()) / tuner.status_payload()["job"]["id"]
        progress("working")
        if index == 0:
            return {"ok": False, "skipped": True, "error": "CUDA OOM"}
        avg = 100.0 - index * 0.1 + (1.0 if stage == "finalist" else 0.0)
        return {
            "ok": True, "decode_tok_s_avg": avg, "decode_tok_s_min": avg - 0.5,
            "load_s": 1.5, "warnings": [],
            "passes": [{"decode_tok_s": avg}],
        }

    res = tuner.start_tuning(
        _q4_target(), "quick", max_candidates=5, finalists=2,
        prepare=prepare, runner=runner,
    )
    assert res["ok"] is True, res
    job0 = res["job"]
    assert not any(k.startswith("_") for k in job0)
    assert job0["state"] == "running"
    assert job0["mode"] == "quick" and job0["key"] == KEY
    assert job0["title"] == "qwen4-35b-a3b IQ2_XXS loop1 Vision ON ctx131072"
    assert job0["total_screen"] == 5 and job0["total_finalists"] == 2
    assert job0["existing_auto"] is None
    assert prepared_calls and prepared_calls[0][0]["key"] == KEY

    assert tuner.wait_for_idle(10.0) is True
    payload = tuner.status_payload()
    assert payload["running"] is False
    job = payload["job"]
    assert job["state"] == "done" and job["stage"] == "done"
    assert job["error"] == "" and job["finished_at"]
    assert job["completed_screen"] == 5
    assert job["completed_finalists"] == 2
    assert job["finalists"] == [1, 2]
    assert job["best"]["index"] == 1
    assert job["saved"] is True
    assert "saved auto profile" in job["message"]
    assert tuner.is_running() is False and tuner.active_job_id() == ""

    screen_calls = [c for c in calls if c["stage"] == "screening"]
    final_calls = [c for c in calls if c["stage"] == "finalist"]
    assert [c["index"] for c in screen_calls] == [0, 1, 2, 3, 4]
    assert all(c["passes"] == 1 for c in screen_calls)
    assert [c["index"] for c in final_calls] == [1, 2]
    assert all(c["passes"] == 2 for c in final_calls)
    # Fixed trim/warmup policy is applied to every candidate.
    assert all(c["cfg"]["trim"] == FIXED_TRIM for c in calls)
    assert all(c["cfg"]["warmup"] == FIXED_WARMUP for c in calls)

    candidates = job["candidates"]
    assert len(candidates) == 5
    assert candidates[0]["ok"] is False and candidates[0]["skipped"] is True
    assert "CUDA OOM" in candidates[0]["error"]
    assert candidates[1]["stage"] == "finalist" and candidates[1]["ok"] is True
    assert candidates[2]["stage"] == "finalist"

    best_cfg = job["best_config"]
    assert best_cfg == calls[1]["cfg"]
    assert job["best"]["config"] == best_cfg
    best_metrics = job["best_metrics"]
    assert best_metrics["decode_tok_s_avg"] == 100.9
    assert best_metrics["decode_tok_s_min"] == 100.4
    assert best_metrics["load_s"] == 1.5
    assert best_metrics["passes"] == 1
    assert best_metrics["source"] == "auto-tune:quick"
    assert best_metrics["final_stage"] == "finalist"
    assert best_metrics["measured_at"]

    run_dir = Path(job["log_dir"])
    assert run_dir == Path(tuner.logs_root()) / job["id"]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    last_run = json.loads((Path(tuner.logs_root()) / "last_run.json").read_text(encoding="utf-8"))
    assert summary["state"] == "done" and summary["id"] == job["id"]
    assert last_run == summary
    assert not any(k.startswith("_") for k in summary)
    assert summary["best_config"] == best_cfg

    entry = tuning.load_store()["profiles"][KEY]
    assert entry["auto"]["config"] == best_cfg
    assert entry["auto"]["mode"] == "quick"
    assert entry["auto"]["hardware_fingerprint"] == "hw-job"
    assert entry["auto"]["artifact_fingerprint"] == "art-job"
    assert entry["auto"]["metrics"]["source"] == "auto-tune:quick"
    assert entry["auto"]["metrics"]["decode_tok_s_avg"] == 100.9
    assert "manual" not in entry


# Path import needed for the runner assertion above.
from pathlib import Path  # noqa: E402


def test_start_tuning_regression_protection_keeps_better_auto():
    tuning.save_auto_profile(
        KEY, _q4_target(), {"batch": 1024},
        {"decode_tok_s_avg": 999.0, "decode_tok_s_min": 998.0},
        HW, ART, mode="quick",
    )

    def runner(prep, cfg, passes, **kw):
        return {"ok": True, "decode_tok_s_avg": 50.0, "decode_tok_s_min": 45.0, "load_s": 1.0}

    res = tuner.start_tuning(_q4_target(), "quick", max_candidates=2,
                             prepare=lambda target, **kw: _prepared(target), runner=runner)
    assert res["ok"] is True
    assert res["job"]["existing_auto"] is not None
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["state"] == "done"
    assert job["saved"] is False
    assert "kept existing matching auto profile" in job["message"]
    assert job["best_metrics"]["decode_tok_s_avg"] in (50.0, 45.0)
    auto = tuning.load_store()["profiles"][KEY]["auto"]
    assert auto["config"] == {"batch": 1024}
    assert auto["metrics"]["decode_tok_s_avg"] == 999.0


def test_start_tuning_finalist_fallback_and_default_finalists():
    calls = []

    def runner(prep, cfg, passes, *, index, stage, **kw):
        calls.append((stage, index, passes))
        if index == 0:
            return {"ok": False, "skipped": True, "error": "OOM"}
        if stage == "finalist" and index == 1:
            return {"ok": False, "skipped": True, "error": "finalist OOM"}
        avg = 100.0 - index * 0.1 + (1.0 if stage == "finalist" else 0.0)
        return {"ok": True, "decode_tok_s_avg": avg, "decode_tok_s_min": avg - 0.2, "load_s": 1.0}

    res = tuner.start_tuning(_q4_target(), "quick", max_candidates=4,
                             prepare=lambda target, **kw: _prepared(target), runner=runner)
    assert res["ok"] is True
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["total_screen"] == 4
    assert job["total_finalists"] == 3  # quick default
    assert job["finalists"] == [1, 2, 3]
    assert job["completed_finalists"] == 3
    assert job["state"] == "done" and job["saved"] is True
    cands = job["candidates"]
    assert cands[1]["stage"] == "finalist-fallback"
    assert cands[1]["ok"] is True and cands[1]["finalist_error"] == "finalist OOM"
    assert cands[1]["metrics"]["decode_tok_s_avg"] == 99.9
    assert cands[2]["stage"] == "finalist"
    assert job["best"]["index"] == 2
    assert job["best_metrics"]["final_stage"] == "finalist"
    assert job["best_config"] == cands[2]["config"]
    finalist_calls = [c for c in calls if c[0] == "finalist"]
    assert finalist_calls == [("finalist", 1, 2), ("finalist", 2, 2), ("finalist", 3, 2)]


def test_start_tuning_runner_exception_and_all_failed(monkeypatch):
    def raising_runner(prep, cfg, passes, *, index, stage, **kw):
        if index == 0:
            raise RuntimeError("boom")
        return {"ok": True, "decode_tok_s_avg": 55.0 + index, "decode_tok_s_min": 55.0}

    res = tuner.start_tuning(_q4_target(), "quick", max_candidates=2, finalists=1,
                             prepare=lambda target, **kw: _prepared(target), runner=raising_runner)
    assert res["ok"] is True
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["state"] == "done" and job["saved"] is True
    assert job["candidates"][0]["ok"] is False
    assert job["candidates"][0]["error"] == "boom"
    assert job["best"]["index"] == 1

    def failing_runner(prep, cfg, passes, **kw):
        return {"ok": False, "skipped": True, "error": "CUDA OOM"}

    res2 = tuner.start_tuning(_q4_target(), "quick", max_candidates=3,
                              prepare=lambda target, **kw: _prepared(target), runner=failing_runner)
    assert res2["ok"] is True
    assert tuner.wait_for_idle(10.0)
    job2 = tuner.status_payload()["job"]
    assert job2["state"] == "error"
    assert job2["stage"] == "error"
    assert job2["saved"] is False and job2["best"] is None
    assert "all candidates failed or were skipped" in job2["error"]
    assert "all candidates failed" in job2["message"]
    summary_path = Path(job2["log_dir"]) / "summary.json"
    assert json.loads(summary_path.read_text(encoding="utf-8"))["state"] == "error"


def test_start_tuning_cancel_and_single_job(monkeypatch):
    started = threading.Event()

    def blocking_runner(prep, cfg, passes, *, cancel, **kw):
        started.set()
        while not cancel.is_set():
            time.sleep(0.01)
        raise tuner._Cancelled()

    res = tuner.start_tuning(_q4_target(), "quick", max_candidates=2,
                             prepare=lambda target, **kw: _prepared(target),
                             runner=blocking_runner)
    assert res["ok"] is True
    job_id = res["job"]["id"]
    assert started.wait(5.0)
    assert tuner.is_running() is True
    assert tuner.active_job_id() == job_id
    payload = tuner.status_payload()
    assert payload["running"] is True
    assert payload["job"]["state"] == "running"
    assert payload["job"]["current"]["stage"] == "screening"

    second = tuner.start_tuning(_q4_target(), "quick", max_candidates=2,
                                prepare=lambda target, **kw: _prepared(target),
                                runner=blocking_runner)
    assert second == {"ok": False, "error": "a tuning job is already running"}

    assert tuner.cancel_tuning() is True
    cancelled = tuner.status_payload()["job"]
    assert cancelled["cancel_requested"] is True
    assert tuner.wait_for_idle(10.0) is True
    final = tuner.status_payload()
    assert final["running"] is False
    job = final["job"]
    assert job["state"] == "cancelled" and job["stage"] == "cancelled"
    assert job["message"] == "cancelled" and job["error"] == ""
    assert job["finished_at"] and job["duration_s"] is not None
    assert tuner.cancel_tuning() is False
    assert tuner.is_running() is False and tuner.active_job_id() == ""
    assert json.loads((Path(job["log_dir"]) / "summary.json").read_text(encoding="utf-8"))["state"] == "cancelled"
    assert tuner.cancel_tuning() is False  # idle again
    tuner.reset_job_for_tests()
    assert tuner.status_payload() == {"running": False, "job": None}


def test_start_tuning_standard_full_caps(monkeypatch):
    target = tuner.resolve_target({"model_id": "qwen3.5-4b", "quant": "Q4_K_M", "ctx": 262144})
    prepared = _prepared(
        target, kind="standard", title="Std", baseline={"batch": 512, "ubatch": 128, "threads": 4},
        fixed_trim=None, fixed_warmup=None,
    )
    calls = []

    def runner(prep, cfg, passes, *, index, stage, **kw):
        calls.append((stage, passes, deepcopy(cfg)))
        return {"ok": True, "decode_tok_s_avg": 40.0 + index, "decode_tok_s_min": 39.0}

    res = tuner.start_tuning(target, "full", finalists=None,
                             prepare=lambda t, **kw: prepared, runner=runner)
    assert res["ok"] is True
    assert res["job"]["total_screen"] <= 28
    assert res["job"]["total_finalists"] == 4
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["state"] == "done" and job["saved"] is True
    assert job["completed_screen"] == job["total_screen"]
    assert len(job["finalists"]) == 4
    assert all(set(c[2]) == {"batch", "ubatch", "threads"} for c in calls)
    assert [c[0] for c in calls].count("finalist") == 4
    assert all(c[1] == 2 for c in calls if c[0] == "finalist")
    assert all(c[1] == 1 for c in calls if c[0] == "screening")


def test_start_tuning_validation_errors(monkeypatch):
    prep_called = []

    def prep(target, **kw):
        prep_called.append(target)
        return _prepared(target)

    res = tuner.start_tuning(_q4_target(), "turbo", prepare=prep, runner=lambda *a, **k: {})
    assert res == {"ok": False, "error": "mode must be 'light', 'medium', 'quick', or 'full'"}

    res = tuner.start_tuning("no-such-model-xyz", prepare=prep)
    assert res["ok"] is False and "unknown model/profile" in res["error"]

    # Out of scope target (standard ctx 65536 is not the scoped preset ctx 262144)
    other = tuner.resolve_target({"model_id": "qwen3.5-4b", "quant": "Q4_K_M", "ctx": 65536})
    res = tuner.start_tuning(other, "quick", prepare=prep, allow_unscoped=False)
    assert res["ok"] is False
    assert "outside the auto-tuning scope" in res["error"]
    assert prep_called == []

    def bad_prep(target, **kw):
        raise RuntimeError("missing required files")

    res = tuner.start_tuning(_q4_target(), "quick", prepare=bad_prep)
    assert res["ok"] is False
    assert res["error"] == "preflight failed: missing required files"

    res = tuner.start_tuning(_q4_target(), "quick", prepare=lambda target, **kw: {})
    assert res["ok"] is False and "no baseline" in res["error"]

    res = tuner.start_tuning(_q4_target(), "quick",
                             prepare=lambda target, **kw: {"baseline": {"batch": 1}})
    assert res["ok"] is False and "incomplete metadata" in res["error"]

    def gen_fail(*a, **kw):
        raise ValueError("bad gen")

    monkeypatch.setattr(tuning, "generate_candidates", gen_fail)
    res = tuner.start_tuning(_q4_target(), "quick", prepare=prep)
    assert res == {"ok": False, "error": "candidate generation failed: bad gen"}

    monkeypatch.setattr(tuning, "generate_candidates", lambda *a, **kw: [])
    res = tuner.start_tuning(_q4_target(), "quick", prepare=prep)
    assert res == {"ok": False, "error": "no candidates were generated"}
    assert tuner.status_payload() == {"running": False, "job": None}


def test_start_tuning_prepare_without_store_path_keyword():
    def single_arg_prepare(target):
        return _prepared(target)

    def runner(prep, cfg, passes, **kw):
        return {"ok": True, "decode_tok_s_avg": 50.0, "decode_tok_s_min": 49.0}

    res = tuner.start_tuning(_q4_target(), "quick", max_candidates=1,
                             prepare=single_arg_prepare, runner=runner)
    assert res["ok"] is True
    assert tuner.wait_for_idle(10.0)
    assert tuner.status_payload()["job"]["state"] == "done"


# ---------------------------------------------------------------------------
# tuning levels and ctx/quant variant search
# ---------------------------------------------------------------------------
def test_start_tuning_mode_levels_light_medium_full(monkeypatch):
    calls = []
    prep_calls = []

    def prep(target, **kw):
        prep_calls.append(target["key"])
        return _prepared(target)

    def runner(prep, cfg, passes, *, index, stage, **kw):
        calls.append((stage, passes))
        return {"ok": True, "decode_tok_s_avg": 50.0 - index * 0.1, "decode_tok_s_min": 49.0}

    res = tuner.start_tuning(_q4_target(), "light", prepare=prep, runner=runner)
    assert res["ok"] is True
    assert res["job"]["mode"] == "light"
    assert res["job"]["total_screen"] == 4
    assert res["job"]["total_finalists"] == 2
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["state"] == "done"
    assert job["completed_screen"] == 4
    assert job["completed_finalists"] == 2
    assert [c for c in calls if c[0] == "screening"] == [("screening", 1)] * 4
    assert [c for c in calls if c[0] == "finalist"] == [("finalist", 2)] * 2
    assert tuning.load_store()["profiles"][KEY]["auto"]["mode"] == "light"

    calls.clear()
    res = tuner.start_tuning(_q4_target(), "medium", prepare=prep, runner=runner)
    assert res["ok"] is True
    assert res["job"]["mode"] == "medium"
    assert res["job"]["total_screen"] == 8
    assert res["job"]["total_finalists"] == 3
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["state"] == "done"
    assert [c for c in calls if c[0] == "screening"] == [("screening", 1)] * 8
    assert [c for c in calls if c[0] == "finalist"] == [("finalist", 2)] * 3

    # "quick" remains a backward-compatible alias for the medium caps.
    calls.clear()
    res = tuner.start_tuning(_q4_target(), "quick", prepare=prep, runner=runner)
    assert res["job"]["total_screen"] == 8
    assert res["job"]["total_finalists"] == 3
    assert tuner.wait_for_idle(10.0)

    # Standard model caps follow the same light/medium ladder.
    std = _std_target()
    std_baseline = {"batch": 512, "ubatch": 128, "threads": 4}
    def prep_std(target, **kw):
        prep_calls.append(target["key"])
        return _prepared(
            target, kind="standard", baseline=deepcopy(std_baseline),
            baseline_portable=deepcopy(std_baseline), fixed_trim=None, fixed_warmup=None,
        )
    calls.clear()
    res = tuner.start_tuning(std, "light", prepare=prep_std, runner=runner)
    assert res["ok"] is True
    assert res["job"]["total_screen"] == 4
    assert res["job"]["total_finalists"] == 2
    assert tuner.wait_for_idle(10.0)
    res = tuner.start_tuning(std, "medium", prepare=prep_std, runner=runner)
    assert res["ok"] is True
    assert res["job"]["total_screen"] <= 8 and res["job"]["total_screen"] >= 6
    assert res["job"]["total_finalists"] == 3
    assert tuner.wait_for_idle(10.0)


def test_variant_targets_helpers():
    q4 = _q4_target()
    light = tuner._variant_targets(q4, "light")
    assert [t["key"] for t in light] == [
        KEY,
        "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx163840",
        "qwen4-35b-a3b|IQ1_S|loop1|vision-on|ctx131072",
        "qwen4-35b-a3b|IQ1_S|loop1|vision-on|ctx163840",
        "qwen4-35b-a3b|IQ4_XS|loop1|vision-on|ctx131072",
        "qwen4-35b-a3b|IQ4_XS|loop1|vision-on|ctx163840",
    ]
    assert light[0]["key"] == q4["key"]
    medium = tuner._variant_targets(q4, "medium")
    assert len(medium) == 9
    assert medium[0]["key"] == KEY
    assert [t["ctx"] for t in medium[:3]] == [131072, 163840, 65536]
    full = tuner._variant_targets(q4, "full")
    assert len(full) == 12
    assert {t["quant"] for t in full} == {"IQ2_XXS", "IQ1_S", "IQ4_XS"}
    assert {t["ctx"] for t in full} == {131072, 163840, 65536, 32768}
    # Loop/vision of the selected target are preserved.
    assert all(t["loop"] == 1 and t["vision"] is True for t in full)

    std = _std_target()
    std_light = tuner._variant_targets(std, "light")
    assert [t["key"] for t in std_light] == [
        STD_KEY,
        "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx131072",
    ]
    std_full = tuner._variant_targets(std, "full")
    assert [t["ctx"] for t in std_full] == [262144, 131072, 65536, 32768]
    assert all(t["quant"] == "Q4_K_M" for t in std_full)

    # Current quant is ordered first when the selected target uses IQ1_S.
    other = _q4_target(
        quant="IQ1_S", key="qwen4-35b-a3b|IQ1_S|loop1|vision-on|ctx131072",
        title="",
    )
    opts = tuner._variant_quant_options(other)
    assert opts == ["IQ1_S", "IQ2_XXS", "IQ4_XS"]
    ctxs = tuner._variant_ctx_options(other, "light")
    assert ctxs[0] == 131072 and len(ctxs) == 2
    assert tuner._variant_targets(other, "light")[0]["key"] == other["key"]


def test_start_tuning_search_variants_light_distribution_and_winner(monkeypatch):
    prep_calls = []
    runner_calls = []

    def prep(target, **kw):
        prep_calls.append(target["key"])
        prepared = _prepared(target)
        # Give each target its own artifact fingerprint.
        prepared["artifacts"] = {"fingerprint": "art-" + target["key"], "files": {}}
        return prepared

    def runner(prep, cfg, passes, **kw):
        t = prep["target"]
        runner_calls.append((t["key"], t["quant"], t["ctx"], passes, deepcopy(cfg)))
        score = (100.0 if t["quant"] == "IQ1_S" else 50.0) + t["ctx"] / 100000.0
        if passes == 2:
            score += 1.0
        return {"ok": True, "decode_tok_s_avg": score, "decode_tok_s_min": score - 0.2}

    res = tuner.start_tuning(_q4_target(), "light", search_variants=True,
                             name="Variant Winner",
                             prepare=prep, runner=runner)
    assert res["ok"] is True, res
    job0 = res["job"]
    assert job0["search_variants"] is True
    assert job0["name"] == "Variant Winner"
    assert job0["total_screen"] == 4
    assert job0["total_finalists"] == 2
    assert [v["key"] for v in job0["variants"]] == prep_calls
    assert len(prep_calls) == 6
    assert job0["warnings"] == []
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["state"] == "done" and job["saved"] is True
    screen = [c for c in runner_calls if c[3] == 1]
    final = [c for c in runner_calls if c[3] == 2]
    assert len(screen) == 4 and len(final) == 2
    assert {c[0] for c in screen} == set(prep_calls[:4])
    # Light screening covers the first four ctx x quant variants once (round-robin).
    assert len({c[0] for c in screen}) == 4
    # Fixed trim/warmup policy is applied to every candidate.
    assert all(c[4]["trim"] == FIXED_TRIM for c in runner_calls)
    assert all(c[4]["warmup"] == FIXED_WARMUP for c in runner_calls)
    # IQ1_S / ctx163840 is the fastest by the runner's scoring.
    best_key = "qwen4-35b-a3b|IQ1_S|loop1|vision-on|ctx163840"
    assert job["best_key"] == best_key
    assert job["best_target"]["quant"] == "IQ1_S"
    assert job["best_target"]["ctx"] == 163840
    assert job["best"]["target_key"] == best_key
    assert job["best"]["target"]["quant"] == "IQ1_S"
    assert job["best_config"] == final[0][4]
    assert best_key in job["message"] and "saved auto profile" in job["message"]
    assert job["best_metrics"]["source"] == "auto-tune:light"
    # Results carry target metadata for ctx/quant identification.
    by_key = {c["target_key"]: c for c in job["candidates"]}
    assert set(by_key) == set(prep_calls[:4])
    assert by_key[KEY]["quant"] == "IQ2_XXS" and by_key[KEY]["ctx"] == 131072
    assert by_key[best_key]["stage"] == "finalist"
    # Only the winning target's auto profile is saved.
    store = tuning.load_store()
    assert set(store["profiles"]) == {best_key}
    entry = store["profiles"][best_key]
    assert entry["auto"]["config"] == job["best_config"]
    assert entry["auto"]["mode"] == "light"
    assert entry["auto"]["hardware_fingerprint"] == "hw-job"
    assert entry["auto"]["artifact_fingerprint"] == "art-" + best_key
    assert entry["auto"]["metrics"]["decode_tok_s_avg"] == job["best_metrics"]["decode_tok_s_avg"]
    assert job["named_saved"] is True
    named = tuning.get_named_tuning("qwen4-35b-a3b", "Variant Winner")
    assert named is not None
    assert named["target"]["key"] == best_key
    assert named["target"]["quant"] == "IQ1_S" and named["target"]["ctx"] == 163840
    assert named["config"] == job["best_config"]
    assert named["metrics"] == job["best_metrics"]
    assert named["mode"] == "light" and named["job_id"] == job["id"]
    assert named["hardware_fingerprint"] == "hw-job"


def test_start_tuning_search_variants_limits_skips_and_all_failed(monkeypatch):
    def prep(target, **kw):
        return _prepared(target)

    calls = []

    def runner(prep, cfg, passes, **kw):
        calls.append((prep["key"], cfg, passes))
        return {"ok": True, "decode_tok_s_avg": 60.0, "decode_tok_s_min": 59.0}

    # max_candidates limits the total and still starts from the current target.
    res = tuner.start_tuning(_q4_target(), "medium", search_variants=True,
                             max_candidates=2, prepare=prep, runner=runner)
    assert res["ok"] is True
    assert res["job"]["total_screen"] == 2
    assert res["job"]["total_finalists"] == 2
    assert [v["key"] for v in res["job"]["variants"]][:2] == [
        KEY,
        "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx163840",
    ]
    assert tuner.wait_for_idle(10.0)
    screen_keys = [c[0] for c in calls if c[2] == 1]
    assert set(screen_keys) == {
        KEY, "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx163840",
    }
    assert len(screen_keys) == 2
    assert len([c for c in calls if c[2] == 2]) == 2

    # Medium covers 6 Qwen4 variants; deeper config candidates are added only
    # after every variant has been screened once.
    calls.clear()
    res = tuner.start_tuning(_q4_target(), "medium", search_variants=True,
                             prepare=prep, runner=runner)
    assert res["ok"] is True
    assert res["job"]["total_screen"] == 8
    assert len(res["job"]["variants"]) == 9
    assert tuner.wait_for_idle(10.0)
    screen_keys = [c[0] for c in calls if c[2] == 1]
    # Medium covers the first 8 ctx x quant variants once (limit 8 entries).
    assert len(set(screen_keys[:8])) == 8
    assert screen_keys[:8] == [v["key"] for v in res["job"]["variants"]][:8]

    # Unavailable variants are skipped with warnings; the rest still run.
    def prep_skip(target, **kw):
        if target["quant"] == "IQ1_S" and target["ctx"] == 163840:
            raise ValueError("missing files")
        return _prepared(target)

    calls.clear()
    res = tuner.start_tuning(_q4_target(), "light", search_variants=True,
                             prepare=prep_skip, runner=runner)
    assert res["ok"] is True
    assert res["job"]["total_screen"] == 4
    assert len(res["job"]["variants"]) == 5
    assert any("IQ1_S|loop1|vision-on|ctx163840" in w and "missing files" in w
               for w in res["job"]["warnings"])
    assert tuner.wait_for_idle(10.0)
    assert tuner.status_payload()["job"]["state"] == "done"
    assert "missing files" in " ".join(tuner.status_payload()["job"]["warnings"])

    # If every variant fails preflight, start fails cleanly.
    def prep_fail(target, **kw):
        raise RuntimeError("no files for " + target["quant"])

    res = tuner.start_tuning(_q4_target(), "light", search_variants=True,
                             prepare=prep_fail, runner=runner)
    assert res["ok"] is False
    assert "preflight failed:" in res["error"]
    assert "no files for" in res["error"]
    assert tuner.status_payload()["running"] is False

    # generate_candidates errors surface as candidate generation failures.
    monkeypatch.setattr(tuning, "generate_candidates", lambda *a, **k: (_ for _ in ()).throw(
        ValueError("bad gen")))
    res = tuner.start_tuning(_q4_target(), "light", search_variants=True,
                             prepare=prep, runner=runner)
    assert res == {"ok": False, "error": "candidate generation failed: bad gen"}


def test_start_tuning_name_saves_named_tuning():
    calls = []

    def runner(prep, cfg, passes, **kw):
        calls.append((prep["key"], passes))
        return {"ok": True, "decode_tok_s_avg": 61.5, "decode_tok_s_min": 58.5,
                "load_s": 2.0}

    res = tuner.start_tuning(
        _q4_target(), "medium", max_candidates=2, name="  My Named Tune  ",
        prepare=lambda t, **kw: _prepared(t), runner=runner,
    )
    assert res["ok"] is True, res
    assert res["job"]["name"] == "My Named Tune"
    assert res["job"]["named_saved"] is False
    assert tuner.wait_for_idle(10.0)
    job = tuner.status_payload()["job"]
    assert job["state"] == "done"
    assert job["named_saved"] is True and job["named_error"] == ""
    rec = job["named_tuning"]
    assert rec["name"] == "My Named Tune"
    assert rec["model_id"] == "qwen4-35b-a3b"
    assert rec["target"]["key"] == KEY
    assert rec["config"] == job["best_config"]
    assert rec["metrics"] == job["best_metrics"]
    assert rec["mode"] == "medium" and rec["job_id"] == job["id"]
    assert rec["hardware_fingerprint"] == "hw-job"
    named = tuning.list_named_tunings("qwen4-35b-a3b")
    assert [n["name"] for n in named] == ["My Named Tune"]
    assert tuning.get_named_tuning("qwen4-35b-a3b", "My Named Tune") == rec

    # Same name replaces the previous named tuning.
    res = tuner.start_tuning(
        _q4_target(), "light", max_candidates=1, name="My Named Tune",
        prepare=lambda t, **kw: _prepared(t), runner=runner,
    )
    assert res["ok"] is True
    assert tuner.wait_for_idle(10.0)
    job2 = tuner.status_payload()["job"]
    assert job2["named_saved"] is True and job2["named_tuning"]["mode"] == "light"
    assert [n["name"] for n in tuning.list_named_tunings("qwen4-35b-a3b")] == ["My Named Tune"]
    assert job2["named_tuning"]["config"] == job2["best_config"]

    # Too-long names and unnamed runs.
    res = tuner.start_tuning(_q4_target(), "quick", name="x" * 81,
                             prepare=lambda t, **kw: _prepared(t), runner=runner)
    assert res == {"ok": False, "error": "name must be 80 characters or fewer"}
    res = tuner.start_tuning(_q4_target(), "light", max_candidates=1,
                             prepare=lambda t, **kw: _prepared(t), runner=runner)
    assert res["ok"] is True
    assert tuner.wait_for_idle(10.0)
    job3 = tuner.status_payload()["job"]
    assert job3["name"] == "" and job3["named_saved"] is False and job3["named_tuning"] is None
