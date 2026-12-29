import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import qwen4_loop as q  # noqa: E402
import hikari.tuning as tuning  # noqa: E402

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


def _args(**kw):
    d = dict(
        loop=0, vision_long=False, mmproj=False, mmproj_path="", cache_mib=None,
        kv_resident=None, threads=None, batch=None, ubatch=None, extra=[],
        port=8765, ctx=163840, kv="q4_0", loop_cd="0",
        trim_above_mb=None, trim_interval=0.25, env=[], wait=300,
    )
    d.update(kw)
    return SimpleNamespace(**d)


def _after(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def _seed_manual(monkeypatch):
    hw = {"fingerprint": "test-hw"}
    monkeypatch.setattr(tuning, "detect_hardware", lambda force=False: dict(hw))
    target = tuning.parse_key(MANUAL_KEY)
    target.update({"key": MANUAL_KEY, "kind": "qwen4", "title": ""})
    tuning.save_manual_profile(MANUAL_KEY, target, MANUAL_CONFIG, hardware=hw)


def _normalize_arg(value: str) -> str:
    text = str(value)
    for prefix in (str(ROOT), "P:\\AI Program\\AI"):
        if text.startswith(prefix):
            return "<ROOT>" + text[len(prefix):]
    return text


def test_iq2_loop1_vision_long_uses_portable_baseline():
    profile = q.PROFILES["iq2"]
    args = _args(loop=1, vision_long=True)
    cfg = q.resolve_loop_config(profile, args)
    assert cfg["tuning_source"] == "baseline"
    assert cfg["cache_mib"] == 3584
    assert cfg["batch"] == 4096
    assert cfg["ubatch"] == 4096
    assert cfg["threads"] == 8
    assert cfg["kv_resident"] == 8192
    assert cfg["device"] == "CUDA0"
    assert cfg["mmproj_device"] == "CPU"
    assert cfg["trim_mode"] == "continuous"
    assert cfg["trim_above_mb"] == 5000.0
    assert cfg["trim_after_load"] is False
    assert cfg["warmup"] is False

    cmd = q.server_args(profile, args)
    assert _after(cmd, "--loop") == "1"
    assert "--loop-file" not in cmd
    assert _after(cmd, "--moe-cache-mib") == "3584"
    assert _after(cmd, "--batch-size") == "4096"
    assert _after(cmd, "--ubatch-size") == "4096"
    assert _after(cmd, "--kv-resident") == "8192"
    assert _after(cmd, "--threads") == "8"
    assert _after(cmd, "--device") == "CUDA0"
    assert "--split-mode" not in cmd
    assert "--main-gpu" not in cmd
    assert "--no-mmproj-offload" in cmd
    assert "--mmproj-offload" not in cmd
    assert "--mmproj-device" not in cmd
    assert "--mmproj" in cmd
    assert _after(cmd, "--mtmd-batch-max-tokens") == "4096"


def test_iq2_loop1_vision_long_manual_profile_reproduces_snapshot(monkeypatch):
    _seed_manual(monkeypatch)
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    profile = q.PROFILES["iq2"]
    args = _args(loop=1, vision_long=True, ctx=131072)
    cfg = q.resolve_loop_config(profile, args)
    assert cfg["tuning_source"] == "manual"
    assert cfg["tuning_key"] == MANUAL_KEY
    assert cfg["tuning_warnings"] == []
    assert cfg["cache_mib"] == 4608
    assert cfg["batch"] == 4096 and cfg["ubatch"] == 2048 and cfg["threads"] == 8
    assert cfg["device"] == "CUDA0,CUDA1"
    assert cfg["mmproj_device"] == "CUDA1"
    assert cfg["trim_mode"] == "after_load"
    assert cfg["trim_above_mb"] == 7500.0
    assert cfg["trim_emergency_mb"] == 10000.0
    assert cfg["warmup"] is True
    assert cfg["warmup_max_tokens"] == 64

    cmd = q.server_args(profile, args)
    assert [_normalize_arg(x) for x in cmd] == [
        _normalize_arg(x) for x in snap["server_args"]
    ]
    env = q.launch_mod.qwen4_server_env(cfg)
    assert env == snap["env"]
    assert len(q.WARMUP_PROMPTS) == snap["warmup_prompt_count"] == 14
    assert q.WARMUP_MAX_TOKENS == snap["warmup_max_tokens"] == 64


def test_cli_flags_override_manual_profile(monkeypatch):
    _seed_manual(monkeypatch)
    profile = q.PROFILES["iq2"]
    args = _args(
        loop=1, vision_long=True, ctx=131072,
        cache_mib=3000, batch=2048, ubatch=1024, threads=6,
        kv_resident=4096, trim_above_mb=0,
    )
    cfg = q.resolve_loop_config(profile, args)
    assert cfg["source"] == "manual+cli"
    assert cfg["tuning_source"] == "manual+cli"
    assert cfg["cache_mib"] == 3000
    assert cfg["batch"] == 2048
    assert cfg["ubatch"] == 1024
    assert cfg["threads"] == 6
    assert cfg["kv_resident"] == 4096
    assert cfg["trim_mode"] == "off"
    cmd = q.server_args(profile, args)
    assert _after(cmd, "--moe-cache-mib") == "3000"
    assert _after(cmd, "--batch-size") == "2048"
    assert _after(cmd, "--ubatch-size") == "1024"
    assert _after(cmd, "--threads") == "6"
    assert _after(cmd, "--kv-resident") == "4096"


def test_other_loop_vision_defaults_unchanged():
    iq2_loop3 = q.server_args(q.PROFILES["iq2"], _args(loop=3, vision_long=True))
    assert _after(iq2_loop3, "--loop") == "3"
    assert "--loop-file" in iq2_loop3
    assert _after(iq2_loop3, "--moe-cache-mib") == "3584"
    assert _after(iq2_loop3, "--batch-size") == "4096"
    assert _after(iq2_loop3, "--ubatch-size") == "4096"
    assert _after(iq2_loop3, "--device") == "CUDA0"
    assert "--split-mode" not in iq2_loop3
    assert "--no-mmproj-offload" in iq2_loop3
    assert "--mmproj-device" not in iq2_loop3
    assert _after(iq2_loop3, "--mtmd-batch-max-tokens") == "4096"

    iq1_loop2 = q.server_args(q.PROFILES["iq1"], _args(loop=2, vision_long=True))
    assert _after(iq1_loop2, "--loop") == "2"
    assert _after(iq1_loop2, "--moe-cache-mib") == "4096"
    assert _after(iq1_loop2, "--batch-size") == "4096"
    assert _after(iq1_loop2, "--device") == "CUDA0"
    assert "--no-mmproj-offload" in iq1_loop2
    assert "--mmproj-device" not in iq1_loop2
