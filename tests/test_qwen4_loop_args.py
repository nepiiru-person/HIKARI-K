import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import qwen4_loop as q  # noqa: E402


def _args(**kw):
    d = dict(
        loop=0, vision_long=False, mmproj=False, mmproj_path="", cache_mib=None,
        kv_resident=-1, threads=4, batch=4096, ubatch=4096, extra=[],
        port=8765, ctx=163840, kv="q4_0", loop_cd="0",
    )
    d.update(kw)
    return SimpleNamespace(**d)


def _after(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_iq2_loop1_vision_long_uses_tuned_defaults():
    profile = q.PROFILES["iq2"]
    cmd = q.server_args(profile, _args(loop=1, vision_long=True))
    assert _after(cmd, "--loop") == "1"
    assert "--loop-file" not in cmd
    assert _after(cmd, "--moe-cache-mib") == "4608"
    assert _after(cmd, "--batch-size") == "4096"
    assert _after(cmd, "--ubatch-size") == "2048"
    assert _after(cmd, "--kv-resident") == "8192"
    assert _after(cmd, "--threads") == "8"
    assert _after(cmd, "--device") == "CUDA0,CUDA1"
    assert _after(cmd, "--split-mode") == "none"
    assert _after(cmd, "--main-gpu") == "0"
    assert "--mmproj-offload" in cmd
    assert "--no-mmproj-offload" not in cmd
    assert _after(cmd, "--mmproj-device") == "CUDA1"
    assert "--mmproj" in cmd
    assert _after(cmd, "--mtmd-batch-max-tokens") == "4096"
    assert profile.mmproj_gpu1_vision_long_loop1 is True
    assert profile.ubatch_vision_long_loop1 == 2048
    assert profile.trim_above_mb_vision_long_loop1 == 7500.0
    assert profile.warmup_vision_long_loop1 is True
    assert len(q.IQ2_LOOP1_VISION_LONG_WARMUP_PROMPTS) == 14
    assert q.IQ2_LOOP1_VISION_LONG_WARMUP_MAX_TOKENS == 64
    for item in (
        "CUDA_VISIBLE_DEVICES=0,1",
        "LLAMA_LM_HOST_FAST=1",
        "GGML_CUDA_HC_PROMPT_FUSE=1",
        "LLAMA_MOE_LAYER_MAJOR_SERVER=1",
        "LLAMA_MOE_LAYER_MAJOR=1",
    ):
        assert item in profile.env_vision_long_loop1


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

    iq1_loop2 = q.server_args(q.PROFILES["iq1"], _args(loop=2, vision_long=True))
    assert _after(iq1_loop2, "--loop") == "2"
    assert _after(iq1_loop2, "--moe-cache-mib") == "4096"
    assert _after(iq1_loop2, "--batch-size") == "4096"
    assert _after(iq1_loop2, "--device") == "CUDA0"
    assert "--no-mmproj-offload" in iq1_loop2
    assert "--mmproj-device" not in iq1_loop2
