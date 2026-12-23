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
    cmd = q.server_args(q.PROFILES["iq2"], _args(loop=1, vision_long=True))
    assert _after(cmd, "--loop") == "1"
    assert "--loop-file" not in cmd
    assert _after(cmd, "--moe-cache-mib") == "4608"
    assert _after(cmd, "--batch-size") == "8192"
    assert _after(cmd, "--ubatch-size") == "4096"
    assert _after(cmd, "--kv-resident") == "8192"
    assert _after(cmd, "--threads") == "8"
    assert "--no-mmproj-offload" in cmd
    assert "--mmproj" in cmd
    assert _after(cmd, "--mtmd-batch-max-tokens") == "4096"
    assert "LLAMA_LM_HOST_FAST=1" in q.PROFILES["iq2"].env_vision_long_loop1
    assert "GGML_CUDA_HC_PROMPT_FUSE=1" in q.PROFILES["iq2"].env_vision_long_loop1


def test_other_loop_vision_defaults_unchanged():
    iq2_loop3 = q.server_args(q.PROFILES["iq2"], _args(loop=3, vision_long=True))
    assert _after(iq2_loop3, "--loop") == "3"
    assert "--loop-file" in iq2_loop3
    assert _after(iq2_loop3, "--moe-cache-mib") == "3584"
    assert _after(iq2_loop3, "--batch-size") == "4096"

    iq1_loop2 = q.server_args(q.PROFILES["iq1"], _args(loop=2, vision_long=True))
    assert _after(iq1_loop2, "--loop") == "2"
    assert _after(iq1_loop2, "--moe-cache-mib") == "4096"
    assert _after(iq1_loop2, "--batch-size") == "4096"
