from rich.console import Console

import hikari.tui as tui


class FakeClient:
    def __init__(self):
        self.posts = []

    def post(self, path, payload, timeout=20.0):
        self.posts.append((path, dict(payload)))
        if path == "/api/settings/system_prompt":
            return {"ok": True, "system_prompt": payload.get("prompt", "").strip()}
        if path == "/api/server/start":
            return {"ok": True}
        if path == "/api/server/stop":
            return {"ok": True}
        return {"ok": True}


def _qwen4_profile():
    return {
        "name": "qwen4-35b-a3b",
        "model": "Qwen4-35B-A3B",
        "available": True,
        "ctx": 163840,
        "quant": "IQ2_XXS / IQ1_S",
        "size_gb": 24.3,
        "vision": True,
        "configurable": "qwen4",
        "default_variant": "IQ2_XXS",
        "default_loop": 3,
        "default_vision": False,
        "variants": [
            {"quant": "IQ2_XXS", "hint": "高品質", "default_loop": 3, "available": True, "size_gb": 24.3},
            {"quant": "IQ1_S", "hint": "高速", "default_loop": 2, "available": True, "size_gb": 22.17},
        ],
        "loops": [
            {"value": 1, "label": "1 · なし"},
            {"value": 2, "label": "2 · 推奨"},
            {"value": 3, "label": "3 · 最深"},
        ],
    }


def _static_profile():
    return {
        "name": "qwen35-4b",
        "model": "Qwen3.5-4B-Q4_K_M.gguf",
        "available": True,
        "ctx": 262144,
        "quant": "Q4_K_M",
        "size_gb": 2.74,
        "vision": False,
    }


def test_tui_qwen4_config_and_load_payload():
    client = FakeClient()
    app = tui.TuiApp(client, Console(record=True, width=120, height=36))
    app.profiles = [_qwen4_profile(), _static_profile()]
    app._ensure_configs()

    assert app.build_load_payload() == {
        "profile": "qwen4-35b-a3b",
        "ctx": 163840,
        "quant": "IQ2_XXS",
        "vision": False,
        "loop": 3,
    }
    app.cycle_quant()
    assert app.configs["qwen4-35b-a3b"]["quant"] == "IQ1_S"
    assert app.configs["qwen4-35b-a3b"]["loop"] == 2
    app.toggle_vision()
    assert app.configs["qwen4-35b-a3b"]["vision"] is True
    app.cycle_loop()
    assert app.configs["qwen4-35b-a3b"]["loop"] == 3
    app.cycle_context()
    assert app.configs["qwen4-35b-a3b"]["ctx"] == 4096

    app.load_selected()
    assert client.posts[-1][0] == "/api/server/start"
    assert client.posts[-1][1] == {
        "profile": "qwen4-35b-a3b",
        "ctx": 4096,
        "quant": "IQ1_S",
        "vision": True,
        "loop": 3,
    }

    app.selected = 1
    app.cycle_context()
    assert app.configs["qwen35-4b"]["ctx"] == 4096
    assert app.build_load_payload() == {"profile": "qwen35-4b", "ctx": 4096}


def test_tui_renders_required_sections_without_chat():
    client = FakeClient()
    console = Console(record=True, width=130, height=42)
    app = tui.TuiApp(client, console)
    app.profiles = [_qwen4_profile(), _static_profile()]
    app._ensure_configs()
    app.settings = {
        "system_prompt": "You are a helpful assistant. Answer in the user's language.",
        "openai_url": "http://127.0.0.1:8765/v1",
        "openai_running": True,
    }
    app.status = {
        "server": {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0},
        "system": {
            "ram_total_gb": 15.7, "ram_used_gb": 7.4, "ram_pct": 47.0,
            "server_rss_mb": None, "cpu_pct": 12.0,
            "gpu": [{"index": "0", "used_mib": 0, "total_mib": 8192, "util_pct": 0, "temp_c": 40}],
        },
    }
    console.print(app.render())
    text = console.export_text()
    for needle in (
        "HIKARI-K", "TUI", "MODELS", "Qwen4 35B-A3B", "qwen4-35b-a3b",
        "MODEL CONFIG", "RESOURCES", "RAM", "VRAM", "SYSTEM PROMPT",
        "You are a helpful assistant",
    ):
        assert needle in text
    assert "You are HIKARI-K" not in text
    assert "チャット" not in text
    assert "Enter ロード" in text


def test_tui_prompt_editing_saves_via_api():
    client = FakeClient()
    app = tui.TuiApp(client, Console(record=True, width=120, height=36))
    app.settings = {"system_prompt": "old"}
    app.start_prompt_edit()
    app.prompt_buffer = ""
    for ch in "Hello":
        app.handle_key(ch)
    app.handle_key("<enter>")
    for ch in "world":
        app.handle_key(ch)
    app.handle_key("<ctrl-s>")
    assert not app.editing_prompt
    assert client.posts[-1] == ("/api/settings/system_prompt", {"prompt": "Hello\nworld"})
    assert app.settings["system_prompt"] == "Hello\nworld"

    app.start_prompt_edit()
    app.handle_key("x")
    app.handle_key("<esc>")
    assert not app.editing_prompt

    app.start_prompt_edit()
    app.handle_key("<ctrl-c>")
    assert not app.editing_prompt
