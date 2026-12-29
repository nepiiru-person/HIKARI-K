import copy
import json
import os
import threading
import time

import pytest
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
        "title": "Qwen4 35B-A3B",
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
        "title": "Qwen3.5-4B",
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


def test_tui_layout_fits_80x24_and_handles_tiny_terminals():
    client = FakeClient()
    console = Console(record=True, width=80, height=24, force_terminal=True, color_system=None)
    app = tui.TuiApp(client, console)
    app.profiles = [_qwen4_profile()] + [dict(_static_profile(), name=f"m{i}") for i in range(14)]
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
            "server_rss_mb": 512.0, "cpu_pct": 12.0,
            "gpu": [{"index": "0", "used_mib": 1024, "total_mib": 8192, "util_pct": 5, "temp_c": 40}],
        },
    }
    console.print(app.render())
    text = console.export_text()
    assert "MODEL CONFIG" in text and "RESOURCES" in text and "SYSTEM PROMPT" in text
    assert "量子化" in text and "未ロード" in text and "Enter ロード" in text
    assert "You are a helpful assistant" in text
    assert "下に" in text  # scrolling indicator, list does not fit
    lines = text.splitlines()
    assert len(lines) <= 24
    assert max(len(line) for line in lines) <= 80

    tiny = Console(record=True, width=60, height=20)
    tiny_app = tui.TuiApp(client, tiny)
    tiny.print(tiny_app.render())
    tiny_text = tiny.export_text()
    assert "小さすぎます" in tiny_text
    assert "現在:" in tiny_text and "最小: 76x22" in tiny_text


def test_tui_prompt_editor_cursor_and_scrolling():
    client = FakeClient()
    console = Console(record=True, width=80, height=24)
    app = tui.TuiApp(client, console)
    app.settings = {"system_prompt": "abcd"}
    app.start_prompt_edit()
    app.handle_key("<left>")
    app.handle_key("<left>")
    app.handle_key("X")          # abXcd
    assert app.prompt_buffer == "abXcd" and app.prompt_cursor == 3
    app.handle_key("<delete>")   # abXd
    assert app.prompt_buffer == "abXd"
    app.handle_key("<backspace>")  # abd
    assert app.prompt_buffer == "abd"
    app.handle_key("<home>")
    assert app.prompt_cursor == 0
    app.handle_key("<end>")
    assert app.prompt_cursor == 3
    app.handle_key("<enter>")
    for ch in "tail":
        app.handle_key(ch)
    assert app.prompt_buffer == "abd\ntail"
    app.handle_key("<up>")
    assert app.prompt_cursor == 3
    app.handle_key("<down>")
    assert app.prompt_cursor == 7

    # Long prompt stays scrolled to the cursor while editing.
    app.prompt_buffer = "\n".join(f"line {i}" for i in range(30))
    app.prompt_cursor = len(app.prompt_buffer)
    app._editor_scroll = 0
    console.print(app.render())
    text = console.export_text(clear=True)
    assert "line 29" in text
    assert "line 0" not in text
    app.handle_key("<pgup>")
    console.print(app.render())
    scrolled = console.export_text(clear=True)
    assert "line 29" not in scrolled
    assert "line 25" in scrolled


def _minimal_status(server=None, profiles=None):
    return {
        "status": {
            "server": server or {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0},
            "system": {"ram_total_gb": 16.0, "ram_used_gb": 8.0, "ram_pct": 50.0, "server_rss_mb": None, "cpu_pct": 1.0, "gpu": []},
            "system_prompt": "You are a helpful assistant. Answer in the user's language.",
            "default_system_prompt": "You are a helpful assistant. Answer in the user's language.",
            "openai_url": "http://127.0.0.1:8765/v1",
            "openai_running": True,
            "openai_error": "",
        },
        "profiles": profiles,
        "error": None,
    }


def test_tui_surfaces_load_failure_and_completion():
    client = FakeClient()
    app = tui.TuiApp(client, Console(record=True, width=100, height=30))
    app.profiles = [_qwen4_profile(), _static_profile()]
    app._ensure_configs()
    app.status = {"server": {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}}
    app.request_poll = lambda profiles=False: None  # avoid synchronous refresh in test
    app.load_selected()
    assert app._awaiting_load is True
    snap = _minimal_status(server={
        "running": False, "starting": False, "profile": "qwen4-35b-a3b", "options": {}, "ctx": 0,
        "error": "server process exited; see the log",
        "log_tail": "starting...\nerror: invalid argument --moe-cache-mib\n",
    })
    app.apply_snapshot(snap)
    assert app._awaiting_load is False
    assert "ロード失敗" in app.notice
    assert "invalid argument" in app.notice
    assert app.last_load_error
    app.console.print(app._header_panel())
    assert "Load failed" in app.console.export_text(clear=True)

    # Successful load transition reports completion.
    app._awaiting_load = True
    app.apply_snapshot(_minimal_status(server={
        "running": True, "starting": False, "profile": "qwen4-35b-a3b",
        "options": {"quant": "IQ2_XXS", "loop": 3, "vision": False}, "ctx": 163840,
        "error": "", "external": False,
    }))
    assert "ロード完了" in app.notice
    assert app.last_load_error == ""


def test_tui_keeps_selection_and_refuses_external_eject():
    client = FakeClient()
    app = tui.TuiApp(client, Console(record=True, width=100, height=30))
    p1 = dict(_static_profile(), name="model-a")
    p2 = dict(_static_profile(), name="model-b")
    app._set_profiles([p1, p2])
    app.selected = 1
    assert app.current_profile()["name"] == "model-b"
    app.apply_snapshot(_minimal_status(profiles=[p2, p1]))
    assert app.current_profile()["name"] == "model-b"

    app.status = {"server": {"running": True, "starting": False, "external": True,
                             "managed": False, "profile": "", "options": {}, "ctx": 0}}
    app.eject()
    assert client.posts == []
    assert "外部" in app.notice


def _mouse_app(width=100, height=30):
    console = Console(record=True, width=width, height=height, force_terminal=True, color_system=None)
    app = tui.TuiApp(FakeClient(), console)
    app.profiles = [_qwen4_profile(), _static_profile(), dict(_static_profile(), name="ornith-15-9b")]
    app._ensure_configs()
    app.settings = {
        "system_prompt": "\n".join(f"Prompt line {i}" for i in range(40)),
        "openai_url": "http://127.0.0.1:8765/v1",
        "openai_running": True,
    }
    app.status = {
        "server": {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0},
        "system": {
            "ram_total_gb": 16.0, "ram_used_gb": 8.0, "ram_pct": 50.0,
            "server_rss_mb": 512.0, "cpu_pct": 10.0,
            "gpu": [{"index": "0", "used_mib": 1024, "total_mib": 8192, "util_pct": 5, "temp_c": 40}],
        },
    }
    app.request_poll = lambda profiles=False: None
    return app


def _click_target(app, action, arg_marker=None):
    for x0, y0, x1, y1, act, arg in app._clickables:
        if act == action and (arg_marker is None or arg == arg_marker):
            return (x0 + x1) // 2, (y0 + y1) // 2
    raise AssertionError(f"clickable {action!r} / {arg_marker!r} not found")


def test_tui_mouse_click_wheel_and_prompt_scroll():
    app = _mouse_app()
    app.render()
    x, y = _click_target(app, "select_model", 1)
    app.handle_key(f"<click:{x}:{y}>")
    assert app.selected == 1
    app.render()
    x, y = _click_target(app, "select_model", 0)
    app.handle_key(f"<click:{x}:{y}>")
    assert app.selected == 0

    app.render()
    x, y = _click_target(app, "set_quant", "IQ1_S")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.configs["qwen4-35b-a3b"]["quant"] == "IQ1_S"
    assert app.configs["qwen4-35b-a3b"]["loop"] == 2

    app.render()
    x, y = _click_target(app, "toggle_vision")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.configs["qwen4-35b-a3b"]["vision"] is True

    app.render()
    x, y = _click_target(app, "cycle_loop")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.configs["qwen4-35b-a3b"]["loop"] == 3

    app.render()
    x, y = _click_target(app, "edit_context")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal is not None and app.modal["kind"] == "input"
    app.handle_key("<ctrl-u>")
    for ch in "8192":
        app.handle_key(ch)
    app.handle_key("<enter>")
    assert app.modal is None
    assert app.configs["qwen4-35b-a3b"]["ctx"] == 8192

    # Wheel over the prompt panel scrolls the prompt (and keyboard PgUp/PgDn too).
    app.render()
    sx, sy = app._rects["system"][0] + 4, app._rects["system"][1] + 2
    before = app.prompt_scroll
    app.handle_key(f"<wheel:down:{sx}:{sy}>")
    app.render()
    assert app.prompt_scroll == before + 3
    app.handle_key("<pgdn>")
    after_pgdn = app.prompt_scroll
    assert after_pgdn > before
    app.handle_key("<pgup>")
    assert app.prompt_scroll < after_pgdn
    app.handle_key("<home>")
    assert app.prompt_scroll == 0
    app.handle_key("<end>")
    assert app.prompt_scroll > 0
    app.handle_key("<home>")

    # Click on the prompt body enters edit mode and places the cursor there.
    app.render()
    app.handle_key(f"<click:{sx}:{sy}>")
    assert app.editing_prompt is True
    app.render()
    before_buf = app.prompt_buffer
    app.handle_key("Z")
    assert len(app.prompt_buffer) == len(before_buf) + 1
    # PageUp/PageDown move the cursor while editing, never insert H/P characters.
    app.handle_key("<pgup>")
    app.handle_key("<pgdn>")
    assert len(app.prompt_buffer) == len(before_buf) + 1

    # Wheel scrolls the editor view without moving the cursor.
    app.render()
    cursor_before = app.prompt_cursor
    app.handle_key(f"<wheel:down:{sx}:{sy}>")
    app.render()
    assert app.prompt_cursor == cursor_before

    # Leave edit mode, then wheel over the model list moves the selection.
    app.handle_key("<esc>")
    assert app.editing_prompt is False
    app.render()
    mr = app._rects["models"]
    app.selected = 0
    app.handle_key(f"<wheel:down:{mr[0] + 3}:{mr[1] + 6}>")
    assert app.selected == 1


def test_tui_footer_clicks_and_double_click_load():
    app = _mouse_app()
    calls = []
    app.request_poll = lambda profiles=False: calls.append(profiles)
    app.render()
    x, y = _click_target(app, "edit_prompt")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.editing_prompt is True
    app.render()
    x, y = _click_target(app, "cancel_prompt")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.editing_prompt is False

    app.render()
    x, y = _click_target(app, "refresh")
    app.handle_key(f"<click:{x}:{y}>")
    assert calls and calls[-1] is True
    assert app._manual_refresh is True

    app.render()
    x, y = _click_target(app, "quit")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.running is False

    # Two clicks on the same row within the double-click window trigger Load.
    app2 = _mouse_app()
    app2.running = True
    app2.render()
    x, y = _click_target(app2, "select_model", 0)
    app2.handle_key(f"<click:{x}:{y}>")
    app2.handle_key(f"<click:{x}:{y}>")
    assert app2.client.posts[-1][0] == "/api/server/start"

    # Windows-style explicit double-click token works too.
    app3 = _mouse_app()
    app3.render()
    x, y = _click_target(app3, "select_model", 0)
    app3.handle_key(f"<dblclick:{x}:{y}>")
    assert app3.client.posts[-1][0] == "/api/server/start"


def test_posix_sgr_mouse_and_escape_sequences():
    buf = tui._posix_buf
    try:
        cases = [
            (b"\x1b[<0;10;5M", "<click:9:4>"),
            (b"\x1b[<0;10;5m", ""),
            (b"\x1b[<64;3;4M", "<wheel:up:2:3>"),
            (b"\x1b[<65;3;4M", "<wheel:down:2:3>"),
            (b"\x1b[A", "<up>"),
            (b"\x1b[B", "<down>"),
            (b"\x1b[C", "<right>"),
            (b"\x1b[D", "<left>"),
            (b"\x1b[3~", "<delete>"),
        ]
        for raw, expected in cases:
            buf.clear()
            buf.extend(raw)
            assert tui._read_posix_key(0) == expected, raw
        # UTF-8 wide character input
        buf.clear()
        buf.extend("あ".encode("utf-8"))
        assert tui._read_posix_key(0) == "あ"
    finally:
        buf.clear()


@pytest.mark.skipif(os.name != "nt", reason="Windows console INPUT_RECORD translation")
def test_windows_console_translates_arrows_without_h_p_leak_and_mouse():
    from types import SimpleNamespace

    con = tui._WinConsole()

    def key_rec(vk, ch="\x00", repeat=1):
        return SimpleNamespace(EventType=1, Event=SimpleNamespace(KeyEvent=SimpleNamespace(
            bKeyDown=True, wRepeatCount=repeat, wVirtualKeyCode=vk, wVirtualScanCode=0,
            uChar=ch, dwControlKeyState=0,
        )))

    assert con._translate(key_rec(0x26)) == ["<up>"]      # Up: no leftover 'H'
    assert con._translate(key_rec(0x28)) == ["<down>"]    # Down: no leftover 'P'
    assert con._translate(key_rec(0x25)) == ["<left>"]
    assert con._translate(key_rec(0x27)) == ["<right>"]
    assert con._translate(key_rec(0x2E)) == ["<delete>"]
    assert con._translate(key_rec(0x21)) == ["<pgup>"]
    assert con._translate(key_rec(0x22)) == ["<pgdn>"]
    assert con._translate(key_rec(0x0D, "\r")) == ["<enter>"]
    assert con._translate(key_rec(0x43, "C")) == ["C"]
    assert con._translate(key_rec(0, "\x03")) == ["<ctrl-c>"]
    assert con._translate(key_rec(0, "\x13")) == ["<ctrl-s>"]
    assert con._translate(key_rec(0x28, repeat=3)) == ["<down>", "<down>", "<down>"]

    con._viewport_origin = lambda: (0, 0)

    def mouse_rec(button=0, flags=0, x=10, y=4, wheel=0):
        state = (button & 0xFFFF) | ((wheel & 0xFFFF) << 16)
        return SimpleNamespace(EventType=2, Event=SimpleNamespace(MouseEvent=SimpleNamespace(
            dwMousePosition=SimpleNamespace(X=x, Y=y), dwButtonState=state,
            dwControlKeyState=0, dwEventFlags=flags,
        )))

    assert con._translate(mouse_rec(button=1, flags=0)) == ["<click:10:4>"]
    assert con._translate(mouse_rec(button=1, flags=0x0002)) == ["<dblclick:10:4>"]
    assert con._translate(mouse_rec(button=0, flags=0)) == []
    assert con._translate(mouse_rec(flags=0x0004, wheel=120)) == ["<wheel:up:10:4>"]
    assert con._translate(mouse_rec(flags=0x0004, wheel=(-120) & 0xFFFF)) == ["<wheel:down:10:4>"]




class _JsonModelClient:
    def __init__(self):
        self.posts = []
        self.gets = []

    def post(self, path, payload, timeout=20.0):
        self.posts.append((path, dict(payload)))
        if path == "/api/models/json/update":
            return {"ok": True}
        if path == "/api/models/json/add":
            return {"ok": True, "model": {"id": "new-model"}}
        if path == "/api/models/json/delete":
            return {"ok": True}
        if path == "/api/models/quantizations/refresh":
            return {"ok": True}
        if path == "/api/models/download":
            return {"ok": True}
        if path == "/api/models/delete":
            return {"ok": True, "freed_gb": 1.5}
        if path == "/api/settings/openai_port":
            port = payload.get("port")
            return {"ok": True, "openai_port": port,
                    "openai_url": f"http://127.0.0.1:{port}/v1", "openai_running": True}
        return {"ok": True}

    def get(self, path, timeout=2.0):
        self.gets.append(path)
        return {}


def _json_profiles():
    q4 = dict(_qwen4_profile())
    q4.update({
        "in_json": True, "selected_quant": "IQ2_XXS", "context": 163840, "ctx_max": 163840,
        "vision_enabled": False, "favorite": False,
        "hf_url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF",
    })
    q4["variants"] = [
        dict(v, available=True, missing_gb=0.0) for v in q4["variants"]
    ] + [{"quant": "IQ3_FP8", "hint": "未導入", "available": False, "missing_gb": 5.0}]
    static = dict(_static_profile())
    static.update({
        "in_json": True, "selected_quant": "Q4_K_M", "context": 262144, "ctx_max": 262144,
        "vision_enabled": False, "favorite": False,
        "hf_url": "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF",
        "variants": [{"quant": "Q4_K_M", "available": True, "missing_gb": 0.0,
                      "size_gb": 2.74, "hint": ""}],
    })
    return q4, static


def _json_app():
    client = _JsonModelClient()
    console = Console(record=True, width=110, height=34, force_terminal=True, color_system=None)
    app = tui.TuiApp(client, console)
    q4, static = _json_profiles()
    app.profiles = [q4, static]
    app._ensure_configs()
    app.settings = {"system_prompt": "hello", "openai_url": "http://127.0.0.1:8765/v1",
                    "openai_running": True, "openai_port": 8765, "gui_port": 8770,
                    "llama_port": 8766, "models_json": "models.json"}
    app.status = {
        "server": {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0},
        "system": {"ram_total_gb": 16.0, "ram_used_gb": 8.0, "ram_pct": 50.0,
                   "server_rss_mb": None, "cpu_pct": 5.0, "gpu": []},
        "download": None,
    }
    app.request_poll = lambda profiles=False: None
    return app, client


def _type_into_modal(app, text):
    app.handle_key("<ctrl-u>")
    for ch in text:
        app.handle_key(ch)
    app.handle_key("<enter>")


def test_tui_context_text_input_vision_and_json_settings():
    app, client = _json_app()
    # Context is a text input for every model (not a preset cycler).
    app.selected = 1
    app.render()
    x, y = _click_target(app, "edit_context")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal and app.modal["kind"] == "input"
    _type_into_modal(app, "8192")
    assert app.modal is None
    assert app.configs["qwen35-4b"]["ctx"] == 8192
    assert ("/api/models/json/update", {"id": "qwen35-4b", "ctx": 8192}) in client.posts

    # Settings screen: context edit, validation, vision toggle, favorite, rename.
    app.selected = 0
    app.render()
    app.handle_key("s")
    assert app.view == "settings"
    app.render()
    ctx_idx = next(i for i, r in enumerate(app.settings_rows) if r.get("key") == "ctx")
    x, y = _click_target(app, "settings_row", ctx_idx)
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal and "コンテキスト" in app.modal["title"]
    _type_into_modal(app, "32768")
    assert app.modal is None and app.configs["qwen4-35b-a3b"]["ctx"] == 32768

    app.render()
    app.handle_key("<enter>")  # open ctx modal again
    assert app.modal
    _type_into_modal(app, "999999")
    assert app.modal is not None and app.modal.get("error")
    app.handle_key("<esc>")
    assert app.modal is None

    app.render()
    prev_vis = app.configs["qwen4-35b-a3b"]["vision"]
    app.handle_key("v")
    assert app.configs["qwen4-35b-a3b"]["vision"] is (not prev_vis)
    assert any(p[0] == "/api/models/json/update" and p[1].get("vision_enabled") is True
               for p in client.posts)

    app.handle_key("f")
    assert app.current_profile()["favorite"] is True

    # Selecting a missing quantization asks to download it.
    app.render()
    q_idx = next(i for i, r in enumerate(app.settings_rows)
                 if r.get("key") == "quant" and r.get("quant") == "IQ3_FP8")
    x, y = _click_target(app, "settings_row", q_idx)
    app.handle_key(f"<click:{x}:{y}>")
    assert app.configs["qwen4-35b-a3b"]["quant"] == "IQ3_FP8"
    assert app.modal and app.modal["kind"] == "confirm"
    app.handle_key("y")
    assert ("/api/models/download", {"profile": "qwen4-35b-a3b", "quant": "IQ3_FP8"}) in client.posts

    # Model ID is editable and persists to JSON via API.
    app.render()
    id_idx = next(i for i, r in enumerate(app.settings_rows) if r.get("key") == "id")
    app.settings_index = id_idx
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "input"
    _type_into_modal(app, "my-qwen4")
    assert app.modal is None
    assert app.settings_model_id == "my-qwen4"
    assert any(p[0] == "/api/models/json/update" and p[1].get("new_id") == "my-qwen4"
               for p in client.posts)
    assert app.current_profile()["name"] == "my-qwen4"


def test_tui_model_manager_add_download_delete_and_api_screen():
    app, client = _json_app()
    app.render()
    app.handle_key("2")
    assert app.view == "models"
    app.render()
    app.handle_key("a")
    assert app.modal and "Hugging Face URL" in app.modal["title"]
    _type_into_modal(app, "https://huggingface.co/org/demo-GGUF")
    assert app.modal is None
    assert any(p[0] == "/api/models/json/add" and p[1]["url"].endswith("acme-GGUF") is False
               and p[1]["url"].endswith("demo-GGUF") for p in client.posts)

    # Local delete keeps JSON; confirm dialog handles it.
    app.render()
    app.handle_key("d")
    assert app.modal and app.modal["kind"] == "confirm"
    app.handle_key("y")
    assert client.posts[-1][0] == "/api/models/delete"
    assert client.posts[-1][1]["profile"] == "qwen4-35b-a3b"

    # JSON delete uses a separate confirm and different endpoint.
    app.render()
    app.handle_key("x")
    assert app.modal and app.modal["kind"] == "confirm"
    app.handle_key("y")
    assert client.posts[-1] == ("/api/models/json/delete", {"id": "qwen4-35b-a3b"})

    # API screen edits the OpenAI-compatible gateway port.
    app.handle_key("3")
    assert app.view == "api"
    app.render()
    x, y = _click_target(app, "edit_api_port")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal and "ポート" in app.modal["title"]
    _type_into_modal(app, "8775")
    assert app.modal is None
    assert app.settings["openai_port"] == 8775
    assert client.posts[-1] == ("/api/settings/openai_port", {"port": 8775})

    # API screen lists endpoint info and supports scrolling.
    app.console.print(app.render())
    console_text = app.console.export_text(clear=True)
    assert "/v1/chat/completions" in console_text
    assert "/api/models/json/add" in console_text


def test_ctx_popup_overlays_current_screen_and_is_clickable():
    app, _client = _json_app()
    app.handle_key("c")  # context popup from Main
    assert app.modal and app.modal["kind"] == "input"
    app.console.print(app.render())
    text = app.console.export_text(clear=True)
    # underlying screen remains visible and the popup is overlaid in the center
    assert "MODEL CONFIG" in text and "SYSTEM PROMPT" in text
    assert "コンテキスト長" in text
    assert "確定" in text and "キャンセル" in text
    lines = text.splitlines()
    assert len(lines) <= 34
    assert max(len(line) for line in lines) <= 110
    # popup cancel button is mouse-clickable at the overlaid coordinates
    app.render()
    x, y = _click_target(app, "modal_cancel")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal is None
    # Settings screen context row opens the same popup overlay
    app.selected = 0
    app.render()
    app.handle_key("s")
    app.render()
    ctx_idx = next(i for i, r in enumerate(app.settings_rows) if r.get("key") == "ctx")
    app.settings_index = ctx_idx
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "input"
    app.console.print(app.render())
    text2 = app.console.export_text(clear=True)
    assert "MODEL SETTINGS" in text2 and "コンテキスト長" in text2


# ---------------------------------------------------------------------------
# tuning view
# ---------------------------------------------------------------------------
T1 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072"
T2 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-off|ctx131072"
T3 = "qwen4-35b-a3b|IQ1_S|loop3|vision-off|ctx131072"
TSTD = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144"
_TUNING_TITLES = {
    T1: "Qwen4 IQ2_XXS loop1 Vision ON",
    T2: "Qwen4 IQ2_XXS loop1 Vision OFF",
    T3: "Qwen4 IQ1_S loop3 text-only",
    TSTD: "Qwen3.5 4B Q4_K_M ctx262144",
}


class _TuningClient:
    def __init__(self):
        self.posts = []
        self.gets = []
        self.responses = {}

    def post(self, path, payload, timeout=20.0):
        self.posts.append((path, copy.deepcopy(dict(payload))))
        if path in self.responses:
            res = self.responses[path]
            return res(payload) if callable(res) else copy.deepcopy(res)
        return {"ok": True}

    def get(self, path, timeout=2.0):
        self.gets.append(path)
        if path in self.responses:
            res = self.responses[path]
            return res() if callable(res) else copy.deepcopy(res)
        return {}


class _PollClient:
    def __init__(self):
        self.gets = []
        self.status_data = {
            "server": {"running": False, "starting": False},
            "tuning": {"running": False, "job": None},
        }
        self.tuning_data = {"targets": [], "entries": {}}
        self.on_get = None

    def get(self, path, timeout=None):
        self.gets.append(path)
        if path == "/api/status":
            data = copy.deepcopy(self.status_data)
        elif path == "/api/profiles":
            data = {"profiles": []}
        elif path == "/api/tuning":
            data = copy.deepcopy(self.tuning_data)
        else:
            data = {}
        if self.on_get is not None:
            self.on_get(path, data)
        return data


def _tuning_target(key, *, kind=None, title=""):
    model_id, quant, loop_part, vision_part, ctx_part = key.split("|")
    if kind is None:
        kind = "qwen4" if model_id.startswith("qwen4") else "standard"
    return {
        "key": key,
        "model_id": model_id,
        "quant": quant,
        "loop": int(loop_part[len("loop"):]),
        "vision": vision_part == "vision-on",
        "ctx": int(ctx_part[len("ctx"):]),
        "kind": kind,
        "title": title or key,
    }


def _baseline_config_for(key):
    if key.startswith("qwen4"):
        return {
            "cache_mib": 3584, "batch": 4096, "ubatch": 4096, "threads": 8,
            "device": "CUDA0", "mmproj_device": "CPU",
        }
    return {"batch": 512, "ubatch": 128, "threads": 4}


def _tuning_payload(*, entries=None, targets=None, status=None, last_run=None, **extra):
    if targets is None:
        targets = [
            _tuning_target(key, title=_TUNING_TITLES[key])
            for key in (T1, T2, T3, TSTD)
        ]
    keys = [str(t.get("key") or "") for t in targets if isinstance(t, dict)]
    entries = copy.deepcopy(entries or {})
    for key in keys:
        if not key or key in entries:
            continue
        base = _baseline_config_for(key)
        target = next((dict(t) for t in targets if isinstance(t, dict) and t.get("key") == key), {"key": key})
        entries[key] = {
            "key": key,
            "target": target,
            "auto": None,
            "manual": None,
            "active_source": "baseline",
            "auto_ok": False,
            "manual_ok": False,
            "manual_errors": [],
            "warnings": [],
            "metrics": None,
            "baseline": copy.deepcopy(base),
            "config": copy.deepcopy(base),
            "artifact_fingerprint": "art-1",
        }
    payload = {
        "path": "tuning.json",
        "exists": True,
        "hardware": {
            "fingerprint": "hw-tui", "cpu": "Test CPU", "cpu_threads": 8,
            "ram_total_gb": 16.0,
            "gpus": [{"index": 0, "name": "RTX 2080 SUPER", "vram_total_mib": 8192}],
        },
        "targets": targets,
        "entries": entries,
        "store_warnings": [],
        "status": status if status is not None else {"running": False, "job": None},
        "last_run": last_run,
        "logs_dir": "logs/tuning",
    }
    payload.update(extra)
    return payload


def _tuning_app(client=None):
    client = client or _TuningClient()
    console = Console(record=True, width=120, height=36, force_terminal=True, color_system=None)
    app = tui.TuiApp(client, console)
    app.profiles = [_qwen4_profile(), _static_profile()]
    app._ensure_configs()
    app.settings = {
        "system_prompt": "hello",
        "openai_url": "http://127.0.0.1:8765/v1",
        "openai_running": True,
        "openai_port": 8765,
        "gui_port": 8770,
        "llama_port": 8766,
    }
    app.status = {
        "server": {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0},
        "system": {
            "ram_total_gb": 16.0, "ram_used_gb": 8.0, "ram_pct": 50.0,
            "server_rss_mb": None, "cpu_pct": 5.0, "gpu": [],
        },
        "download": None,
    }
    app._polls = []
    app.request_poll = lambda profiles=False, tuning=False: app._polls.append((profiles, tuning))
    return app, client


def _set_target_t1(app):
    app.configs["qwen4-35b-a3b"].update({
        "quant": "IQ2_XXS", "loop": 1, "vision": True, "ctx": 131072,
    })
    app.tuning_index = 0
    app.selected = 0


def _rich_last_run():
    return {
        "id": "job-last",
        "state": "done",
        "mode": "full",
        "title": "Qwen4 IQ2_XXS loop1 Vision ON",
        "key": T1,
        "message": "done",
        "finished_at": "2026-12-29T12:00:00+09:00",
        "saved": True,
        "log_dir": "logs/tuning/job-last",
        "best": {
            "index": 2,
            "metrics": {
                "decode_tok_s_avg": 64.28, "decode_tok_s_min": 58.42,
                "decode_tok_s_max": 68.91, "prefill_tok_s_avg": 1200.5,
                "load_s": 48.5, "ram_peak_mb": 12000,
                "vram_peak_mib": [{"index": 0, "used_mib": 7800}],
                "passes": 2,
            },
            "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
        },
        "warnings": ["example warning"],
    }


def test_tui_tuning_targets_badges_and_summary():
    app, _client = _tuning_app()
    payload = _tuning_payload()
    metrics = {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3}
    payload["entries"][T1].update({
        "manual": {
            "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
            "metrics": metrics,
            "hardware_fingerprint": "hw-tui",
            "updated_at": "2026-12-29T12:00:00+09:00",
        },
        "active_source": "manual",
        "manual_ok": True,
        "metrics": metrics,
        "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
    })
    payload["entries"][T2].update({
        "auto": {
            "config": {"cache_mib": 1792}, "metrics": {"decode_tok_s_avg": 50.0},
            "hardware_fingerprint": "hw-tui", "artifact_fingerprint": "art-1", "mode": "full",
        },
        "active_source": "auto",
        "auto_ok": True,
        "metrics": {"decode_tok_s_avg": 50.0},
        "config": {"cache_mib": 1792, "batch": 4096, "ubatch": 4096, "threads": 4},
    })
    app.tuning = payload

    targets = app._tuning_targets()
    assert [t["key"] for t in targets[:4]] == [T1, T2, T3, TSTD]
    assert len(targets) == 5  # current config differs -> explicit target appended
    cur = targets[-1]
    assert cur["key"] == "qwen4-35b-a3b|IQ2_XXS|loop3|vision-off|ctx163840"
    assert cur["explicit"] is True and cur["kind"] == "qwen4"
    assert "loop3" in cur["title"] and "ctx163840" in cur["title"]

    # Matching current profile is not appended twice.
    _set_target_t1(app)
    targets = app._tuning_targets()
    assert [t["key"] for t in targets] == [T1, T2, T3, TSTD]
    assert all(not t.get("explicit") for t in targets)

    # Missing key/title is synthesized; malformed targets are skipped.
    app.tuning = _tuning_payload(targets=[
        "junk",
        {"model_id": "qwen4-35b-a3b", "quant": "IQ2_XXS", "loop": "bad"},
        {"model_id": "qwen4-35b-a3b", "quant": "IQ2_XXS", "loop": 1,
         "vision": True, "ctx": 131072},
    ], entries={})
    targets = app._tuning_targets()
    assert len(targets) == 1
    assert targets[0]["key"] == T1 and targets[0]["kind"] == "qwen4"
    assert targets[0]["title"] == T1
    assert "explicit" not in targets[0]

    # Badges.
    assert [b[0] for b in app._tuning_badges(
        targets[0], {"manual": {"config": {}}, "auto": {"config": {}}})] == ["[手動]", "[自動]"]
    assert [b[0] for b in app._tuning_badges(
        {"key": T1, "explicit": True}, {"manual": {"config": {}}})] == ["[手動]", "[明示]"]
    assert [b[0] for b in app._tuning_badges(targets[0], {"auto": {"config": {}}})] == ["[自動]"]
    assert [b[0] for b in app._tuning_badges(targets[0], {})] == ["[基準]"]

    # Summary line: manual + metrics + effective config.
    app.tuning = payload
    _set_target_t1(app)
    p = app.current_profile()
    cfg = app.configs[p["name"]]
    line = app._tuning_summary_line(p, cfg)
    assert "チューニング [4 Tuning]: [手動]" in line.plain
    assert "64.20 tok/s (min 58.30)" in line.plain
    assert "cache4608 / batch4096 / ubatch2048 / threads8" in line.plain
    assert "⚠" not in line.plain

    # Baseline summary for another target + warning marker.
    cfg3 = {"quant": "IQ1_S", "loop": 3, "vision": False, "ctx": 131072}
    line = app._tuning_summary_line(p, cfg3)
    assert "[基準]" in line.plain and "cache3584" in line.plain
    app.tuning["entries"][T3]["manual_errors"] = ["bad config"]
    line = app._tuning_summary_line(p, cfg3)
    assert "⚠" in line.plain
    app.tuning["entries"][T3]["resolve_error"] = "boom"
    assert "⚠" in app._tuning_summary_line(p, cfg3).plain
    assert app._tuning_summary_line({}, {}).plain.strip() == "チューニング [4 Tuning]: [基準]"


def test_tui_tuning_view_navigation_render_scroll_and_clickables():
    app, _client = _tuning_app()
    payload = _tuning_payload(last_run=_rich_last_run())
    payload["entries"][T1]["manual"] = {
        "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
        "metrics": {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3, "load_s": 48.5},
        "hardware_fingerprint": "hw-tui",
    }
    payload["entries"][T1].update({
        "active_source": "manual", "manual_ok": True,
        "metrics": {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3},
        "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
        "warnings": ["manual profile was created on different hardware; applying anyway"],
    })
    payload["entries"][T2]["auto"] = {
        "config": {"cache_mib": 1792}, "metrics": {"decode_tok_s_avg": 50.0},
        "hardware_fingerprint": "hw-tui", "artifact_fingerprint": "art-1", "mode": "quick",
    }
    payload["entries"][T2].update({
        "active_source": "auto", "auto_ok": True,
        "metrics": {"decode_tok_s_avg": 50.0},
        "config": {"cache_mib": 1792, "batch": 4096, "ubatch": 4096, "threads": 4},
    })
    app.tuning = payload
    app._polls.clear()

    # Keyboard "4" opens tuning and triggers a tuning poll.
    app.handle_key("4")
    assert app.view == "tuning"
    assert app._polls == [(False, True)]
    assert app.notice == ""

    # Header tab click opens tuning from Main.
    app.handle_key("1")
    assert app.view == "main"
    app.render()
    x, y = _click_target(app, "open_tuning")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.view == "tuning"
    assert app._polls[-1] == (False, True)

    # Tab cycle and Esc return target.
    app.handle_key("1")
    app.handle_key("<tab>")
    assert app.view == "models"
    app.handle_key("<tab>")
    assert app.view == "api"
    app.handle_key("<tab>")
    assert app.view == "tuning"
    app.handle_key("<tab>")
    assert app.view == "main"
    app.handle_key("3")
    app._open_tuning_view()
    assert app._tuning_return_view == "api"
    app.handle_key("<esc>")
    assert app.view == "api"
    app.view = "tuning"
    app._tuning_return_view = "bogus"
    app.handle_key("<esc>")
    assert app.view == "main"

    # Render tuning view with rich payload and check content.
    app.handle_key("4")
    app.tuning_index = 0
    app.console.print(app.render())
    text = app.console.export_text(clear=True)
    for needle in (
        "TUNING TARGETS", "TUNING DETAIL", "[手動]", "[自動]", "[明示]",
        "Qwen4 IQ2_XXS loop1 Vision ON", "logs/tuning",
        "HW指紋: hw-tui", "RTX 2080 SUPER 8192MiB", "適用: 手動プロファイル",
        "decode平均 64.20 tok/s", "TUNING DETAIL [1-",
    ):
        assert needle in text, needle
    app.handle_key("<end>")
    app.console.print(app.render())
    bottom_text = app.console.export_text(clear=True)
    for needle in (
        "前回の実行", "警告", "最良設定", "decode平均 64.28 tok/s",
        "example warning", "logs/tuning/job-last", "最大 68.91", "ロード 48.50s",
    ):
        assert needle in bottom_text, needle
    app.handle_key("<home>")
    for action in (
        "tuning_quick", "tuning_full", "tuning_edit", "tuning_cancel",
        "tuning_reset_manual", "tuning_reset_auto", "tuning_refresh", "back_main",
    ):
        assert any(c[4] == action for c in app._clickables), action

    # Target row click selects that target and resets scroll.
    app.tuning_index = 0
    app.tuning_detail_scroll = 7
    app.render()
    x, y = _click_target(app, "select_tuning_target", 2)
    app.handle_key(f"<click:{x}:{y}>")
    assert app.tuning_index == 2
    assert app.tuning_detail_scroll == 0 and app.tuning_scroll == 0

    # Up/down wraps and resets detail scroll.
    targets = app._tuning_targets()
    assert len(targets) == 5
    app.tuning_index = 0
    app.handle_key("<up>")
    assert app.tuning_index == 4
    app.tuning_detail_scroll = 4
    app.handle_key("<down>")
    assert app.tuning_index == 0 and app.tuning_detail_scroll == 0
    app.handle_key("<up>")
    assert app.tuning_index == 4
    app.tuning_detail_scroll = 4
    app.handle_key("<up>")
    assert app.tuning_index == 3 and app.tuning_detail_scroll == 0

    # Detail scrolling: PgDn/PgUp/Home/End and wheel.
    app.render()
    max_scroll = app._tuning_detail_max_scroll
    page = app._tuning_detail_page
    assert max_scroll > 0 and page >= 1
    app.handle_key("<pgdn>")
    assert app.tuning_detail_scroll == min(page, max_scroll)
    assert app.tuning_scroll == app.tuning_detail_scroll
    app.handle_key("<pgup>")
    assert app.tuning_detail_scroll == 0
    app.handle_key("<end>")
    assert app.tuning_detail_scroll == max_scroll
    app.handle_key("<home>")
    assert app.tuning_detail_scroll == 0
    app.handle_key("<wheel:down:4:10>")
    assert app.tuning_detail_scroll == min(3, max_scroll)
    assert app.tuning_scroll == app.tuning_detail_scroll
    app.handle_key("<wheel:up:4:10>")
    assert app.tuning_detail_scroll == 0
    app._scroll_tuning_detail(10 ** 6)
    assert app.tuning_detail_scroll == max_scroll
    app._scroll_tuning_detail(-10 ** 6)
    assert app.tuning_detail_scroll == 0

    # Rendered screen fits 80x24.
    app.console = Console(record=True, width=80, height=24, force_terminal=True, color_system=None)
    app.handle_key("<pgdn>")
    app.console.print(app.render())
    small = app.console.export_text(clear=True)
    assert "TUNING TARGETS" in small and "TUNING DETAIL" in small
    lines = small.splitlines()
    assert len(lines) <= 24
    assert max(len(line) for line in lines) <= 80


def test_tui_tuning_edit_precedence_typing_saving_and_clicks():
    app, client = _tuning_app()
    base = _tuning_payload()
    _set_target_t1(app)
    app.view = "tuning"
    app.tuning = copy.deepcopy(base)

    # manual.config -> entry.config -> entry.baseline -> {}.
    payload = copy.deepcopy(base)
    payload["entries"][T1]["manual"] = {"config": {"cache_mib": 111}}
    payload["entries"][T1]["config"] = {"cache_mib": 222}
    payload["entries"][T1]["baseline"] = {"cache_mib": 333}
    app.tuning = payload
    app._open_tuning_edit()
    assert app.view == "tuning_edit"
    assert json.loads(app.tuning_edit_buffer) == {"cache_mib": 111}
    assert app.tuning_edit_cursor == len(app.tuning_edit_buffer)
    assert app.tuning_edit_target["key"] == T1
    assert app.tuning_edit_target["target"]["key"] == T1
    assert "手動チューニングJSONを編集中" in app.notice

    payload["entries"][T1]["manual"] = {"metrics": {}}
    app.tuning = payload
    app.view = "tuning"
    app._open_tuning_edit()
    assert json.loads(app.tuning_edit_buffer) == {"cache_mib": 222}

    payload["entries"][T1]["manual"] = None
    app.tuning = payload
    app.view = "tuning"
    app._open_tuning_edit()
    assert json.loads(app.tuning_edit_buffer) == {"cache_mib": 222}

    del payload["entries"][T1]["config"]
    app.tuning = payload
    app.view = "tuning"
    app._open_tuning_edit()
    assert json.loads(app.tuning_edit_buffer) == {"cache_mib": 333}

    payload["entries"][T1].pop("manual", None)
    payload["entries"][T1].pop("config", None)
    payload["entries"][T1].pop("baseline", None)
    app.tuning = payload
    app.view = "tuning"
    app._open_tuning_edit()
    assert app.tuning_edit_buffer == "{}"

    payload["entries"].pop(T1)
    app.tuning = payload
    app.view = "tuning"
    app._open_tuning_edit()
    assert app.tuning_edit_buffer == "{}"

    # No target -> error, view unchanged.
    saved_profiles = app.profiles
    saved_tuning = app.tuning
    app.profiles = []
    app.tuning = {"targets": [], "entries": {}}
    app.view = "main"
    app._open_tuning_edit()
    assert app.view == "main"
    assert "チューニング対象がありません" in app.notice
    app.profiles = saved_profiles
    app.tuning = copy.deepcopy(base)
    _set_target_t1(app)
    app.view = "tuning"

    # Cursor movement and editing operations.
    app._open_tuning_edit()
    app.tuning_edit_buffer = "ab\ncd"
    app.tuning_edit_cursor = 5
    app.tuning_edit_scroll = 0
    app.tuning_edit_scroll_override = False
    app.handle_key("<up>")
    assert app.tuning_edit_cursor == 2
    app.handle_key("<down>")
    assert app.tuning_edit_cursor == 5
    app.handle_key("<home>")
    assert app.tuning_edit_cursor == 3
    app.handle_key("<end>")
    assert app.tuning_edit_cursor == 5
    app.handle_key("<left>")
    assert app.tuning_edit_cursor == 4
    app.handle_key("<right>")
    assert app.tuning_edit_cursor == 5
    app.handle_key("<left>")
    app.handle_key("<delete>")
    assert app.tuning_edit_buffer == "ab\nc" and app.tuning_edit_cursor == 4
    app.handle_key("<backspace>")
    assert app.tuning_edit_buffer == "ab\n" and app.tuning_edit_cursor == 3
    app.handle_key("<tab>")
    assert app.tuning_edit_buffer == "ab\n  " and app.tuning_edit_cursor == 5
    app.handle_key("<enter>")
    assert app.tuning_edit_buffer == "ab\n  \n" and app.tuning_edit_cursor == 6
    app.handle_key("X")
    assert app.tuning_edit_buffer == "ab\n  \nX" and app.tuning_edit_cursor == 7
    app._tuning_edit_inner_h = 1
    app.handle_key("<pgup>")
    assert app.tuning_edit_cursor == 4  # line above, same column clamped
    app.handle_key("<pgup>")
    assert app.tuning_edit_cursor == 1
    app.handle_key("<pgdn>")
    assert app.tuning_edit_cursor == 4
    app.handle_key("<pgdn>")
    assert app.tuning_edit_cursor == 7

    # Long buffer: cursor-follow scroll, wheel override, 80x24 render.
    app.tuning_edit_buffer = "\n".join(f"line{i}" for i in range(25))
    app.tuning_edit_cursor = len(app.tuning_edit_buffer)
    app.tuning_edit_scroll = 0
    app.tuning_edit_scroll_override = False
    body = app._tuning_edit_body(40, 4)
    assert "line24" in body.plain
    assert app.tuning_edit_scroll > 0
    cursor_before = app.tuning_edit_cursor
    app.handle_key("<wheel:up:0:0>")
    assert app.tuning_edit_cursor == cursor_before
    assert app.tuning_edit_scroll_override is True
    up_scroll = app.tuning_edit_scroll
    app.handle_key("<wheel:down:0:0>")
    assert app.tuning_edit_scroll == min(up_scroll + 3, max(0, len(app._tuning_edit_lines()) - app._tuning_edit_inner_h))
    app.console = Console(record=True, width=80, height=24, force_terminal=True, color_system=None)
    app.console.print(app.render())
    edit_text = app.console.export_text(clear=True)
    assert "TUNING JSON" in edit_text
    assert "保存" in edit_text and "キャンセル" in edit_text
    lines = edit_text.splitlines()
    assert len(lines) <= 24
    assert max(len(line) for line in lines) <= 80
    assert any(c[4] == "save_tuning_edit" for c in app._clickables)
    assert any(c[4] == "cancel_tuning_edit" for c in app._clickables)

    # Invalid JSON / non-object / missing key never posts.
    posts_before = len(client.posts)
    app.tuning_edit_buffer = "{broken"
    app.handle_key("<ctrl-s>")
    assert app.notice.startswith("JSONエラー: ")
    assert app.notice_kind == "error"
    assert app.view == "tuning_edit"
    app.tuning_edit_buffer = "[]"
    app.save_tuning_edit()
    assert "JSONはオブジェクト" in app.notice
    assert app.view == "tuning_edit"
    app.tuning_edit_buffer = "{}"
    app.tuning_edit_target = {"key": "", "target": {}}
    app.save_tuning_edit()
    assert "編集対象がありません" in app.notice
    assert len(client.posts) == posts_before

    # Valid save posts key/target/config and returns to tuning view.
    app.tuning_edit_target = {"key": T1, "target": app._tuning_targets()[0], "title": "T1"}
    app.tuning_edit_buffer = json.dumps({"cache_mib": 4608, "batch": 4096, "ubatch": 2048})
    app._polls.clear()
    app.save_tuning_edit()
    assert app.view == "tuning"
    assert app.notice == "手動チューニング設定を保存しました"
    assert app.notice_kind == "ok"
    assert client.posts[-1] == (
        "/api/tuning/manual",
        {
            "key": T1,
            "target": app._tuning_targets()[0],
            "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048},
        },
    )
    assert app._polls[-1] == (False, True)

    # Save failures stay in the editor and report the error.
    app.view = "tuning_edit"
    app.tuning_edit_buffer = "{}"
    client.responses["/api/tuning/manual"] = {"ok": False, "error": "invalid config: x"}
    app.save_tuning_edit()
    assert app.notice == "手動設定保存失敗: invalid config: x"
    assert app.view == "tuning_edit"
    client.responses["/api/tuning/manual"] = None
    app.save_tuning_edit()
    assert app.notice == "手動設定保存失敗: unknown error"
    def raise_post(payload):
        raise RuntimeError("boom")
    client.responses["/api/tuning/manual"] = raise_post
    app.save_tuning_edit()
    assert app.notice == "手動設定保存失敗: boom"
    assert app.view == "tuning_edit"

    # Fallback refresh when polling is unavailable.
    client.responses["/api/tuning/manual"] = {"ok": True}
    refreshed = copy.deepcopy(base)
    refreshed["store_warnings"] = ["fresh"]
    client.responses["/api/tuning"] = refreshed
    app.request_poll = None
    app.save_tuning_edit()
    assert app.view == "tuning"
    assert app.tuning["store_warnings"] == ["fresh"]
    assert "/api/tuning" in client.gets
    app.request_poll = lambda profiles=False, tuning=False: app._polls.append((profiles, tuning))

    # Esc / Ctrl+C cancel edit without quitting the app.
    app.view = "tuning_edit"
    app.handle_key("<esc>")
    assert app.view == "tuning"
    assert app.notice == "編集をキャンセルしました"
    app.view = "tuning_edit"
    app.running = True
    app.handle_key("<ctrl-c>")
    assert app.view == "tuning" and app.running is True

    # Footer buttons save and cancel via mouse clicks.
    app.tuning = copy.deepcopy(base)
    app.view = "tuning"
    app._open_tuning_edit()
    app.render()
    x, y = _click_target(app, "save_tuning_edit")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.view == "tuning"
    app._open_tuning_edit()
    app.render()
    x, y = _click_target(app, "cancel_tuning_edit")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.view == "tuning"
    app.view = "tuning_edit"
    app.render()
    # Non-save/cancel actions are ignored while editing.
    app._invoke_action("back_main", None, False, 0, 0)
    assert app.view == "tuning_edit"


def test_tui_tuning_start_confirm_cancel_reset_and_refresh():
    app, client = _tuning_app()
    app.tuning = _tuning_payload()
    _set_target_t1(app)
    app.view = "tuning"
    app._polls.clear()
    target0 = copy.deepcopy(app._current_tuning_target())

    # Quick start without a loaded model.
    client.responses["/api/tuning/start"] = {
        "ok": True, "running": True, "job": {"id": "j1", "state": "running"},
    }
    app.start_tuning("quick")
    assert client.posts[-1] == (
        "/api/tuning/start",
        {"target": target0, "mode": "quick", "confirm_stop": False},
    )
    assert app.tuning_status["running"] is True
    assert app.notice == "自動チューニング（クイック）を開始しました"
    assert app.notice_kind == "ok"
    assert app._polls[-1] == (False, True)

    # Baseline mode fallback and immediate finished response.
    app.tuning_status = {}
    app._prev_tuning_run = {}
    client.responses["/api/tuning/start"] = {
        "ok": True, "running": False, "job": {"id": "j2", "state": "done", "saved": False},
    }
    app.start_tuning("weird-mode")
    assert client.posts[-1][1]["mode"] == "quick"
    assert app.notice == "自動チューニングを開始しました"

    # Already running -> no post.
    app.tuning_status = {"running": True, "job": {"id": "j1", "state": "running"}}
    posts_before = len(client.posts)
    app.start_tuning("quick")
    assert app.notice == "自動チューニングが実行中です（x で中止）"
    assert len(client.posts) == posts_before

    # Cancel: acknowledgement only, then cancelled transition, then idle.
    app.tuning_status = {"running": True, "job": {"id": "j1", "state": "running"}}
    app._prev_tuning_run = {"running": True, "job_id": "j1", "state": "running"}
    app._polls.clear()
    client.responses["/api/tuning/cancel"] = {"ok": True}
    app.cancel_tuning()
    assert client.posts[-1] == ("/api/tuning/cancel", {})
    assert app.notice == "自動チューニングの中止を要求しました"
    assert app._polls[-1] == (False, True)
    client.responses["/api/tuning/cancel"] = {
        "ok": True, "running": False, "job": {"id": "j1", "state": "cancelled"},
    }
    app.cancel_tuning()
    assert app.notice == "自動チューニングを中止しました"
    assert app.tuning_status["running"] is False
    posts_before = len(client.posts)
    app.cancel_tuning()
    assert app.notice == "実行中の自動チューニングはありません"
    assert len(client.posts) == posts_before
    app.tuning_status = {"running": True, "job": {"id": "j1", "state": "running"}}
    client.responses["/api/tuning/cancel"] = {"ok": False, "error": "nope"}
    app.cancel_tuning()
    assert app.notice == "中止失敗: nope"
    client.responses["/api/tuning/cancel"] = lambda payload: (_ for _ in ()).throw(RuntimeError("boom"))
    app.cancel_tuning()
    assert app.notice == "中止失敗: boom"

    # Loaded server -> confirmation modal; n cancels, y resends confirm_stop.
    app.tuning_status = {}
    app._prev_tuning_run = {}
    client.responses["/api/tuning/cancel"] = {"ok": True}
    client.responses["/api/tuning/start"] = {
        "ok": True, "running": True, "job": {"id": "j3", "state": "running"},
    }
    app.status["server"] = {"running": True, "starting": False, "profile": "", "options": {}, "ctx": 0}
    posts_before = len(client.posts)
    app.handle_key("q")
    assert app.modal and app.modal["kind"] == "confirm"
    assert app.modal["title"] == "自動チューニング開始"
    assert "クイック" in app.modal["message"] and target0["title"] in app.modal["message"]
    assert len(client.posts) == posts_before
    app.handle_key("n")
    assert app.modal is None and len(client.posts) == posts_before
    app.handle_key("q")
    app.handle_key("y")
    assert app.modal is None
    assert client.posts[-1][0] == "/api/tuning/start"
    assert client.posts[-1][1]["confirm_stop"] is True
    assert client.posts[-1][1]["mode"] == "quick"
    assert "クイック" in app.notice

    # Starting state + full mode via "f".
    app.tuning_status = {}
    app._prev_tuning_run = {}
    app.status["server"] = {"running": False, "starting": True, "profile": "", "options": {}, "ctx": 0}
    app.handle_key("f")
    assert app.modal and "フル" in app.modal["message"]
    app.handle_key("<enter>")
    assert client.posts[-1][1]["mode"] == "full"
    assert client.posts[-1][1]["confirm_stop"] is True
    app.status["server"] = {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}

    # needs_confirmation response opens the same modal and resends with confirm_stop.
    app.tuning_status = {"running": False, "job": None}
    app._prev_tuning_run = {}
    confirm_calls = []
    def start_confirm(payload):
        confirm_calls.append(copy.deepcopy(payload))
        if len(confirm_calls) == 1:
            return {"ok": False, "needs_confirmation": True, "loaded": True, "error": "confirm"}
        return {"ok": True, "running": True, "job": {"id": "j4", "state": "running"}}
    client.responses["/api/tuning/start"] = start_confirm
    app.start_tuning("full")
    assert len(confirm_calls) == 1 and confirm_calls[0]["confirm_stop"] is False
    assert app.modal and app.modal["kind"] == "confirm"
    app.handle_key("y")
    assert len(confirm_calls) == 2
    assert confirm_calls[1]["confirm_stop"] is True and confirm_calls[1]["mode"] == "full"
    assert "フル" in app.notice

    # Error responses.
    app.tuning_status = {}
    app._prev_tuning_run = {}
    client.responses["/api/tuning/start"] = {"ok": False, "error": "preflight failed"}
    app.start_tuning("quick")
    assert app.notice == "チューニング開始失敗: preflight failed"
    assert app.notice_kind == "error"
    client.responses["/api/tuning/start"] = {"ok": False}
    app.start_tuning("quick")
    assert app.notice == "チューニング開始失敗: 開始に失敗しました"
    client.responses["/api/tuning/start"] = "bad"
    app.start_tuning("quick")
    assert app.notice == "チューニング開始失敗: invalid response"
    client.responses["/api/tuning/start"] = lambda payload: (_ for _ in ()).throw(RuntimeError("boom"))
    app.start_tuning("quick")
    assert app.notice == "チューニング開始失敗: boom"
    saved_profiles, saved_tuning = app.profiles, app.tuning
    app.profiles = []
    app.tuning = {"targets": [], "entries": {}}
    app.start_tuning("quick")
    assert "チューニング対象がありません" in app.notice
    app.profiles, app.tuning = saved_profiles, saved_tuning

    # Reset confirmation flow for manual and auto profiles.
    payload = _tuning_payload()
    payload["entries"][T1]["manual"] = {"config": {"cache_mib": 4608}}
    payload["entries"][T1]["active_source"] = "manual"
    payload["entries"][T2]["auto"] = {"config": {"cache_mib": 1792}}
    payload["entries"][T2]["active_source"] = "auto"
    app.tuning = payload
    _set_target_t1(app)
    app.tuning_index = 0
    app.request_reset_tuning("auto")
    assert app.modal is None and app.notice == "自動プロファイルはありません"
    posts_before = len(client.posts)
    app.request_reset_tuning("manual")
    assert app.modal and app.modal["kind"] == "confirm"
    assert app.modal["title"] == "手動チューニング削除"
    assert target0["key"] in app.modal["message"]
    app.handle_key("n")
    assert app.modal is None and len(client.posts) == posts_before
    app.request_reset_tuning("manual")
    client.responses["/api/tuning/reset"] = {"ok": True}
    app._polls.clear()
    app.handle_key("y")
    assert client.posts[-1] == ("/api/tuning/reset", {"key": T1, "which": "manual"})
    assert app.notice == "手動プロファイルを削除しました"
    assert app._polls[-1] == (False, True)

    app.tuning_index = 1  # T2 auto-only
    app.request_reset_tuning("auto")
    assert app.modal and app.modal["title"] == "自動チューニング削除"
    app.handle_key("y")
    assert client.posts[-1] == ("/api/tuning/reset", {"key": T2, "which": "auto"})
    assert app.notice == "自動プロファイルを削除しました"

    # Failure responses for reset.
    app.tuning_index = 0
    client.responses["/api/tuning/reset"] = {"ok": False, "error": "bad"}
    app.request_reset_tuning("manual")
    app.handle_key("y")
    assert app.notice == "削除失敗: bad"
    client.responses["/api/tuning/reset"] = lambda payload: (_ for _ in ()).throw(RuntimeError("boom"))
    app.request_reset_tuning("manual")
    app.handle_key("y")
    assert app.notice == "削除失敗: boom"
    # m / a keys open the confirm dialogs.
    client.responses["/api/tuning/reset"] = {"ok": True}
    app.tuning_index = 0
    app.handle_key("m")
    assert app.modal and app.modal["title"] == "手動チューニング削除"
    app.handle_key("n")
    app.tuning_index = 1
    app.handle_key("a")
    assert app.modal and app.modal["title"] == "自動チューニング削除"
    app.handle_key("n")
    app.profiles = []
    app.tuning = {"targets": [], "entries": {}}
    app.modal = None
    app.request_reset_tuning("manual")
    assert "チューニング対象がありません" in app.notice
    app.profiles, app.tuning = saved_profiles, payload

    # Refresh via polling and fallback direct GET.
    _set_target_t1(app)
    client.posts.clear()
    client.gets.clear()
    app._polls.clear()
    app._manual_refresh = False
    app.handle_key("r")
    assert app._manual_refresh is True
    assert app._polls[-1] == (False, True)
    assert app.notice == "更新中…"
    app.request_poll = None
    app._manual_refresh = False
    fresh = _tuning_payload(store_warnings=["from get"])
    client.responses["/api/tuning"] = fresh
    app.handle_key("r")
    assert app.notice == "更新しました"
    assert app.tuning["store_warnings"] == ["from get"]
    assert "/api/tuning" in client.gets
    app.set_notice("", "info")
    client.responses["/api/tuning"] = {}
    app.handle_key("r")
    assert app.notice == ""
    app.request_poll = lambda profiles=False, tuning=False: app._polls.append((profiles, tuning))


def test_tui_tuning_status_transitions_apply_snapshot_and_errors():
    app, client = _tuning_app()
    app._polls.clear()

    app._apply_tuning_status("bad")
    assert app.tuning_status == {}

    app._apply_tuning_status({"running": True, "job": {"id": "j", "state": "running"}})
    assert app.tuning_status["running"] is True
    assert app.tuning_status["job"]["id"] == "j"
    assert app._prev_tuning_run == {"running": True, "job_id": "j", "state": "running"}
    assert app.notice == "" and app._polls == []

    # Done (saved) reports avg from best_metrics and triggers tuning poll.
    app._apply_tuning_status({"running": False, "job": {
        "id": "j", "state": "done", "saved": True,
        "best_metrics": {"decode_tok_s_avg": 64.28},
        "best": {"metrics": {"decode_tok_s_avg": 1.0}},
    }})
    assert app.notice == "自動チューニング完了: 64.28 tok/s（自動プロファイル保存）"
    assert app.notice_kind == "ok"
    assert app._polls[-1] == (False, True)

    # Done (not saved) uses best.metrics + message, kind info.
    app._apply_tuning_status({"running": True, "job": {"id": "j2", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {
        "id": "j2", "state": "done", "saved": False,
        "best": {"metrics": {"decode_tok_s_avg": 60.0}}, "message": "kept existing",
    }})
    assert app.notice == "自動チューニング完了: 60.00 tok/s（kept existing）"
    assert app.notice_kind == "info"

    # Done without metrics or with an overly long message.
    app._apply_tuning_status({"running": True, "job": {"id": "j3", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {
        "id": "j3", "state": "done", "saved": False, "message": "",
    }})
    assert app.notice == "自動チューニング完了"
    app._apply_tuning_status({"running": True, "job": {"id": "j4", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {
        "id": "j4", "state": "done", "saved": False, "message": "x" * 200,
    }})
    assert app.notice == "自動チューニング完了（" + "x" * 100 + "）"

    # Cancelled and error transitions.
    app._apply_tuning_status({"running": True, "job": {"id": "j5", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j5", "state": "cancelled"}})
    assert app.notice == "自動チューニングを中止しました"
    assert app.notice_kind == "info"
    app._apply_tuning_status({"running": True, "job": {"id": "j6", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j6", "state": "error", "error": "OOM"}})
    assert app.notice == "自動チューニング失敗: OOM"
    assert app.notice_kind == "error"
    app._apply_tuning_status({"running": True, "job": {"id": "j7", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j7", "state": "error", "message": "bad thing"}})
    assert app.notice == "自動チューニング失敗: bad thing"
    app._apply_tuning_status({"running": True, "job": {"id": "j8", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j8", "state": "error"}})
    assert app.notice == "自動チューニング失敗: unknown error"
    app._apply_tuning_status({"running": True, "job": {"id": "j9", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j9", "state": "error", "error": "e" * 200}})
    assert app.notice == "自動チューニング失敗: " + "e" * 160

    # No transition notice when previous state was not running.
    app._apply_tuning_status({"running": False, "job": {"id": "j10", "state": "done", "saved": True}})
    app._prev_tuning_run = {}
    app.set_notice("", "info")
    app._apply_tuning_status({"running": False, "job": {"id": "j11", "state": "done", "saved": True}})
    assert app.notice == ""
    app._apply_tuning_status({"running": False, "job": "bad"})
    assert app.tuning_status == {"running": False, "job": None}

    # _apply_tuning_data ignores invalid payloads, clamps selection, applies status.
    app.tuning = {"sentinel": True}
    app._apply_tuning_data(None)
    app._apply_tuning_data({})
    app._apply_tuning_data({"ok": False})
    assert app.tuning == {"sentinel": True}
    app._apply_tuning_data({"ok": False, "entries": {}, "targets": []})
    assert app.tuning == {"ok": False, "entries": {}, "targets": []}
    payload = _tuning_payload(status={"running": True, "job": {"id": "snap", "state": "running"}})
    app.tuning_index = 99
    app._tuning_dirty = True
    app._apply_tuning_data(payload)
    assert app.tuning["entries"][T1]["active_source"] == "baseline"
    assert app._tuning_dirty is False
    assert app.tuning_status == {"running": True, "job": {"id": "snap", "state": "running"}}
    assert app.tuning_index == len(app._tuning_targets()) - 1

    # apply_snapshot applies status/profiles/tuning and manual refresh notice.
    app2, client2 = _tuning_app()
    payload2 = _tuning_payload(status={"running": True, "job": {"id": "job-9", "state": "running"}})
    status = copy.deepcopy(_minimal_status()["status"])
    status["server"] = {
        "running": True, "starting": False, "profile": "qwen4-35b-a3b",
        "options": {}, "ctx": 131072, "external": False,
    }
    status["tuning"] = {"running": True, "job": {"id": "job-9", "state": "running"}}
    app2._manual_refresh = True
    assert app2.apply_snapshot({
        "status": status,
        "profiles": [_qwen4_profile(), _static_profile()],
        "tuning": payload2,
    }) is True
    assert app2.connected is True and app2._manual_refresh is False
    assert app2.tuning["entries"][T1]["artifact_fingerprint"] == "art-1"
    assert app2.tuning_status["running"] is True
    assert app2.notice == "更新しました" and app2.notice_kind == "ok"

    assert app2.apply_snapshot({"error": "down"}) is True
    assert app2.connected is False
    assert app2.notice == "API接続エラー: down" and app2.notice_kind == "error"
    assert app2.apply_snapshot("bad") is False

    # refresh_tuning error / unsupported-client notices.
    client2.responses["/api/tuning"] = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    assert app2.refresh_tuning(notify=True) is False
    assert app2.notice == "チューニング情報取得失敗: boom"
    app2.client = object()
    assert app2.refresh_tuning(notify=True) is False
    assert "API未対応" in app2.notice


def test_tui_snapshot_poller_tuning_trigger_and_fast_interval():
    # _trigger_poll backward compatibility.
    app = tui.TuiApp(FakeClient(), Console(record=True, width=100, height=30))
    app.request_poll = None
    assert app._trigger_poll() is False
    calls = []
    app.request_poll = lambda profiles=False: calls.append(profiles)
    assert app._trigger_poll(tuning=True) is True
    assert calls == [False]
    calls2 = []
    app.request_poll = lambda: calls2.append("x")
    assert app._trigger_poll() is True
    assert calls2 == ["x"]
    calls3 = []
    app.request_poll = lambda profiles=False, tuning=False: calls3.append((profiles, tuning))
    app._manual_refresh = False
    assert app._trigger_poll(profiles=True, tuning=True, manual=True) is True
    assert calls3 == [(True, True)]
    assert app._manual_refresh is True
    assert app.notice == "更新中…"

    # Idle poller: initial snapshot fetches all three endpoints; trigger(tuning=True)
    # refreshes tuning without waiting for the 60s tuning interval.
    client = _PollClient()
    first = threading.Event()
    second = threading.Event()
    tune_times = []
    def on_get(path, data):
        if path == "/api/tuning":
            tune_times.append(time.time())
            if len(tune_times) == 1:
                first.set()
            elif len(tune_times) == 2:
                second.set()
    client.on_get = on_get
    poller = tui.SnapshotPoller(
        client, status_interval=0.05, profiles_interval=60.0, tuning_interval=60.0,
    )
    try:
        poller.start()
        assert first.wait(2.0)
        snap = None
        deadline = time.time() + 2.0
        while time.time() < deadline:
            snap = poller.take()
            if isinstance(snap, dict) and snap.get("tuning"):
                break
            time.sleep(0.01)
        assert isinstance(snap, dict)
        assert snap["tuning"] == client.tuning_data
        assert snap["profiles"] == []
        assert isinstance(snap["status"], dict)
        assert client.gets.count("/api/profiles") == 1
        poller.trigger(tuning=True)
        assert second.wait(2.0)
        snap2 = None
        deadline = time.time() + 2.0
        while time.time() < deadline:
            snap2 = poller.take()
            if isinstance(snap2, dict) and snap2.get("tuning"):
                break
            time.sleep(0.01)
        assert isinstance(snap2, dict) and snap2["tuning"] == client.tuning_data
        assert client.gets.count("/api/tuning") >= 2
        assert client.gets.count("/api/profiles") == 1
    finally:
        poller.stop()
        poller.join(2.0)
    assert not poller.is_alive()

    # While status["tuning"]["running"] is true, tuning is refreshed ~1s
    # despite a 60s tuning_interval.
    client2 = _PollClient()
    client2.status_data = {
        "server": {"running": False, "starting": False},
        "tuning": {"running": True, "job": {"id": "j", "state": "running"}},
    }
    times2 = []
    second_run = threading.Event()
    def on_get2(path, data):
        if path == "/api/tuning":
            times2.append(time.time())
            if len(times2) >= 2:
                second_run.set()
    client2.on_get = on_get2
    poller2 = tui.SnapshotPoller(
        client2, status_interval=0.05, profiles_interval=60.0, tuning_interval=60.0,
    )
    try:
        poller2.start()
        assert second_run.wait(2.5)
    finally:
        poller2.stop()
        poller2.join(2.0)
    assert not poller2.is_alive()
    assert len(times2) >= 2
    assert 0.7 <= times2[1] - times2[0] <= 2.2

    # Status fetch errors surface in the snapshot.
    class _ErrClient:
        def get(self, path, timeout=None):
            raise RuntimeError("down")

    poller3 = tui.SnapshotPoller(_ErrClient(), status_interval=60.0)
    try:
        poller3.start()
        snap3 = None
        deadline = time.time() + 2.0
        while time.time() < deadline:
            snap3 = poller3.take()
            if snap3:
                break
            time.sleep(0.01)
    finally:
        poller3.stop()
        poller3.join(2.0)
    assert isinstance(snap3, dict)
    assert "RuntimeError: down" in snap3["error"]
    assert poller3.is_alive() is False
