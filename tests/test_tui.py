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
# tuning (Main "n" dialog)
# ---------------------------------------------------------------------------
T1 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072"
T2 = "qwen4-35b-a3b|IQ2_XXS|loop1|vision-off|ctx131072"
T3 = "qwen4-35b-a3b|IQ1_S|loop3|vision-off|ctx131072"
TSTD = "qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144"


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
            _tuning_target(key, title=f"Target {i}")
            for i, key in enumerate((T1, T2, T3, TSTD), 1)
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
    app.selected = 0


def _open_tuning_modal(app, *, level=None, variants=False, name="Test Tune"):
    app.handle_key("n")
    assert app.modal and app.modal["kind"] == "input"
    assert app.modal["title"] == "新規チューニング作成"
    app.handle_key("<ctrl-u>")
    for ch in name:
        app.handle_key(ch)
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "tuning_options"
    if level:
        app.handle_key({"light": "1", "medium": "2", "full": "3"}[level])
    if variants:
        app.handle_key("v")
    return app.modal


def test_tui_main_tuning_dialog_options_and_summary():
    app, client = _tuning_app()
    payload = _tuning_payload()
    metrics = {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3}
    payload["entries"][T1].update({
        "manual": {
            "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
            "metrics": metrics,
            "hardware_fingerprint": "hw-tui",
        },
        "active_source": "manual",
        "manual_ok": True,
        "metrics": metrics,
        "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
    })
    app.tuning = payload
    _set_target_t1(app)
    app.view = "main"
    app.console.print(app.render())
    text = app.console.export_text(clear=True)
    assert "1 Main" in text and "2 Models" in text and "3 API" in text
    assert "4 Tuning" not in text
    assert "n チューニング" in text
    assert "チューニング [n]: [手動]" in text
    assert "64.20 tok/s" in text
    assert "cache4608" in text and "batch4096" in text

    # Clicking the Main tuning line / footer token starts new tuning (name input).
    app.render()
    x, y = _click_target(app, "open_tuning")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal and app.modal["kind"] == "input"
    assert app.modal["title"] == "新規チューニング作成"
    app.handle_key("<esc>")
    assert app.modal is None

    # Key "4" no longer switches tabs; "n" opens the name input dialog.
    app.handle_key("4")
    assert app.view == "main" and app.modal is None
    app.handle_key("n")
    assert app.view == "main"
    assert app.modal and app.modal["kind"] == "input"
    assert app.modal["title"] == "新規チューニング作成"
    assert app.modal["buffer"] == "qwen4-35b-a3b IQ2_XXS loop1 Vision ON ctx131072"
    assert "チューニング名" in app.modal["hint"]
    # Empty and too-long names are rejected without closing the dialog.
    app.handle_key("<ctrl-u>")
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "input"
    assert "チューニング名を入力してください" in app.modal.get("error", "")
    app.handle_key("<ctrl-u>")
    for ch in "x" * 81:
        app.handle_key(ch)
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "input"
    assert "80文字以内" in app.modal.get("error", "")
    # Type a custom name and continue to the options dialog.
    app.handle_key("<ctrl-u>")
    for ch in "My Qwen4 Tune":
        app.handle_key(ch)
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "tuning_options"
    assert app.modal["level"] == "medium"
    assert app.modal["search_variants"] is False
    assert app.modal["title"] == "モデルをチューニング"
    assert app.modal["name"] == "My Qwen4 Tune"
    assert app.modal["target"]["key"] == T1
    app.console.print(app.render())
    text = app.console.export_text(clear=True)
    for needle in (
        "モデルをチューニング", "対象:", "名前: My Qwen4 Tune", T1,
        "light", "medium", "full", "ctx・量子化も探索", "開始", "キャンセル",
        "選択中の量子化・ctx の設定のみを探索します",
    ):
        assert needle in text, needle

    # Keyboard: 1/2/3 select levels, arrows cycle, v/t toggle variant search.
    app.handle_key("1")
    assert app.modal["level"] == "light"
    app.handle_key("3")
    assert app.modal["level"] == "full"
    app.handle_key("<left>")
    assert app.modal["level"] == "medium"
    app.handle_key("<right>")
    assert app.modal["level"] == "full"
    app.handle_key("<up>")
    assert app.modal["level"] == "medium"
    app.handle_key("<down>")
    assert app.modal["level"] == "full"
    app.handle_key("v")
    assert app.modal["search_variants"] is True
    app.handle_key("t")
    assert app.modal["search_variants"] is False
    app.handle_key("v")
    assert app.modal["search_variants"] is True
    app.console.print(app.render())
    text = app.console.export_text(clear=True)
    assert "[x] ctx・量子化も探索" in text
    assert "現在の量子化・ctx に加えて候補を比較します" in text

    # Mouse: click level and checkbox, then 80x24 fits.
    app.render()
    x, y = _click_target(app, "modal_tune_level", "light")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal["level"] == "light"
    app.render()
    x, y = _click_target(app, "modal_tune_toggle")
    app.handle_key(f"<click:{x}:{y}>")
    assert app.modal["search_variants"] is False
    app.console = Console(record=True, width=80, height=24, force_terminal=True, color_system=None)
    app.console.print(app.render())
    small = app.console.export_text(clear=True)
    assert "モデルをチューニング" in small and "light" in small and "開始" in small
    lines = small.splitlines()
    assert len(lines) <= 24
    assert max(len(line) for line in lines) <= 80
    assert any(c[4] == "modal_tune_start" for c in app._clickables)
    assert any(c[4] == "modal_cancel" for c in app._clickables)

    # Esc cancels without posting.
    app.handle_key("<esc>")
    assert app.modal is None and client.posts == []
    app.handle_key("n")
    assert app.modal and app.modal["kind"] == "input"
    app.handle_key("<esc>")
    assert app.modal is None and client.posts == []
    assert app.notice == "キャンセルしました"

    # No selected model and no targets -> error notice, no dialog.
    saved_profiles = app.profiles
    saved_tuning = app.tuning
    app.profiles = []
    app.tuning = {}
    app.handle_key("n")
    assert app.modal is None
    assert "チューニングするモデルが選択されていません" in app.notice
    app.profiles = saved_profiles
    app.tuning = saved_tuning


def test_tui_load_tuning_selection_menu_and_named_load():
    app, client = _tuning_app()
    app.tuning = _tuning_payload()
    _set_target_t1(app)
    app.view = "main"
    named = {
        "name": "Fast Config",
        "model_id": "qwen4-35b-a3b",
        "target": {
            "key": T1,
            "model_id": "qwen4-35b-a3b", "quant": "IQ2_XXS", "loop": 1,
            "vision": True, "ctx": 131072, "kind": "qwen4",
            "title": "Qwen4 IQ2_XXS loop1 Vision ON ctx131072",
        },
        "config": {"cache_mib": 2048},
        "metrics": {"decode_tok_s_avg": 55.5, "decode_tok_s_min": 52.0},
    }
    iq1_named = {
        "name": "IQ1 Tune",
        "model_id": "qwen4-35b-a3b",
        "target": _tuning_target("qwen4-35b-a3b|IQ1_S|loop2|vision-off|ctx65536"),
        "config": {"cache_mib": 2048},
        "metrics": {"decode_tok_s_avg": 60.0},
    }
    ctx_named = {
        "name": "64k Tune",
        "model_id": "qwen4-35b-a3b",
        "target": _tuning_target("qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx65536"),
        "config": {"cache_mib": 2048},
    }
    app.tuning["named_tunings"] = [named, iq1_named, ctx_named]
    client.responses["/api/server/start"] = {"ok": True}
    client.posts.clear()
    app._polls.clear()

    # Loading a model with compatible named tunings opens the load-time selection modal.
    app.load_selected()
    assert app.modal and app.modal["kind"] == "load_tuning_menu"
    assert app.modal["profile_name"] == "qwen4-35b-a3b"
    items = app.modal["items"]
    # 互換性のない（量子化/ctx が違う）チューニングは表示しない
    assert [i["name"] for i in items] == ["Fast Config"]
    app.console.print(app.render())
    text = app.console.export_text(clear=True)
    for needle in (
        "モデルをロード", "ロードするチューニングを選択:",
        "現在の設定でロード（チューニングなし）", "Fast Config",
        "[IQ2_XXS · ctx131072 · 55.50 tok/s (min 52.00)]",
        "＋ 新規作成（チューニング開始）", "キャンセル",
    ):
        assert needle in text, needle
    assert "IQ1 Tune" not in text and "64k Tune" not in text
    assert app.modal["index"] == 0
    app.handle_key("<up>")
    assert app.modal["index"] == 2
    app.handle_key("<down>")
    assert app.modal["index"] == 0
    app.handle_key("<down>")
    assert app.modal["index"] == 1
    # Enter on the named tuning loads with tuning_name (target already matches the current config).
    app.handle_key("<enter>")
    assert app.modal is None
    assert app.configs["qwen4-35b-a3b"]["quant"] == "IQ2_XXS"
    assert app.configs["qwen4-35b-a3b"]["loop"] == 1
    assert app.configs["qwen4-35b-a3b"]["vision"] is True
    assert app.configs["qwen4-35b-a3b"]["ctx"] == 131072
    assert client.posts[-1] == ("/api/server/start", {
        "profile": "qwen4-35b-a3b", "ctx": 131072,
        "quant": "IQ2_XXS", "vision": True, "loop": 1,
        "tuning_name": "Fast Config",
    })
    assert "Fast Config" in app.notice
    assert app._awaiting_load is True

    # Current-config row loads without tuning_name.
    _set_target_t1(app)
    app.status["server"] = {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}
    app.load_selected()
    assert app.modal and app.modal["kind"] == "load_tuning_menu"
    app.handle_key("<enter>")  # index 0
    assert app.modal is None
    assert client.posts[-1] == ("/api/server/start", {
        "profile": "qwen4-35b-a3b", "ctx": 131072,
        "quant": "IQ2_XXS", "vision": True, "loop": 1,
    })
    assert "tuning_name" not in client.posts[-1][1]

    # Mouse click on named row performs the named load.
    app.status["server"] = {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}
    app.load_selected()
    app.render()
    x, y = _click_target(app, "modal_load_select", 1)
    app.handle_key(f"<click:{x}:{y}>")
    assert client.posts[-1][1]["tuning_name"] == "Fast Config"
    assert client.posts[-1][1]["quant"] == "IQ2_XXS"

    # Last row starts new tuning (name input); Esc cancels back to Main.
    app.status["server"] = {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}
    app.load_selected()
    assert app.modal["kind"] == "load_tuning_menu"
    app.modal["index"] = 2
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "input"
    assert app.modal["title"] == "新規チューニング作成"
    app.handle_key("<esc>")
    assert app.modal is None
    app.load_selected()
    app.handle_key("a")
    assert app.modal and app.modal["kind"] == "input"
    app.handle_key("<esc>")
    assert app.modal is None

    # 80x24 layout fits.
    app.console = Console(record=True, width=80, height=24, force_terminal=True, color_system=None)
    app.load_selected()
    app.console.print(app.render())
    small = app.console.export_text(clear=True)
    lines = small.splitlines()
    assert len(lines) <= 24 and max(len(line) for line in lines) <= 80
    assert "Fast Config" in small
    app.handle_key("<esc>")

    # Named tunings for another model do not trigger the modal.
    app.selected = 1
    client.posts.clear()
    app.load_selected()
    assert app.modal is None
    assert client.posts[-1][0] == "/api/server/start"
    assert "tuning_name" not in client.posts[-1][1]

    # 同じモデルでも互換性のないチューニングしかない場合はモーダルを出さず直接ロードする。
    app.selected = 0
    _set_target_t1(app)
    app.tuning["named_tunings"] = [iq1_named, ctx_named]
    app.status["server"] = {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}
    client.posts.clear()
    app.load_selected()
    assert app.modal is None
    assert client.posts[-1][0] == "/api/server/start"
    assert "tuning_name" not in client.posts[-1][1]


def test_tui_named_tunings_filter_only_compatible_target():
    app, _ = _tuning_app()
    _set_target_t1(app)
    app.tuning["named_tunings"] = [
        {"name": "IQ2 131k", "model_id": "qwen4-35b-a3b", "target": _tuning_target(T1)},
        {"name": "IQ2 64k", "model_id": "qwen4-35b-a3b",
         "target": _tuning_target("qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx65536")},
        {"name": "IQ2 vision off", "model_id": "qwen4-35b-a3b", "target": _tuning_target(T2)},
        {"name": "IQ2 loop2", "model_id": "qwen4-35b-a3b",
         "target": _tuning_target("qwen4-35b-a3b|IQ2_XXS|loop2|vision-on|ctx131072")},
        {"name": "IQ1 131k", "model_id": "qwen4-35b-a3b", "target": _tuning_target(T3)},
        {"name": "other model", "model_id": "qwen3.5-4b", "target": _tuning_target(TSTD)},
    ]
    assert [r["name"] for r in app._named_tunings_for()] == ["IQ2 131k"]
    # IQ1_S に切り替えると IQ2 のチューニングは候補から消え、IQ1 の一致だけが残る
    app.configs["qwen4-35b-a3b"].update({
        "quant": "IQ1_S", "loop": 3, "vision": False, "ctx": 131072,
    })
    assert [r["name"] for r in app._named_tunings_for()] == ["IQ1 131k"]
    # 標準モデルは quant/ctx/Vision が一致する target だけ
    app.selected = 1
    app.configs["qwen35-4b"].update({"quant": "Q4_K_M", "ctx": 262144, "vision": False})
    app.tuning["named_tunings"].append({
        "name": "Std fast", "model_id": "qwen35-4b",
        "target": _tuning_target(TSTD, kind="standard"),
    })
    assert [r["name"] for r in app._named_tunings_for()] == ["Std fast"]


def test_tui_main_tuning_start_confirm_cancel_and_errors():
    app, client = _tuning_app()
    app.tuning = _tuning_payload()
    _set_target_t1(app)
    app.view = "main"
    target0 = app._profile_tuning_target()
    assert target0["key"] == T1

    client.responses["/api/tuning/start"] = {
        "ok": True, "running": True,
        "job": {"id": "j1", "state": "running", "mode": "light",
                "total_screen": 4, "completed_screen": 1},
    }
    _open_tuning_modal(app, level="light", variants=True)
    app._polls.clear()
    app.handle_key("<enter>")
    assert app.modal is None
    assert client.posts[-1] == ("/api/tuning/start", {
        "target": target0, "mode": "light",
        "confirm_stop": False, "search_variants": True,
        "name": "Test Tune",
    })
    assert app.tuning_status["running"] is True
    assert app.notice == "自動チューニング（light・ctx/量子化探索）を開始しました"
    assert app.notice_kind == "ok"
    assert app._polls[-1] == (False, True)
    app.console.print(app._header_panel())
    header = app.console.export_text(clear=True)
    assert "Tuning…" in header and "light" in header and "1/4" in header

    # Immediate finished response.
    app.tuning_status = {}
    app._prev_tuning_run = {}
    client.responses["/api/tuning/start"] = {
        "ok": True, "running": False, "job": {"id": "j2", "state": "done"}}
    _open_tuning_modal(app, level="medium", variants=False)
    app.handle_key("<enter>")
    assert client.posts[-1][1]["mode"] == "medium"
    assert client.posts[-1][1]["search_variants"] is False
    assert app.notice == "自動チューニングを開始しました"

    # needs_confirmation opens the confirm modal and resends confirm_stop.
    app.tuning_status = {}
    app._prev_tuning_run = {}
    confirm_calls = []
    def start_confirm(payload):
        confirm_calls.append(copy.deepcopy(payload))
        if len(confirm_calls) == 1:
            return {"ok": False, "needs_confirmation": True, "loaded": True, "error": "confirm"}
        return {"ok": True, "running": True, "job": {"id": "j3", "state": "running"}}
    client.responses["/api/tuning/start"] = start_confirm
    _open_tuning_modal(app, level="full", variants=True)
    app.handle_key("<enter>")
    assert len(confirm_calls) == 1 and confirm_calls[0]["confirm_stop"] is False
    assert app.modal and app.modal["kind"] == "confirm"
    assert app.modal["title"] == "自動チューニング開始"
    assert "full" in app.modal["message"]
    assert "ctx・量子化探索" in app.modal["message"]
    assert target0["title"] in app.modal["message"]
    assert "名前: Test Tune" in app.modal["message"]
    app.handle_key("y")
    assert len(confirm_calls) == 2
    assert confirm_calls[1]["confirm_stop"] is True
    assert confirm_calls[1]["mode"] == "full" and confirm_calls[1]["search_variants"] is True
    assert "full・ctx/量子化探索" in app.notice

    # Loaded server (local state) asks before posting.
    app.tuning_status = {}
    app._prev_tuning_run = {}
    client.responses["/api/tuning/start"] = {
        "ok": True, "running": True, "job": {"id": "j4", "state": "running"}}
    app.status["server"] = {"running": True, "starting": False, "profile": "", "options": {}, "ctx": 0}
    posts_before = len(client.posts)
    _open_tuning_modal(app, level="light", variants=False)
    app.handle_key("<enter>")
    assert app.modal and app.modal["kind"] == "confirm"
    assert "light" in app.modal["message"] and target0["title"] in app.modal["message"]
    assert len(client.posts) == posts_before
    app.handle_key("n")
    assert app.modal is None and len(client.posts) == posts_before
    _open_tuning_modal(app, level="light", variants=False)
    app.handle_key("<enter>")
    app.handle_key("y")
    assert client.posts[-1][1]["confirm_stop"] is True
    assert client.posts[-1][1]["mode"] == "light"
    assert "light" in app.notice
    app.status["server"] = {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}

    # Error responses.
    for response, expected in (
        ({"ok": False, "error": "preflight failed"}, "チューニング開始失敗: preflight failed"),
        ({"ok": False}, "チューニング開始失敗: 開始に失敗しました"),
        ("bad", "チューニング開始失敗: invalid response"),
    ):
        app.tuning_status = {"running": False, "job": None}
        app._prev_tuning_run = {}
        client.responses["/api/tuning/start"] = response
        _open_tuning_modal(app, level="light", variants=False)
        app.handle_key("<enter>")
        assert app.notice == expected
        assert app.notice_kind == "error"
    app.tuning_status = {"running": False, "job": None}
    app._prev_tuning_run = {}
    client.responses["/api/tuning/start"] = lambda payload: (_ for _ in ()).throw(RuntimeError("boom"))
    _open_tuning_modal(app, level="light", variants=False)
    app.handle_key("<enter>")
    assert app.notice == "チューニング開始失敗: boom"

    # While running, "n" opens a cancel confirmation.
    app.tuning_status = {"running": True, "job": {"id": "j5", "state": "running"}}
    app._prev_tuning_run = {"running": True, "job_id": "j5", "state": "running"}
    client.posts.clear()
    client.responses["/api/tuning/cancel"] = {
        "ok": True, "running": False, "job": {"id": "j5", "state": "cancelled"}}
    app.handle_key("n")
    assert app.modal and app.modal["kind"] == "confirm"
    assert app.modal["title"] == "自動チューニング中止"
    assert client.posts == []
    app.handle_key("n")
    assert app.modal is None and client.posts == []
    app.handle_key("n")
    app.handle_key("y")
    assert client.posts[-1] == ("/api/tuning/cancel", {})
    assert app.notice == "自動チューニングを中止しました"
    assert app.tuning_status["running"] is False
    posts_before = len(client.posts)
    app.cancel_tuning()
    assert app.notice == "実行中の自動チューニングはありません"
    assert len(client.posts) == posts_before
    # Cancel failure / exception paths.
    app.tuning_status = {"running": True, "job": {"id": "j6", "state": "running"}}
    client.responses["/api/tuning/cancel"] = {"ok": False, "error": "nope"}
    app.cancel_tuning()
    assert app.notice == "中止失敗: nope"
    client.responses["/api/tuning/cancel"] = lambda payload: (_ for _ in ()).throw(RuntimeError("boom"))
    app.cancel_tuning()
    assert app.notice == "中止失敗: boom"


def test_tui_tuning_summary_status_completion_and_snapshot():
    app, client = _tuning_app()
    payload = _tuning_payload()
    metrics = {"decode_tok_s_avg": 64.2, "decode_tok_s_min": 58.3}
    payload["entries"][T1].update({
        "manual": {
            "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
            "metrics": metrics, "hardware_fingerprint": "hw-tui",
        },
        "active_source": "manual", "manual_ok": True, "metrics": metrics,
        "config": {"cache_mib": 4608, "batch": 4096, "ubatch": 2048, "threads": 8},
    })
    app.tuning = payload
    _set_target_t1(app)
    p = app.current_profile()
    cfg = app.configs[p["name"]]
    line = app._tuning_summary_line(p, cfg)
    assert "チューニング [n]: [手動]" in line.plain
    assert "64.20 tok/s (min 58.30)" in line.plain
    assert "cache4608 / batch4096 / ubatch2048 / threads8" in line.plain
    assert "⚠" not in line.plain
    cfg3 = {"quant": "IQ1_S", "loop": 3, "vision": False, "ctx": 131072}
    line = app._tuning_summary_line(p, cfg3)
    assert "[基準]" in line.plain and "cache3584" in line.plain
    app.tuning["entries"][T3]["manual_errors"] = ["bad config"]
    assert "⚠" in app._tuning_summary_line(p, cfg3).plain
    app.tuning["entries"][T3]["resolve_error"] = "boom"
    assert "⚠" in app._tuning_summary_line(p, cfg3).plain
    assert app._tuning_summary_line({}, {}).plain.strip() == "チューニング [n]: [基準]"

    # Header priority: disconnected > tuning > loading > loaded > failed > idle.
    def header_text():
        app.console.print(app._header_panel())
        return app.console.export_text(clear=True)

    app.connected = False
    app.tuning_status = {"running": True, "job": {"mode": "light", "total_screen": 4,
                                                  "completed_screen": 1}}
    assert "API disconnected" in header_text()
    app.connected = True
    app.status["server"] = {"running": False, "starting": True, "profile": "", "options": {}, "ctx": 0}
    h = header_text()
    assert "Tuning…" in h and "light" in h and "1/4" in h and "Loading…" not in h
    app.tuning_status = {}
    h = header_text()
    assert "Loading…" in h
    app.status["server"] = {"running": True, "starting": False, "profile": "qwen4-35b-a3b",
                            "options": {}, "ctx": 131072, "external": True}
    assert "Loaded (external)" in header_text()
    app.status["server"] = {"running": False, "starting": False, "profile": "", "options": {}, "ctx": 0}
    app.last_load_error = "boom"
    assert "Load failed" in header_text()
    app.last_load_error = ""
    assert "Not loaded" in header_text()

    # Tuning status transitions (normal and variant completion).
    app._polls.clear()
    app._apply_tuning_status("bad")
    assert app.tuning_status == {}
    app._apply_tuning_status({"running": True, "job": {"id": "j", "state": "running"}})
    assert app.tuning_status["running"] is True
    assert app._prev_tuning_run == {"running": True, "job_id": "j", "state": "running"}
    assert app.notice == "" and app._polls == []
    app._apply_tuning_status({"running": False, "job": {
        "id": "j", "state": "done", "saved": True,
        "best_metrics": {"decode_tok_s_avg": 64.28},
        "best": {"metrics": {"decode_tok_s_avg": 1.0}},
    }})
    assert app.notice == "自動チューニング完了: 64.28 tok/s（自動プロファイル保存）"
    assert app.notice_kind == "ok"
    assert app._polls[-1] == (False, True)

    # A named tuning run reports its saved name in the completion notice.
    app._apply_tuning_status({"running": True, "job": {"id": "jn", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {
        "id": "jn", "state": "done", "saved": True, "name": "My Named",
        "best_metrics": {"decode_tok_s_avg": 63.0},
    }})
    assert app.notice == "自動チューニング完了「My Named」: 63.00 tok/s（自動プロファイル保存）"
    assert app.notice_kind == "ok"

    # Variant search completion reports the optimal quant/ctx.
    app._apply_tuning_status({"running": True, "job": {"id": "jv", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {
        "id": "jv", "state": "done", "saved": True, "search_variants": True,
        "best_target": {"quant": "IQ1_S", "ctx": 65536,
                        "key": "qwen4-35b-a3b|IQ1_S|loop1|vision-on|ctx65536"},
        "best_metrics": {"decode_tok_s_avg": 65.5},
    }})
    assert app.notice == "自動チューニング完了（最適: IQ1_S / ctx65536）: 65.50 tok/s（自動プロファイル保存）"
    assert app.notice_kind == "ok"

    app._apply_tuning_status({"running": True, "job": {"id": "j2", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {
        "id": "j2", "state": "done", "saved": False,
        "best": {"metrics": {"decode_tok_s_avg": 60.0}}, "message": "kept existing",
    }})
    assert app.notice == "自動チューニング完了: 60.00 tok/s（kept existing）"
    assert app.notice_kind == "info"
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

    app._apply_tuning_status({"running": True, "job": {"id": "j5", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j5", "state": "cancelled"}})
    assert app.notice == "自動チューニングを中止しました" and app.notice_kind == "info"
    app._apply_tuning_status({"running": True, "job": {"id": "j6", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j6", "state": "error", "error": "OOM"}})
    assert app.notice == "自動チューニング失敗: OOM" and app.notice_kind == "error"
    app._apply_tuning_status({"running": True, "job": {"id": "j7", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j7", "state": "error", "message": "bad thing"}})
    assert app.notice == "自動チューニング失敗: bad thing"
    app._apply_tuning_status({"running": True, "job": {"id": "j8", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j8", "state": "error"}})
    assert app.notice == "自動チューニング失敗: unknown error"
    app._apply_tuning_status({"running": True, "job": {"id": "j9", "state": "running"}})
    app._apply_tuning_status({"running": False, "job": {"id": "j9", "state": "error", "error": "e" * 200}})
    assert app.notice == "自動チューニング失敗: " + "e" * 160
    app._apply_tuning_status({"running": False, "job": {"id": "j10", "state": "done", "saved": True}})
    app._prev_tuning_run = {}
    app.set_notice("", "info")
    app._apply_tuning_status({"running": False, "job": {"id": "j11", "state": "done", "saved": True}})
    assert app.notice == ""
    app._apply_tuning_status({"running": False, "job": "bad"})
    assert app.tuning_status == {"running": False, "job": None}

    # _apply_tuning_data ignores invalid payloads and applies status.
    app.tuning = {"sentinel": True}
    app._apply_tuning_data(None)
    app._apply_tuning_data({})
    app._apply_tuning_data({"ok": False})
    assert app.tuning == {"sentinel": True}
    app._apply_tuning_data({"ok": False, "entries": {}, "targets": []})
    assert app.tuning == {"ok": False, "entries": {}, "targets": []}
    payload2 = _tuning_payload(status={"running": True, "job": {"id": "snap", "state": "running"}})
    app._apply_tuning_data(payload2)
    assert app.tuning["entries"][T1]["active_source"] == "baseline"
    assert app.tuning_status == {"running": True, "job": {"id": "snap", "state": "running"}}

    # apply_snapshot applies status/profiles/tuning and manual refresh notice.
    app2, client2 = _tuning_app()
    payload3 = _tuning_payload(status={"running": True, "job": {"id": "job-9", "state": "running"}})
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
        "tuning": payload3,
    }) is True
    assert app2.connected is True and app2._manual_refresh is False
    assert app2.tuning["entries"][T1]["artifact_fingerprint"] == "art-1"
    assert app2.tuning_status["running"] is True
    assert app2.notice == "更新しました" and app2.notice_kind == "ok"
    assert app2.apply_snapshot({"error": "down"}) is True
    assert app2.connected is False
    assert app2.notice == "API接続エラー: down" and app2.notice_kind == "error"
    assert app2.apply_snapshot("bad") is False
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
