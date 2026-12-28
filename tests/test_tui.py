import os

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
