"""HIKARI-K TUI: terminal dashboard for model loading, resources, and system prompt.

Run with:
  .venv\\Scripts\\python.exe -m hikari.tui
or:
  powershell -ExecutionPolicy Bypass -File scripts\\tui.ps1
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from copy import deepcopy
from typing import Any, Callable

import requests
from rich.cells import cell_len
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

from .config import GUI_PORT, LLAMA_PORT, OPENAI_PORT, ROOT

CONTEXT_PRESETS = (4096, 8192, 32768, 65536, 98304, 131072, 163840, 196608, 262144)
MIN_WIDTH = 76
MIN_HEIGHT = 22

KEY_HINTS_FULL = (
    "↑↓ モデル  Enter ロード  u 取外し  t 量子化  v 画像  c ctx  "
    "p prompt  s 設定  2 管理  3 API  4 Tuning  r 更新  q 終了"
)
KEY_HINTS_COMPACT = (
    "↑↓ 選択  Enter ロード  u 取外し  t 量子化  v 画像  c ctx  "
    "p prompt  s 設定  2 管理  3 API  4 Tuning  r 更新  q 終了"
)
KEY_HINTS_EDIT = "文字入力 / ←→↑↓ 移動 / Enter 改行 / Backspace 削除 / Ctrl+S 保存 / Esc キャンセル"
KEY_HINTS_TUNING_EDIT = "JSON編集 / ←→↑↓ 移動 / Enter 改行 / Backspace 削除 / Ctrl+S 保存 / Esc キャンセル"
KEY_HINTS_TUNING = (
    "↑↓ 対象  q クイック  f フル  e 手動編集  x 中止  m 手動削除  a 自動削除  "
    "r 更新  Esc 戻る  Ctrl+C 終了"
)
KEY_HINTS_MODELS = (
    "↑↓ 選択  Enter 設定  a URL追加  f お気に入り  d ローカル削除  "
    "x JSONから削除  r 再取得  Esc 戻る  q 終了"
)
KEY_HINTS_SETTINGS = (
    "↑↓ 項目  Enter 決定/編集  t 量子化  v 画像  f お気に入り  "
    "r 量子化再取得  D ダウンロード  Del ローカル削除  Esc 戻る"
)
KEY_HINTS_API = "Enter ポート編集  r 再取得  Esc 戻る  q 終了"
KEY_HINTS_MODAL_INPUT = "文字入力 / ←→ Home End / Backspace / Enter 確定 / Esc キャンセル"
KEY_HINTS_MODAL_CONFIRM = "Enter / y で実行  Esc / n でキャンセル"
NORMAL_KEY_TOKENS: tuple[tuple[str, str], ...] = (
    ("ロード", "load"),
    ("取り外し", "eject"), ("取外し", "eject"),
    ("量子化", "cycle_quant"),
    ("画像", "toggle_vision"),
    ("loop", "cycle_loop"),
    ("コンテキスト", "cycle_context"), ("ctx", "edit_context"),
    ("システムプロンプト", "edit_prompt"), ("prompt", "edit_prompt"),
    ("設定", "open_settings"),
    ("管理", "open_models"),
    ("API", "open_api"),
    ("4 Tuning", "open_tuning"),
    ("更新", "refresh"),
    ("終了", "quit"),
)
EDIT_KEY_TOKENS: tuple[tuple[str, str], ...] = (
    ("保存", "save_prompt"),
    ("キャンセル", "cancel_prompt"),
)
SCREEN_KEY_TOKENS: dict[str, tuple[tuple[str, str], ...]] = {
    "models": (
        ("設定", "open_settings"), ("URL追加", "add_model"),
        ("お気に入り", "toggle_favorite"), ("ローカル削除", "delete_local"),
        ("JSONから削除", "delete_json"), ("再取得", "refresh"),
        ("戻る", "back_main"), ("終了", "quit"),
    ),
    "settings": (
        ("戻る", "back_prev"), ("再取得", "refresh_quantizations"),
        ("ローカル削除", "delete_local"), ("ダウンロード", "download_quant"),
    ),
    "api": (("編集", "edit_api_port"), ("再取得", "refresh"), ("戻る", "back_main"), ("終了", "quit")),
    "tuning": (
        ("クイック", "tuning_quick"), ("フル", "tuning_full"),
        ("手動編集", "tuning_edit"), ("中止", "tuning_cancel"),
        ("手動削除", "tuning_reset_manual"), ("自動削除", "tuning_reset_auto"),
        ("更新", "tuning_refresh"), ("戻る", "back_main"), ("終了", "quit"),
    ),
    "tuning_edit": (("保存", "save_tuning_edit"), ("キャンセル", "cancel_tuning_edit")),
    "modal": (("確定", "modal_submit"), ("キャンセル", "modal_cancel"), ("実行", "modal_yes")),
}

CONFIG_MODES = ("minimal", "compact", "medium", "full")


def pretty_name(name: str) -> str:
    # Model display names come from the API/JSON payload; no hard-coded table.
    return str(name)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a subprocess and its children.

    On Windows the venv ``python.exe`` is a launcher that spawns the real
    interpreter as a child.  ``Popen.terminate()`` only kills the launcher and
    leaves the actual sidecar holding ports 8770/8765 alive, so kill the tree.
    """
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        try:
            proc.wait(timeout=5.0)
        except Exception:  # noqa: BLE001
            with contextlib.suppress(Exception):
                proc.kill()
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:  # noqa: BLE001
        with contextlib.suppress(Exception):
            proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except Exception:  # noqa: BLE001
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.kill()


class SidecarClient:
    """Starts/uses the local hikari.gui HTTP sidecar."""

    def __init__(self, gui_port: int, llama_port: int, openai_port: int | None = None) -> None:
        self.gui_port = gui_port
        self.llama_port = llama_port
        self.openai_port = openai_port
        self.base = f"http://127.0.0.1:{gui_port}"
        self.proc: subprocess.Popen | None = None
        self.owned = False
        self.ensure_error = ""
        self.log_out = None
        self.log_err = None
        self.attach_note = ""

    def ping(self, timeout: float = 0.8) -> bool:
        try:
            r = requests.get(self.base + "/", timeout=timeout)
            return r.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def compatible(self) -> bool:
        try:
            data = self.get("/api/settings", timeout=1.5)
            return "default_system_prompt" in data
        except Exception:  # noqa: BLE001
            return False

    def _err_log_tail(self, max_lines: int = 3) -> str:
        path = ROOT / "logs" / "tui_sidecar.err.log"
        try:
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            return " / ".join(lines[-max_lines:])
        except Exception:  # noqa: BLE001
            return ""

    def ensure(self, wait_s: float = 25.0) -> bool:
        if self.ping():
            if self.compatible():
                self.attach_note = (
                    "既存のTUIサイドカーに接続しました（このTUIの終了時には停止しません）"
                )
                return True
            self.ensure_error = (
                "既存のAPIサイドカーが旧バージョンです。"
                "旧GUI/サイドカーを停止してからTUIを再起動してください"
            )
            return False
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        self.log_out = open(logs / "tui_sidecar.out.log", "w", encoding="utf-8")
        self.log_err = open(logs / "tui_sidecar.err.log", "w", encoding="utf-8")
        cmd = [
            sys.executable, "-m", "hikari.gui",
            "--host", "127.0.0.1", "--port", str(self.gui_port),
            "--llama-port", str(self.llama_port),
            # If the TUI is killed abruptly (closing the terminal window), the
            # sidecar notices the parent is gone and shuts itself + llama-server down.
            "--parent-pid", str(os.getpid()),
        ]
        if self.openai_port is not None:
            cmd += ["--openai-port", str(self.openai_port)]
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONUTF8": "1",
            "HF_HOME": str(ROOT / "datasets" / "hf_cache"),
        }
        popen_kwargs: dict[str, Any] = {
            "cwd": ROOT, "env": env, "stdout": self.log_out, "stderr": self.log_err,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            popen_kwargs["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(cmd, **popen_kwargs)
            self.owned = True
        except Exception as exc:  # noqa: BLE001
            self.ensure_error = str(exc)
            return False
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if self.ping(timeout=0.5):
                if self.compatible():
                    return True
                self.ensure_error = "起動したAPIサイドカーがsystem prompt非対応です"
                return False
            if self.proc.poll() is not None:
                tail = self._err_log_tail()
                self.ensure_error = f"sidecar exited ({self.proc.returncode})" + (f": {tail}" if tail else "")
                return False
            time.sleep(0.25)
        self.ensure_error = "sidecar did not become ready"
        return False

    def get(self, path: str, timeout: float = 2.0) -> dict:
        r = requests.get(self.base + path, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, payload: dict, timeout: float = 20.0) -> dict:
        r = requests.post(self.base + path, json=payload, timeout=timeout)
        try:
            data = r.json()
        except Exception:  # noqa: BLE001
            data = {"ok": False, "error": f"HTTP {r.status_code}"}
        if r.status_code >= 400 and isinstance(data, dict) and "error" not in data:
            data["error"] = f"HTTP {r.status_code}"
        return data

    def close(self) -> None:
        if self.owned and self.proc is not None:
            try:
                if self.ping(timeout=0.5):
                    self.post("/api/server/stop", {}, timeout=5.0)
            except Exception:  # noqa: BLE001
                pass
            _kill_process_tree(self.proc)
        for f in (self.log_out, self.log_err):
            try:
                if f:
                    f.close()
            except Exception:  # noqa: BLE001
                pass
        self.proc = None


# ---------------------------------------------------------------------------
# Keyboard / mouse input
# ---------------------------------------------------------------------------
_WIN_SPECIAL = {
    "H": "<up>", "P": "<down>", "K": "<left>", "M": "<right>",
    "S": "<delete>", "G": "<home>", "O": "<end>",
    "I": "<pgup>", "Q": "<pgdn>",
}
_WIN_VK = {
    0x26: "<up>", 0x28: "<down>", 0x25: "<left>", 0x27: "<right>",
    0x2E: "<delete>", 0x24: "<home>", 0x23: "<end>",
    0x21: "<pgup>", 0x22: "<pgdn>",
    0x0D: "<enter>", 0x1B: "<esc>", 0x08: "<backspace>", 0x09: "<tab>",
}


def _crop_segments(segments: list[Segment], start: int, end: int) -> list[Segment]:
    """Return the horizontal cell slice [start, end) of rendered segments."""
    if end <= start:
        return []
    out: list[Segment] = []
    pos = 0
    for seg in segments:
        slen = seg.cell_length
        if slen <= 0:
            continue
        seg_start = pos
        seg_end = pos + slen
        pos = seg_end
        if seg_end <= start or seg_start >= end:
            continue
        a = max(start, seg_start) - seg_start
        b = min(end, seg_end) - seg_start
        cur = seg
        if a > 0:
            _left, cur = cur.split_cells(a)
        if b - a < cur.cell_length:
            cur, _right = cur.split_cells(b - a)
        if cur is not None and cur.cell_length > 0:
            out.append(cur)
    return out


class _OverlayRenderable:
    """Draw a centered popup panel over an existing full-screen renderable."""

    def __init__(self, base: Any, popup: Any, x: int, y: int, width: int, height: int) -> None:
        self.base = base
        self.popup = popup
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def __rich_console__(self, console: Console, options: Any):
        w = max(1, int(options.max_width))
        h = max(1, int(options.max_height))
        base_lines = console.render_lines(self.base, options.update(width=w, height=h), pad=True)
        popup_lines = console.render_lines(
            self.popup, options.update(width=self.width, height=self.height), pad=True,
        )
        for yy in range(h):
            base_line = base_lines[yy] if yy < len(base_lines) else []
            if self.y <= yy < self.y + self.height and (yy - self.y) < len(popup_lines):
                popup_line = popup_lines[yy - self.y]
                composed: list[Segment] = []
                composed.extend(_crop_segments(base_line, 0, self.x))
                composed.extend(popup_line)
                composed.extend(_crop_segments(base_line, self.x + self.width, w))
                yield from composed
            else:
                yield from base_line
            if yy != h - 1:
                yield Segment.line()


class _WinConsole:
    """Raw Windows console input with real mouse click / wheel events.

    ``msvcrt.getwch`` cannot receive mouse events and can race between the two
    halves of an arrow-key escape pair (leaving ``H`` / ``P`` in the input
    buffer, which used to leak into the system prompt editor).  ReadConsoleInputW
    delivers key and mouse records directly with viewport coordinates.
    """

    ENABLE_PROCESSED_INPUT = 0x0001
    ENABLE_LINE_INPUT = 0x0002
    ENABLE_ECHO_INPUT = 0x0004
    ENABLE_WINDOW_INPUT = 0x0008
    ENABLE_MOUSE_INPUT = 0x0010
    ENABLE_QUICK_EDIT_MODE = 0x0040
    ENABLE_EXTENDED_FLAGS = 0x0080
    ENABLE_VIRTUAL_TERMINAL_INPUT = 0x0200

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.wintypes = wintypes

        class COORD(ctypes.Structure):
            _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

        class KEY_EVENT_RECORD(ctypes.Structure):
            _fields_ = [
                ("bKeyDown", wintypes.BOOL),
                ("wRepeatCount", wintypes.WORD),
                ("wVirtualKeyCode", wintypes.WORD),
                ("wVirtualScanCode", wintypes.WORD),
                ("uChar", wintypes.WCHAR),
                ("dwControlKeyState", wintypes.DWORD),
            ]

        class MOUSE_EVENT_RECORD(ctypes.Structure):
            _fields_ = [
                ("dwMousePosition", COORD),
                ("dwButtonState", wintypes.DWORD),
                ("dwControlKeyState", wintypes.DWORD),
                ("dwEventFlags", wintypes.DWORD),
            ]

        class WINDOW_BUFFER_SIZE_RECORD(ctypes.Structure):
            _fields_ = [("dwSize", COORD)]

        class MENU_EVENT_RECORD(ctypes.Structure):
            _fields_ = [("dwCommandId", wintypes.UINT)]

        class FOCUS_EVENT_RECORD(ctypes.Structure):
            _fields_ = [("bSetFocus", wintypes.BOOL)]

        class EVENT_UNION(ctypes.Union):
            _fields_ = [
                ("KeyEvent", KEY_EVENT_RECORD),
                ("MouseEvent", MOUSE_EVENT_RECORD),
                ("WindowBufferSizeEvent", WINDOW_BUFFER_SIZE_RECORD),
                ("MenuEvent", MENU_EVENT_RECORD),
                ("FocusEvent", FOCUS_EVENT_RECORD),
            ]

        class INPUT_RECORD(ctypes.Structure):
            _fields_ = [("EventType", wintypes.WORD), ("Event", EVENT_UNION)]

        class SMALL_RECT(ctypes.Structure):
            _fields_ = [
                ("Left", ctypes.c_short), ("Top", ctypes.c_short),
                ("Right", ctypes.c_short), ("Bottom", ctypes.c_short),
            ]

        class CONSOLE_SCREEN_BUFFER_INFO(ctypes.Structure):
            _fields_ = [
                ("dwSize", COORD), ("dwCursorPosition", COORD),
                ("wAttributes", wintypes.WORD), ("srWindow", SMALL_RECT),
                ("dwMaximumWindowSize", COORD),
            ]

        self.COORD = COORD
        self.INPUT_RECORD = INPUT_RECORD
        self.CONSOLE_SCREEN_BUFFER_INFO = CONSOLE_SCREEN_BUFFER_INFO
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetStdHandle.argtypes = [wintypes.DWORD]
        k32.GetStdHandle.restype = wintypes.HANDLE
        k32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetConsoleMode.restype = wintypes.BOOL
        k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetConsoleMode.restype = wintypes.BOOL
        k32.FlushConsoleInputBuffer.argtypes = [wintypes.HANDLE]
        k32.FlushConsoleInputBuffer.restype = wintypes.BOOL
        k32.GetNumberOfConsoleInputEvents.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetNumberOfConsoleInputEvents.restype = wintypes.BOOL
        k32.ReadConsoleInputW.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(INPUT_RECORD), wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        k32.ReadConsoleInputW.restype = wintypes.BOOL
        k32.GetConsoleScreenBufferInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(CONSOLE_SCREEN_BUFFER_INFO),
        ]
        k32.GetConsoleScreenBufferInfo.restype = wintypes.BOOL
        self.k32 = k32
        self.handle = k32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        self.valid = False
        self.old_mode: int | None = None
        self.queue: deque[str] = deque()
        if self.handle:
            mode = wintypes.DWORD()
            self.valid = bool(k32.GetConsoleMode(self.handle, ctypes.byref(mode)))

    def enter(self) -> bool:
        if not self.valid:
            return False
        mode = self.wintypes.DWORD()
        if not self.k32.GetConsoleMode(self.handle, self.ctypes.byref(mode)):
            return False
        old = int(mode.value)
        clear = (
            self.ENABLE_PROCESSED_INPUT | self.ENABLE_LINE_INPUT
            | self.ENABLE_ECHO_INPUT | self.ENABLE_QUICK_EDIT_MODE
            | self.ENABLE_VIRTUAL_TERMINAL_INPUT
        )
        new = (old & ~clear) | self.ENABLE_MOUSE_INPUT | self.ENABLE_WINDOW_INPUT | self.ENABLE_EXTENDED_FLAGS
        if not self.k32.SetConsoleMode(self.handle, new):
            return False
        self.old_mode = old
        self.queue.clear()
        self.k32.FlushConsoleInputBuffer(self.handle)
        return True

    def leave(self) -> None:
        if self.valid and self.old_mode is not None:
            self.k32.SetConsoleMode(self.handle, self.old_mode)
            self.old_mode = None
        self.queue.clear()

    def _viewport_origin(self) -> tuple[int, int]:
        info = self.CONSOLE_SCREEN_BUFFER_INFO()
        if self.k32.GetConsoleScreenBufferInfo(self.handle, self.ctypes.byref(info)):
            return int(info.srWindow.Left), int(info.srWindow.Top)
        return 0, 0

    def _translate(self, record: Any) -> list[str]:
        etype = record.EventType
        if etype == 0x0001:  # KEY_EVENT
            k = record.Event.KeyEvent
            if not k.bKeyDown:
                return []
            vk = int(k.wVirtualKeyCode)
            ch = k.uChar
            ctrl = bool(int(k.dwControlKeyState) & 0x000C)
            tok = ""
            if ch == "\x03" or (ctrl and vk == 0x43):
                tok = "<ctrl-c>"
            elif ch == "\x13" or (ctrl and vk == 0x53):
                tok = "<ctrl-s>"
            elif ch == "\x1b" or vk == 0x1B:
                tok = "<esc>"
            elif vk in _WIN_VK:
                tok = _WIN_VK[vk]
            elif ch in ("\r", "\n"):
                tok = "<enter>"
            elif ch == "\t":
                tok = "<tab>"
            elif ch in ("\x08", "\x7f"):
                tok = "<backspace>"
            elif ch and ord(ch) >= 32:
                tok = ch
            if not tok:
                return []
            repeats = max(1, min(int(k.wRepeatCount), 8))
            return [tok] * repeats
        if etype == 0x0002:  # MOUSE_EVENT
            m = record.Event.MouseEvent
            flags = int(m.dwEventFlags)
            origin_x, origin_y = self._viewport_origin()
            x = int(m.dwMousePosition.X) - origin_x
            y = int(m.dwMousePosition.Y) - origin_y
            if x < 0 or y < 0:
                return []
            if flags & 0x0004:  # MOUSE_WHEELED
                delta = self.ctypes.c_short((int(m.dwButtonState) >> 16) & 0xFFFF).value
                if delta > 0:
                    direction = "up"
                elif delta < 0:
                    direction = "down"
                else:
                    return []
                steps = max(1, min(3, abs(int(delta)) // 120 or 1))
                return [f"<wheel:{direction}:{x}:{y}>"] * steps
            if flags & 0x0008:  # horizontal wheel
                return []
            if flags & 0x0001:  # movement only
                return []
            # Press events have flags 0 (or DOUBLE_CLICK) and button state set.
            if int(m.dwButtonState) & 0x0001:  # FROM_LEFT_1ST_BUTTON_PRESSED
                if flags & 0x0002:
                    return [f"<dblclick:{x}:{y}>"]
                return [f"<click:{x}:{y}>"]
            return []
        return []

    def _drain(self) -> None:
        if not self.valid:
            return
        count = self.wintypes.DWORD()
        if not self.k32.GetNumberOfConsoleInputEvents(self.handle, self.ctypes.byref(count)):
            return
        n = int(count.value)
        if n <= 0:
            return
        batch = max(1, min(n, 32))
        records = (self.INPUT_RECORD * batch)()
        read = self.wintypes.DWORD()
        if not self.k32.ReadConsoleInputW(self.handle, records, batch, self.ctypes.byref(read)):
            return
        for i in range(int(read.value)):
            for token in self._translate(records[i]):
                self.queue.append(token)

    def read_key(self, timeout: float) -> str | None:
        if not self.valid:
            return None
        deadline = time.time() + timeout
        while True:
            if not self.queue:
                self._drain()
            if self.queue:
                return self.queue.popleft()
            if time.time() >= deadline:
                return None
            time.sleep(0.01)


_WIN_CONSOLE: _WinConsole | None = None
_WIN_CONSOLE_INIT = False


def _win_console() -> _WinConsole | None:
    global _WIN_CONSOLE, _WIN_CONSOLE_INIT
    if not _WIN_CONSOLE_INIT:
        _WIN_CONSOLE_INIT = True
        try:
            _WIN_CONSOLE = _WinConsole()
        except Exception:  # noqa: BLE001
            _WIN_CONSOLE = None
    return _WIN_CONSOLE


def _read_windows_key_msvcrt(timeout: float) -> str | None:
    import msvcrt

    deadline = time.time() + timeout
    while True:
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                # The second half always follows immediately; do not test kbhit()
                # here or the scan code (H/P/K/M) leaks as a typed character.
                second = msvcrt.getwch()
                return _WIN_SPECIAL.get(second, "")
            if ch == "\r":
                return "<enter>"
            if ch == "\x1b":
                return "<esc>"
            if ch in ("\x08", "\x7f"):
                return "<backspace>"
            if ch == "\t":
                return "<tab>"
            if ch == "\x03":
                return "<ctrl-c>"
            if ch == "\x13":
                return "<ctrl-s>"
            return ch
        if time.time() >= deadline:
            return None
        time.sleep(0.01)


def _read_windows_key(timeout: float) -> str | None:
    console = _win_console()
    if console is not None and console.valid:
        return console.read_key(timeout)
    return _read_windows_key_msvcrt(timeout)


_posix_buf = bytearray()
_POSIX_CSI = {
    "A": "<up>", "B": "<down>", "C": "<right>", "D": "<left>",
    "H": "<home>", "F": "<end>",
    "1~": "<home>", "4~": "<end>", "7~": "<home>", "8~": "<end>",
    "3~": "<delete>", "5~": "<pgup>", "6~": "<pgdn>",
}


def _posix_fill(timeout: float) -> bool:
    import select

    r, _, _ = select.select([sys.stdin], [], [], timeout)
    if not r:
        return False
    try:
        data = os.read(sys.stdin.fileno(), 1024)
    except OSError:
        return False
    if not data:
        return False
    _posix_buf.extend(data)
    return True


def _decode_posix_byte(ch: int) -> str:
    if ch in (13, 10):
        return "<enter>"
    if ch in (127, 8):
        return "<backspace>"
    if ch == 9:
        return "<tab>"
    if ch == 3:
        return "<ctrl-c>"
    if ch == 19:
        return "<ctrl-s>"
    if ch == 27:
        return "<esc>"
    return chr(ch)


def _read_posix_key(timeout: float) -> str | None:
    if not _posix_buf and not _posix_fill(timeout):
        return None
    b = _posix_buf[0]
    if b == 0x1B:
        # Escape sequence: wait briefly for the rest of a CSI/SS3 sequence.
        if len(_posix_buf) == 1:
            _posix_fill(0.03)
        if len(_posix_buf) == 1:
            del _posix_buf[0]
            return "<esc>"
        if _posix_buf[1:2] == b"[":
            end = 2
            while end < len(_posix_buf) and end < 32 and not (0x40 <= _posix_buf[end] <= 0x7E):
                end += 1
            if end >= len(_posix_buf):
                del _posix_buf[0]
                return ""
            seq = bytes(_posix_buf[2:end + 1]).decode("ascii", "ignore")
            del _posix_buf[:end + 1]
            if seq.startswith("<") and seq[-1:] in ("M", "m"):
                # SGR mouse report: ESC [ < b ; x ; y M/m
                try:
                    parts = seq[1:-1].split(";")
                    btn, mx, my = int(parts[0]), int(parts[1]), int(parts[2])
                except (ValueError, IndexError):
                    return ""
                px, py = mx - 1, my - 1
                if btn & 64:
                    if btn == 64:
                        return f"<wheel:up:{px}:{py}>"
                    if btn == 65:
                        return f"<wheel:down:{px}:{py}>"
                    return ""
                left_press = (btn & 3) == 0 and not (btn & 32) and seq[-1] == "M"
                if left_press:
                    return f"<click:{px}:{py}>"
                return ""
            return _POSIX_CSI.get(seq, "")
        if _posix_buf[1:2] == b"O" and len(_posix_buf) >= 3:
            seq = bytes(_posix_buf[2:3]).decode("ascii", "ignore")
            del _posix_buf[:3]
            return _POSIX_CSI.get(seq, "")
        del _posix_buf[0]
        return "<esc>"
    # UTF-8 multibyte character
    if b >= 0xF0:
        need = 4
    elif b >= 0xE0:
        need = 3
    elif b >= 0xC0:
        need = 2
    else:
        need = 1
    while len(_posix_buf) < need:
        if not _posix_fill(0.05):
            break
    raw = bytes(_posix_buf[:need])
    del _posix_buf[:len(raw)]
    if need == 1:
        return _decode_posix_byte(raw[0])
    return raw.decode("utf-8", "replace")


def read_key(timeout: float = 0.1) -> str | None:
    if os.name == "nt":
        return _read_windows_key(timeout)
    return _read_posix_key(timeout)


@contextlib.contextmanager
def input_mode():
    """Put the terminal in single-key + mouse input mode, restoring it once."""
    if os.name == "nt":
        console = _win_console()
        entered = False
        try:
            entered = bool(console and console.enter())
        except Exception:  # noqa: BLE001
            entered = False
        try:
            yield
        finally:
            if entered and console is not None:
                with contextlib.suppress(Exception):
                    console.leave()
        return
    try:
        import termios

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        new = termios.tcgetattr(fd)
        # Non-canonical, no echo, no ISIG (Ctrl+C arrives as a key), no IXON
        # (Ctrl+S must not freeze terminal output), no IEXTEN.
        new[3] &= ~(termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN)
        new[0] &= ~(termios.IXON | termios.IXOFF)
        new[6][termios.VMIN] = 1
        new[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSADRAIN, new)
    except Exception:  # noqa: BLE001
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _bar(pct: float | None, width: int = 22, *, kind: str = "usage") -> Text:
    p = max(0.0, min(100.0, float(pct or 0.0)))
    filled = int(round(p / 100.0 * width))
    if kind == "util":
        color = "cyan"
    else:
        color = "green" if p < 75 else ("yellow" if p < 90 else "red")
    t = Text()
    t.append("█" * filled, style=color)
    t.append("░" * (width - filled), style="grey30")
    return t


# ---------------------------------------------------------------------------
# Background snapshot polling
# ---------------------------------------------------------------------------
class SnapshotPoller(threading.Thread):
    """Fetch /api/status (and occasionally /api/profiles) off the UI thread."""

    def __init__(self, client: Any, status_interval: float = 2.0, profiles_interval: float = 10.0,
                 tuning_interval: float = 5.0) -> None:
        super().__init__(daemon=True, name="hikari-tui-poller")
        self.client = client
        self.status_interval = status_interval
        self.profiles_interval = profiles_interval
        self.tuning_interval = tuning_interval
        self._stop_event = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._pending: dict | None = None
        self._want_profiles = False
        self._want_tuning = False

    def trigger(self, profiles: bool = False, tuning: bool = False) -> None:
        with self._lock:
            if profiles:
                self._want_profiles = True
            if tuning:
                self._want_tuning = True
        self._wake.set()

    def take(self) -> dict | None:
        with self._lock:
            snap = self._pending
            self._pending = None
            return snap

    def stop(self) -> None:
        self._stop_event.set()
        self._wake.set()

    def run(self) -> None:
        next_status = 0.0
        next_profiles = 0.0
        next_tuning = 0.0
        while not self._stop_event.is_set():
            now = time.time()
            woken = self._wake.is_set()
            if now < next_status and not woken:
                self._stop_event.wait(0.05)
                continue
            self._wake.clear()
            with self._lock:
                want_profiles = self._want_profiles
                want_tuning = self._want_tuning
            error: str | None = None
            status: dict | None = None
            profiles: list | None = None
            tuning: dict | None = None
            try:
                status = self.client.get("/api/status", timeout=10.0)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            if error is None and (want_profiles or now >= next_profiles):
                try:
                    res = self.client.get("/api/profiles", timeout=5.0)
                    profiles = list(res.get("profiles") or [])
                    next_profiles = time.time() + self.profiles_interval
                    with self._lock:
                        self._want_profiles = False
                except Exception:  # noqa: BLE001
                    # Keep the previous profile list; retry at the next interval.
                    next_profiles = time.time() + self.profiles_interval
                    with self._lock:
                        self._want_profiles = False
            fast_tuning = False
            if error is None and isinstance(status, dict):
                tun_state = status.get("tuning")
                fast_tuning = bool(isinstance(tun_state, dict) and tun_state.get("running"))
            if error is None and (want_tuning or now >= next_tuning or want_profiles):
                try:
                    tuning = self.client.get("/api/tuning", timeout=8.0)
                    interval = min(self.tuning_interval, 1.0) if fast_tuning else self.tuning_interval
                    next_tuning = time.time() + interval
                    with self._lock:
                        self._want_tuning = False
                except Exception:  # noqa: BLE001
                    # Older sidecars or transient failures keep the last payload.
                    next_tuning = time.time() + self.tuning_interval
                    with self._lock:
                        self._want_tuning = False
            with self._lock:
                self._pending = {"status": status, "profiles": profiles, "tuning": tuning, "error": error}
            next_status = time.time() + self.status_interval


def _wrap_lines(console: Console, text: Text, width: int) -> list[Text]:
    width = max(1, width)
    lines = list(text.wrap(console, width, overflow="fold"))
    return lines or [Text("")]


def _clip_text(console: Console, text: Text, width: int, max_lines: int) -> Text:
    """Wrap text and cap it to max_lines, marking truncation with an ellipsis."""
    lines = _wrap_lines(console, text, width)
    truncated = len(lines) > max_lines
    lines = lines[:max_lines]
    out = Text()
    for i, line in enumerate(lines):
        if i:
            out.append("\n")
        if truncated and i == len(lines) - 1:
            tail = line.copy()
            tail.truncate(max(1, width - 1), overflow="ellipsis")
            out.append_text(tail)
            out.append("…")
        else:
            out.append_text(line)
    return out


def _fit_line(text: Text, width: int) -> Text:
    """Return a single-line copy of text truncated/padded to display width."""
    copy = text.copy()
    if cell_len(copy.plain) > width:
        copy.truncate(width, overflow="ellipsis")
    else:
        pad = width - cell_len(copy.plain)
        if pad > 0:
            copy.append(" " * pad)
    return copy


def _wrap_buffer(buffer: str, width: int) -> list[tuple[str, int, int]]:
    """Wrap buffer into visual lines: (text, start_index, end_index)."""
    width = max(1, width)
    if not buffer:
        return [("", 0, 0)]
    lines: list[tuple[str, int, int]] = []
    start = 0
    chars: list[str] = []
    cur_w = 0
    for i, ch in enumerate(buffer):
        if ch == "\n":
            lines.append(("".join(chars), start, i))
            chars = []
            cur_w = 0
            start = i + 1
            continue
        cw = cell_len(ch)
        if chars and cur_w + cw > width:
            lines.append(("".join(chars), start, i))
            chars = [ch]
            cur_w = cw
            start = i
        else:
            chars.append(ch)
            cur_w += cw
    lines.append(("".join(chars), start, len(buffer)))
    return lines


class TuiApp:
    def __init__(self, client: Any, console: Console) -> None:
        self.client = client
        self.console = console
        self.profiles: list[dict] = []
        self.status: dict = {}
        self.settings: dict = {}
        self.selected = 0
        self.configs: dict[str, dict] = {}
        self.notice = ""
        self.notice_kind = "info"
        self.connected = True
        self.running = True
        self.editing_prompt = False
        self.prompt_buffer = ""
        self.prompt_cursor = 0
        self.prompt_scroll = 0
        self.last_poll = 0.0
        self.last_load_error = ""
        self.request_poll: Callable[..., None] | None = None
        self._awaiting_load = False
        self._prev_server: dict = {}
        self._notified_error = ""
        self._manual_refresh = False
        self._editor_scroll = 0
        self._editor_scroll_override = False
        self._editor_inner_w = 60
        self._editor_inner_h = 4
        self._system_inner_w = 60
        self._system_inner_h = 4
        self._clickables: list[tuple[int, int, int, int, str, Any]] = []
        self._rects: dict[str, tuple[int, int, int, int]] = {}
        self._last_click: tuple[float, int, int] = (0.0, -1, -1)
        self.view = "main"                 # main | models | settings | api | tuning | tuning_edit
        self._settings_return_view = "main"
        self._tuning_return_view = "tuning"
        self.tuning: dict = {}
        self.tuning_status: dict = {}
        self.tuning_index = 0
        self.tuning_scroll = 0
        self.tuning_detail_scroll = 0
        self._tuning_detail_max_scroll = 0
        self._tuning_detail_page = 1
        self._prev_tuning_run: dict = {}
        self._tuning_dirty = False
        self.tuning_edit_target: dict | None = None
        self.tuning_edit_buffer = ""
        self.tuning_edit_cursor = 0
        self.tuning_edit_scroll = 0
        self.tuning_edit_scroll_override = False
        self._tuning_edit_inner_w = 70
        self._tuning_edit_inner_h = 8
        self.modal: dict | None = None     # popup dialog (text input / confirm)
        self.settings_model_id = ""
        self.settings_rows: list[dict] = []
        self.settings_index = 0
        self.settings_scroll = 0
        self.download: dict | None = None
        self._prev_download: dict = {}
        self.json_path = ""
        self.api_scroll = 0

    # ---------- data / actions ----------
    def set_notice(self, message: str, kind: str = "info") -> None:
        self.notice = message
        self.notice_kind = kind

    def current_profile(self) -> dict | None:
        if not self.profiles:
            return None
        self.selected = max(0, min(self.selected, len(self.profiles) - 1))
        return self.profiles[self.selected]

    @staticmethod
    def _profile_title(p: dict) -> str:
        if not p:
            return "—"
        return str(p.get("title") or p.get("display_name") or p.get("name") or "—")

    def _profile_by_name(self, name: str) -> dict | None:
        return next((x for x in self.profiles if x.get("name") == name), None)

    @staticmethod
    def _variants(p: dict) -> list[dict]:
        vals = p.get("variants")
        if not vals:
            vals = p.get("quantizations")
        if vals:
            return list(vals)
        # legacy static payload fallback
        return [{
            "quant": str(p.get("quant") or "—"),
            "available": bool(p.get("available")),
            "size_gb": p.get("size_gb", 0),
            "missing_gb": p.get("missing_gb", 0),
            "hint": "",
        }]

    @staticmethod
    def _supports_vision(p: dict) -> bool:
        return bool(p.get("vision_supported", p.get("vision", False)))

    @staticmethod
    def _ctx_max_of(p: dict) -> int:
        try:
            return int(p.get("ctx_max") or p.get("max_ctx") or p.get("ctx") or 8192)
        except (TypeError, ValueError):
            return 8192

    def _ensure_configs(self) -> None:
        names = {p.get("name", "") for p in self.profiles}
        for name in list(self.configs):
            if name not in names:
                self.configs.pop(name, None)
        for p in self.profiles:
            name = p.get("name", "")
            if not name:
                continue
            variants = self._variants(p)
            qnames = [str(v.get("quant", "")) for v in variants]
            supports_vision = self._supports_vision(p)
            ctx_max = self._ctx_max_of(p)
            if name not in self.configs:
                default_quant = p.get("selected_quant")
                if default_quant not in qnames:
                    if p.get("configurable") == "qwen4":
                        default_quant = p.get("default_variant")
                    if default_quant not in qnames:
                        default_quant = p.get("quant") if p.get("quant") in qnames else (qnames[0] if qnames else "")
                dv = next((v for v in variants if v.get("quant") == default_quant), variants[0] if variants else {})
                if p.get("configurable") == "qwen4" and not p.get("selected_quant"):
                    if (dv is None or not dv.get("available")):
                        available = [v for v in variants if v.get("available")]
                        if available:
                            dv = available[0]
                            default_quant = dv.get("quant", default_quant)
                try:
                    ctx_val = int(p.get("context") or p.get("ctx") or ctx_max)
                except (TypeError, ValueError):
                    ctx_val = ctx_max
                self.configs[name] = {
                    "quant": default_quant,
                    "vision": bool(p.get("vision_enabled", p.get("default_vision", False))) if supports_vision else False,
                    "loop": int((dv or {}).get("default_loop") or p.get("default_loop") or 3) if p.get("configurable") == "qwen4" else 1,
                    "ctx": ctx_val,
                    "ctx_max": ctx_max,
                }
            else:
                cfg = self.configs[name]
                cfg["ctx_max"] = ctx_max
                # Sync values persisted in JSON (present on new API payloads only).
                if "selected_quant" in p and p.get("selected_quant") in qnames:
                    cfg["quant"] = p["selected_quant"]
                if variants and cfg.get("quant") not in qnames:
                    cfg["quant"] = qnames[0] if qnames else ""
                if "context" in p:
                    try:
                        cfg["ctx"] = int(p["context"])
                    except (TypeError, ValueError):
                        cfg["ctx"] = ctx_max
                if supports_vision and "vision_enabled" in p:
                    cfg["vision"] = bool(p["vision_enabled"])
                if not supports_vision:
                    cfg["vision"] = False
            self._clamp_config_ctx(name)

    def _clamp_config_ctx(self, name: str) -> None:
        cfg = self.configs.get(name)
        p = self._profile_by_name(name)
        if not cfg or not p:
            return
        ctx_max = max(256, self._ctx_max_of(p))
        cfg["ctx_max"] = ctx_max
        try:
            ctx = int(cfg.get("ctx") or ctx_max)
        except (TypeError, ValueError):
            ctx = ctx_max
        cfg["ctx"] = max(256, min(ctx, ctx_max))

    def context_options(self, profile: dict) -> list[int]:
        max_ctx = self._ctx_max_of(profile)
        opts = [c for c in CONTEXT_PRESETS if c <= max_ctx]
        if max_ctx not in opts:
            opts.append(max_ctx)
        return sorted(set(opts))

    def _variant(self, profile: dict, quant: str) -> dict | None:
        for v in self._variants(profile):
            if v.get("quant") == quant:
                return v
        return None

    def cycle_quant(self, *, persist: bool = True) -> None:
        p = self.current_profile()
        if not p:
            return
        variants = self._variants(p)
        if not variants:
            return
        cfg = self.configs[p["name"]]
        idx = next((i for i, v in enumerate(variants) if v.get("quant") == cfg.get("quant")), 0)
        v = variants[(idx + 1) % len(variants)]
        cfg["quant"] = str(v.get("quant", ""))
        if p.get("configurable") == "qwen4" and v.get("default_loop"):
            cfg["loop"] = int(v["default_loop"])
        self._clamp_config_ctx(p["name"])
        avail = "" if v.get("available") else "（未導入 — Enterでダウンロード確認）"
        extra = f" · loop {cfg['loop']}" if p.get("configurable") == "qwen4" else ""
        self.set_notice(f"量子化: {cfg['quant']}{avail}{extra}（Enterでロード）", "info")
        if persist:
            self._persist_model_update(p, {"quant": cfg["quant"]})

    def _set_qwen4_notice(self, extra: str = "") -> None:
        p = self.current_profile()
        if not p:
            return
        cfg = self.configs[p["name"]]
        v = self._variant(p, cfg.get("quant", ""))
        avail = "" if (v and v.get("available")) else "（未導入）"
        loop_txt = f" · loop {cfg.get('loop')}" if p.get("configurable") == "qwen4" else ""
        self.set_notice(f"量子化: {cfg.get('quant')}{avail}{loop_txt}" + extra, "info")

    def set_quant(self, quant: str, *, persist: bool = True) -> None:
        p = self.current_profile()
        if not p:
            return
        v = self._variant(p, quant)
        if not v:
            return
        cfg = self.configs[p["name"]]
        cfg["quant"] = quant
        if p.get("configurable") == "qwen4" and v.get("default_loop"):
            cfg["loop"] = int(v["default_loop"])
        self._clamp_config_ctx(p["name"])
        self._set_qwen4_notice("（Enterでロード）")
        if persist:
            self._persist_model_update(p, {"quant": cfg["quant"]})

    def set_vision(self, value: bool, *, persist: bool = True) -> None:
        p = self.current_profile()
        if not p:
            return
        if not self._supports_vision(p):
            self.set_notice("このモデルは画像入力に対応していません", "info")
            return
        cfg = self.configs[p["name"]]
        cfg["vision"] = bool(value)
        self.set_notice(f"画像入力: {'ON' if cfg['vision'] else 'OFF'}", "info")
        if persist:
            self._persist_model_update(p, {"vision_enabled": cfg["vision"]})

    def set_loop(self, value: int) -> None:
        p = self.current_profile()
        if not p or p.get("configurable") != "qwen4":
            return
        loops = p.get("loops") or []
        if int(value) not in [int(l.get("value", 0)) for l in loops]:
            return
        cfg = self.configs[p["name"]]
        cfg["loop"] = int(value)
        label = next((str(l.get("label", "")) for l in loops if int(l.get("value", 0)) == int(value)), str(value))
        self.set_notice(f"loop回数: {label}", "info")

    def toggle_vision(self) -> None:
        p = self.current_profile()
        if not p:
            return
        if not self._supports_vision(p):
            self.set_notice("このモデルは画像入力に対応していません", "info")
            return
        cfg = self.configs[p["name"]]
        self.set_vision(not bool(cfg.get("vision")))

    def cycle_loop(self) -> None:
        p = self.current_profile()
        if not p or p.get("configurable") != "qwen4":
            self.set_notice("loop回数の切替は Qwen4 35B-A3B でのみ使えます", "info")
            return
        loops = p.get("loops") or []
        if not loops:
            return
        cfg = self.configs[p["name"]]
        vals = [int(l.get("value", 0)) for l in loops]
        idx = vals.index(cfg["loop"]) if cfg["loop"] in vals else -1
        cfg["loop"] = vals[(idx + 1) % len(vals)]
        label = next((str(l.get("label", "")) for l in loops if int(l.get("value", 0)) == cfg["loop"]), str(cfg["loop"]))
        self.set_notice(f"loop回数: {label}", "info")

    def cycle_context(self) -> None:
        """Legacy preset cycler kept for API compatibility and tests."""
        p = self.current_profile()
        if not p:
            return
        cfg = self.configs[p["name"]]
        opts = self.context_options(p)
        if not opts:
            return
        idx = opts.index(cfg["ctx"]) if cfg.get("ctx") in opts else 0
        cfg["ctx"] = opts[(idx + 1) % len(opts)]
        self.set_notice(f"コンテキスト長: {cfg['ctx']:,} tokens", "info")

    @staticmethod
    def _ctx_min_of(p: dict) -> int:
        return 4096 if p.get("configurable") == "qwen4" else 256

    def start_context_edit(self) -> None:
        p = self.current_profile()
        if not p:
            return
        cfg = self.configs[p["name"]]
        ctx_max = self._ctx_max_of(p)
        ctx_min = self._ctx_min_of(p)
        self._open_input_modal(
            f"コンテキスト長 — {self._profile_title(p)}",
            str(cfg.get("ctx") or ctx_max),
            f"整数で入力（{ctx_min:,}〜{ctx_max:,} tokens）",
            self._submit_context_value,
        )

    def _submit_context_value(self, raw: str) -> str | None:
        p = self.current_profile()
        if not p:
            return "モデルが選択されていません"
        cfg = self.configs[p["name"]]
        ctx_max = self._ctx_max_of(p)
        ctx_min = self._ctx_min_of(p)
        text = str(raw).strip().replace(",", "").replace("_", "")
        if not text.isdigit():
            return "コンテキスト長は整数で入力してください"
        value = int(text)
        if value < ctx_min or value > ctx_max:
            return f"{ctx_min:,}〜{ctx_max:,} の範囲で入力してください"
        cfg["ctx"] = value
        self.set_notice(f"コンテキスト長: {value:,} tokens", "ok")
        self._persist_model_update(p, {"ctx": value})
        return None

    def build_load_payload(self) -> dict | None:
        p = self.current_profile()
        if not p:
            return None
        cfg = self.configs[p["name"]]
        payload: dict[str, Any] = {"profile": p["name"], "ctx": int(cfg.get("ctx") or p.get("ctx") or 0)}
        if p.get("configurable") == "qwen4":
            payload.update({
                "quant": cfg.get("quant"),
                "vision": bool(cfg.get("vision")),
                "loop": int(cfg.get("loop") or 3),
            })
        elif "variants" in p or "quantizations" in p:
            payload["quant"] = cfg.get("quant")
            if self._supports_vision(p):
                payload["vision"] = bool(cfg.get("vision"))
        return payload

    def load_selected(self) -> None:
        p = self.current_profile()
        if not p:
            self.set_notice("モデルがありません", "error")
            return
        cfg = self.configs[p["name"]]
        variants = self._variants(p)
        has_variant_meta = bool(p.get("variants") or p.get("quantizations"))
        if has_variant_meta:
            v = self._variant(p, cfg.get("quant", ""))
            if not v or not v.get("available"):
                quant = str(cfg.get("quant") or "—")
                if p.get("in_json") and quant not in ("", "—"):
                    title = self._profile_title(p)
                    self._open_confirm(
                        "量子化のダウンロード",
                        f"{title} の量子化 {quant} はローカルにありません。\n"
                        f"Hugging Face からダウンロードしますか？",
                        lambda model_id=p["name"], q=quant: self._download_model(model_id, q),
                    )
                else:
                    self.set_notice(f"{quant} は未導入です（s 設定からダウンロードできます）", "error")
                return
        elif not p.get("available"):
            self.set_notice("モデルファイルがありません", "error")
            return
        server = self.status.get("server") or {}
        if server.get("running") or server.get("starting"):
            self.set_notice("すでにモデルがロード中です。先に u で取り外してください", "error")
            return
        payload = self.build_load_payload()
        if not payload:
            return
        try:
            res = self.client.post("/api/server/start", payload)
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"ロード失敗: {exc}", "error")
            return
        if not res.get("ok"):
            self.set_notice("ロード失敗: " + str(res.get("error", "unknown error")), "error")
            return
        if p.get("configurable") == "qwen4":
            label = f"{self._profile_title(p)} {cfg.get('quant')} (loop {cfg.get('loop')}, Vision {'ON' if cfg.get('vision') else 'OFF'})"
        else:
            label = self._profile_title(p)
        self._awaiting_load = True
        self.last_load_error = ""
        self._notified_error = ""
        self.set_notice(f"ロード開始: {label} @ {cfg.get('ctx'):,} tokens … 完了までお待ちください", "ok")
        if not self._trigger_poll():
            self.refresh(keep_notice=True)

    def eject(self) -> None:
        server = self.status.get("server") or {}
        if not server.get("running") and not server.get("starting"):
            self.set_notice("ロード中のモデルはありません", "info")
            return
        if server.get("running") and server.get("external") and not server.get("managed"):
            self.set_notice("外部起動のllama-serverはTUIから停止できません", "error")
            return
        try:
            res = self.client.post("/api/server/stop", {})
            if res.get("ok"):
                self._awaiting_load = False
                self.last_load_error = ""
                self._notified_error = ""
                self.set_notice("モデルを取り外しました", "ok")
            else:
                self.set_notice("取り外し失敗: " + str(res.get("error", "unknown error")), "error")
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"取り外し失敗: {exc}", "error")
        if not self._trigger_poll():
            self.refresh(keep_notice=True)

    def _trigger_poll(self, profiles: bool = False, manual: bool = False,
                      tuning: bool = False) -> bool:
        if not callable(self.request_poll):
            return False
        if manual:
            self._manual_refresh = True
            self.set_notice("更新中…", "info")
        try:
            self.request_poll(profiles=profiles, tuning=tuning)
        except TypeError:
            # Backward-compatible with test doubles / callbacks that only
            # accept the historical ``profiles=`` keyword.
            try:
                self.request_poll(profiles=profiles)
            except TypeError:
                self.request_poll()
        return True

    # ---------- JSON-backed model management ----------
    def _apply_local_profile_update(self, p: dict, updates: dict) -> None:
        old_name = str(p.get("name") or "")
        if updates.get("new_id") not in (None, ""):
            new_id = str(updates["new_id"]).strip()
            if new_id and new_id != old_name:
                cfg = self.configs.pop(old_name, None)
                p["name"] = new_id
                if cfg is not None:
                    self.configs[new_id] = cfg
                if self.settings_model_id == old_name:
                    self.settings_model_id = new_id
                for i, x in enumerate(self.profiles):
                    if x is p:
                        self.selected = i
                        break
        if updates.get("name") not in (None, ""):
            p["title"] = str(updates["name"])
            p["display_name"] = str(updates["name"])
        if updates.get("favorite") is not None:
            p["favorite"] = bool(updates["favorite"])
        if updates.get("vision_enabled") is not None:
            p["vision_enabled"] = bool(updates["vision_enabled"])
            cfg = self.configs.get(str(p.get("name") or ""))
            if cfg is not None and self._supports_vision(p):
                cfg["vision"] = bool(updates["vision_enabled"])
        if updates.get("ctx") is not None:
            try:
                val = int(updates["ctx"])
            except (TypeError, ValueError):
                val = None
            if val is not None:
                p["context"] = val
                p["ctx"] = val
                cfg = self.configs.get(str(p.get("name") or ""))
                if cfg is not None:
                    cfg["ctx"] = val
        if updates.get("quant") is not None:
            qname = str(updates["quant"])
            p["selected_quant"] = qname
            p["quant"] = qname
            for v in self._variants(p):
                v["selected"] = v.get("quant") == qname
            cfg = self.configs.get(str(p.get("name") or ""))
            if cfg is not None:
                cfg["quant"] = qname
        if updates.get("hf_url") is not None:
            p["hf_url"] = str(updates["hf_url"])

    def _persist_model_update(self, p: dict, updates: dict,
                              success_notice: str | None = None) -> bool:
        if not p.get("in_json"):
            return True
        old_id = str(p.get("name") or "")
        body = {"id": old_id, **updates}
        try:
            res = self.client.post("/api/models/json/update", body)
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"設定の保存に失敗: {exc}", "error")
            return False
        if not isinstance(res, dict) or not res.get("ok"):
            err = res.get("error", "unknown error") if isinstance(res, dict) else "unknown error"
            self.set_notice("設定の保存に失敗: " + str(err), "error")
            return False
        self._apply_local_profile_update(p, updates)
        self._trigger_poll(profiles=True)
        if success_notice:
            self.set_notice(success_notice, "ok")
        return True

    def _download_model(self, model_id: str, quant: str) -> None:
        if not quant or quant == "—":
            self.set_notice("ダウンロードする量子化が選択されていません", "error")
            return
        try:
            res = self.client.post("/api/models/download", {"profile": model_id, "quant": quant})
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"ダウンロード開始失敗: {exc}", "error")
            return
        if not res.get("ok"):
            self.set_notice("ダウンロード開始失敗: " + str(res.get("error", "unknown error")), "error")
            return
        self.set_notice(f"ダウンロード開始: {model_id} · {quant}", "ok")
        self._trigger_poll(profiles=False)

    def _delete_local(self, model_id: str, quant: str) -> None:
        if not quant or quant == "—":
            self.set_notice("削除する量子化が選択されていません", "error")
            return
        try:
            res = self.client.post("/api/models/delete", {"profile": model_id, "quant": quant})
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"ローカル削除失敗: {exc}", "error")
            return
        if not res.get("ok"):
            self.set_notice("ローカル削除失敗: " + str(res.get("error", "unknown error")), "error")
            return
        freed = res.get("freed_gb")
        freed_txt = f"（{float(freed):.2f} GB 解放）" if freed is not None else ""
        self.set_notice(f"ローカル削除: {model_id} · {quant}{freed_txt} — JSONには残します", "ok")
        self._trigger_poll(profiles=True)

    def _delete_json_entry(self, model_id: str) -> None:
        try:
            res = self.client.post("/api/models/json/delete", {"id": model_id})
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"JSON削除失敗: {exc}", "error")
            return
        if not res.get("ok"):
            self.set_notice("JSON削除失敗: " + str(res.get("error", "unknown error")), "error")
            return
        self.set_notice("JSONから削除しました（ローカルファイルは残します）", "ok")
        self._trigger_poll(profiles=True)

    def _refresh_quantizations_action(self, model_id: str) -> None:
        p = self._profile_by_name(model_id)
        if p is None:
            return
        if not p.get("in_json"):
            self.set_notice("ローカル検出モデルはJSON外のため量子化情報を更新できません", "error")
            return
        self.set_notice("Hugging Faceから量子化一覧を取得中…", "info")
        try:
            res = self.client.post("/api/models/quantizations/refresh", {"id": model_id})
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"量子化一覧の取得失敗: {exc}", "error")
            return
        if not res.get("ok"):
            self.set_notice("量子化一覧の取得失敗: " + str(res.get("error", "unknown error")), "error")
            return
        self.set_notice("量子化一覧を更新しました", "ok")
        self._trigger_poll(profiles=True)

    def _toggle_favorite(self, p: dict) -> None:
        if not p.get("in_json"):
            self.set_notice("ローカル検出モデルはJSONに存在しません", "info")
            return
        new_val = not bool(p.get("favorite"))
        label = "お気に入りに追加しました" if new_val else "お気に入りから外しました"
        self._persist_model_update(p, {"favorite": new_val}, success_notice=label)

    # ---------- modal dialogs (text input / confirm) ----------
    def _open_input_modal(self, title: str, value: str, hint: str, submit: Callable[[str], str | None]) -> None:
        text = str(value or "")
        self.modal = {
            "kind": "input", "title": title, "buffer": text, "cursor": len(text),
            "hint": hint, "submit": submit, "error": "",
        }

    def _open_confirm(self, title: str, message: str, on_yes: Callable[[], None]) -> None:
        self.modal = {"kind": "confirm", "title": title, "message": message, "on_yes": on_yes}

    def _modal_submit(self) -> None:
        m = self.modal
        if not isinstance(m, dict) or m.get("kind") != "input":
            return
        submit = m.get("submit")
        if callable(submit):
            err = submit(str(m.get("buffer", "")))
            if err:
                m["error"] = str(err)
                self.set_notice(f"入力エラー: {err}", "error")
                return
        self.modal = None

    def _modal_cancel(self) -> None:
        self.modal = None
        self.set_notice("キャンセルしました", "info")

    def _modal_yes(self) -> None:
        m = self.modal
        if not isinstance(m, dict) or m.get("kind") != "confirm":
            return
        self.modal = None
        cb = m.get("on_yes")
        if callable(cb):
            cb()

    def handle_modal_key(self, key: str) -> None:
        m = self.modal
        if not isinstance(m, dict):
            return
        if m.get("kind") == "confirm":
            low = key.lower() if len(key) == 1 else key
            if key == "<enter>" or low == "y":
                self._modal_yes()
            elif key in ("<esc>", "<ctrl-c>") or low == "n":
                self._modal_cancel()
            return
        if m.get("kind") != "input":
            return
        buf = str(m.get("buffer", ""))
        cur = max(0, min(int(m.get("cursor", len(buf))), len(buf)))
        if key in ("<esc>", "<ctrl-c>"):
            self._modal_cancel()
            return
        if key == "<enter>":
            m["cursor"] = cur
            self._modal_submit()
            return
        if key == "<backspace>":
            if cur > 0:
                buf = buf[:cur - 1] + buf[cur:]
                cur -= 1
        elif key == "<delete>":
            if cur < len(buf):
                buf = buf[:cur] + buf[cur + 1:]
        elif key == "<left>":
            cur = max(0, cur - 1)
        elif key == "<right>":
            cur = min(len(buf), cur + 1)
        elif key == "<home>":
            cur = 0
        elif key == "<end>":
            cur = len(buf)
        elif key == "<ctrl-u>":
            buf = ""
            cur = 0
        elif len(key) == 1 and ord(key) >= 32:
            buf = buf[:cur] + key + buf[cur:]
            cur += 1
            m["error"] = ""
        m["buffer"] = buf
        m["cursor"] = cur
        m["error"] = ""

    # ---------- add / edit actions ----------
    def _submit_add_model(self, raw: str) -> str | None:
        url = str(raw).strip()
        if not url:
            return "Hugging FaceのモデルURLを入力してください"
        self.set_notice("Hugging Faceからモデル情報を取得中…", "info")
        try:
            res = self.client.post("/api/models/json/add", {"url": url}, timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            return str(exc)
        if not isinstance(res, dict) or not res.get("ok"):
            return str(res.get("error", "追加に失敗しました") if isinstance(res, dict) else "追加に失敗しました")
        model = res.get("model") or {}
        mid = str(model.get("id") or "")
        warn = res.get("warning")
        msg = f"モデルを追加しました: {mid}"
        if warn:
            msg += "（量子化取得は後で再取得してください）"
        self.set_notice(msg, "ok" if not warn else "info")
        self._trigger_poll(profiles=True)
        return None

    def _submit_model_id(self, raw: str) -> str | None:
        p = self.current_profile()
        if not p:
            return "モデルが選択されていません"
        new_id = str(raw).strip()
        if not new_id:
            return "モデルIDを入力してください"
        if new_id == p.get("name"):
            return None
        if not self._persist_model_update(p, {"new_id": new_id}, success_notice=f"モデルIDを {new_id} に変更しました"):
            return self.notice or "変更に失敗しました"
        if self.settings_model_id:
            self.settings_model_id = new_id
        return None

    def _submit_model_name(self, raw: str) -> str | None:
        p = self.current_profile()
        if not p:
            return "モデルが選択されていません"
        name = str(raw).strip()
        if not name:
            return "表示名を入力してください"
        if not self._persist_model_update(p, {"name": name}, success_notice="表示名を変更しました"):
            return self.notice or "変更に失敗しました"
        return None

    def _submit_hf_url(self, raw: str) -> str | None:
        p = self.current_profile()
        if not p:
            return "モデルが選択されていません"
        url = str(raw).strip()
        if not url:
            return "Hugging FaceのモデルURLを入力してください"
        if not self._persist_model_update(p, {"hf_url": url}, success_notice="Hugging Face URLを変更しました（量子化の再取得で反映）"):
            return self.notice or "変更に失敗しました"
        return None

    def _submit_api_port(self, raw: str) -> str | None:
        text = str(raw).strip()
        if not text.isdigit():
            return "ポートは整数で入力してください (1..65535)"
        port = int(text)
        if not (1 <= port <= 65535):
            return "ポートは 1..65535 の範囲で入力してください"
        try:
            res = self.client.post("/api/settings/openai_port", {"port": port})
        except Exception as exc:  # noqa: BLE001
            return str(exc)
        if not isinstance(res, dict) or not res.get("ok"):
            err = res.get("error", "ポート変更に失敗しました") if isinstance(res, dict) else "ポート変更に失敗しました"
            return str(err)
        for key in ("openai_port", "openai_url", "openai_running", "openai_error",
                    "gui_port", "llama_port", "system_prompt", "default_system_prompt"):
            if key in res:
                self.settings[key] = res[key]
        self.set_notice(f"OpenAI APIポートを {port} に変更しました", "ok")
        return None

    def _open_add_model_modal(self) -> None:
        self._open_input_modal(
            "モデル追加（Hugging Face URL）",
            "",
            "例: https://huggingface.co/owner/repo",
            self._submit_add_model,
        )

    def _open_settings(self, model_id: str | None = None) -> None:
        if model_id is None:
            p = self.current_profile()
            model_id = str(p.get("name")) if p else ""
        else:
            for i, x in enumerate(self.profiles):
                if x.get("name") == model_id:
                    self.selected = i
                    break
        if not model_id:
            self.set_notice("モデルがありません", "error")
            return
        self.settings_model_id = model_id
        self._settings_return_view = "models" if self.view == "models" else "main"
        self.view = "settings"
        self.settings_index = 0
        self.settings_scroll = 0
        self.set_notice("", "info")

    def _open_api_port_modal(self) -> None:
        port = self.settings.get("openai_port")
        url = str(self.settings.get("openai_url") or "")
        if port is None:
            # derive from URL if possible
            m = re.search(r":(\d+)", url)
            port = int(m.group(1)) if m else 8765
        self._open_input_modal(
            "OpenAI互換API ポート", str(port),
            "整数で入力 (1..65535) — 変更は即時反映・保存されます",
            self._submit_api_port,
        )

    def _activate_settings_row(self, row: dict) -> None:
        p = self.current_profile()
        if not p:
            return
        key = row.get("key")
        if row.get("disabled"):
            self.set_notice(str(row.get("disabled_hint") or "この項目は変更できません"), "info")
            return
        if key == "id":
            self._open_input_modal(
                "モデルID 変更", str(p.get("name") or ""),
                "英数字・._- のみ / 変更するとモデルIDが更新されます",
                self._submit_model_id,
            )
        elif key == "name":
            self._open_input_modal(
                "表示名 変更", self._profile_title(p),
                "TUIに表示するモデル名",
                self._submit_model_name,
            )
        elif key == "ctx":
            self.start_context_edit()
        elif key == "vision":
            if self._supports_vision(p):
                self.toggle_vision()
        elif key == "loop":
            self.cycle_loop()
        elif key == "favorite":
            self._toggle_favorite(p)
        elif key == "hf_url":
            self._open_input_modal(
                "Hugging Face URL", str(p.get("hf_url") or ""),
                "例: https://huggingface.co/owner/repo",
                self._submit_hf_url,
            )
        elif key == "quant":
            q = str(row.get("quant") or "")
            if not q:
                return
            self.set_quant(q)
            v = self._variant(p, q)
            if v is not None and not v.get("available") and p.get("in_json"):
                self._open_confirm(
                    "量子化のダウンロード",
                    f"{self._profile_title(p)} の量子化 {q} はローカルにありません。\n"
                    f"Hugging Face からダウンロードしますか？",
                    lambda model_id=str(p["name"]), quant=q: self._download_model(model_id, quant),
                )
        elif key == "refresh_quant":
            self._refresh_quantizations_action(str(p.get("name") or ""))
        elif key == "download_quant":
            cfg = self.configs.get(str(p.get("name") or ""), {})
            q = str(cfg.get("quant") or p.get("selected_quant") or "")
            self._download_model(str(p.get("name") or ""), q)
        elif key == "delete_local":
            cfg = self.configs.get(str(p.get("name") or ""), {})
            q = str(cfg.get("quant") or p.get("selected_quant") or "")
            title = self._profile_title(p)
            self._open_confirm(
                "ローカルファイル削除",
                f"{title} の量子化 {q} のローカルファイルを削除します。\n"
                f"JSONのモデル定義は残ります。よろしいですか？",
                lambda model_id=str(p["name"]), quant=q: self._delete_local(model_id, quant),
            )
        elif key == "delete_json":
            title = self._profile_title(p)
            model_id = str(p["name"])
            self._open_confirm(
                "JSONからモデルを削除",
                f"{title} [{model_id}] を models.json から削除します。\n"
                f"ローカルに保存されたファイルは削除しません。よろしいですか？",
                lambda mid=model_id: self._delete_json_entry(mid),
            )

    def _handle_models_key(self, key: str) -> None:
        low = key.lower() if len(key) == 1 else key
        if key == "<up>" and self.profiles:
            self.selected = (self.selected - 1) % len(self.profiles)
            self.set_notice("", "info")
        elif key == "<down>" and self.profiles:
            self.selected = (self.selected + 1) % len(self.profiles)
            self.set_notice("", "info")
        elif key == "<enter>" and self.profiles:
            self._open_settings()
        elif low == "a":
            self._open_add_model_modal()
        elif low == "f" and self.profiles:
            self._toggle_favorite(self.current_profile())
        elif low == "d" and self.profiles:
            p = self.current_profile()
            if not p:
                return
            cfg = self.configs.get(str(p["name"]), {})
            q = str(cfg.get("quant") or p.get("selected_quant") or "—")
            if q in ("", "—"):
                self.set_notice("削除する量子化がありません", "info")
                return
            self._open_confirm(
                "ローカルファイル削除",
                f"{self._profile_title(p)} の量子化 {q} のローカルファイルを削除します。\n"
                f"JSONのモデル定義は残ります。よろしいですか？",
                lambda model_id=str(p["name"]), quant=q: self._delete_local(model_id, quant),
            )
        elif low == "x" and self.profiles:
            p = self.current_profile()
            if not p:
                return
            if not p.get("in_json"):
                self.set_notice("ローカル検出モデルはJSONに存在しません", "info")
                return
            self._open_confirm(
                "JSONからモデルを削除",
                f"{self._profile_title(p)} [{p.get('name')}] を models.json から削除します。\n"
                f"ローカルに保存されたファイルは削除しません。よろしいですか？",
                lambda mid=str(p["name"]): self._delete_json_entry(mid),
            )
        elif key in ("<esc>", "1"):
            self.view = "main"
            self.set_notice("", "info")
        elif low == "r":
            if not self._trigger_poll(profiles=True, manual=True):
                self.refresh(keep_notice=False)
                if self.connected:
                    self.set_notice("更新しました", "ok")
        elif key == "<ctrl-c>" or low == "q":
            self.running = False

    def _handle_settings_key(self, key: str) -> None:
        rows = self.settings_rows
        low = key.lower() if len(key) == 1 else key
        if key == "<esc>":
            self.view = self._settings_return_view or "main"
            self.set_notice("", "info")
            return
        if key in ("<up>", "<down>") and rows:
            delta = -1 if key == "<up>" else 1
            idx = self.settings_index
            for _ in range(max(1, len(rows))):
                idx = (idx + delta) % len(rows)
                if not rows[idx].get("section"):
                    break
            self.settings_index = idx
            return
        if key == "<enter>":
            if rows and 0 <= self.settings_index < len(rows):
                self._activate_settings_row(rows[self.settings_index])
            return
        if low == "t":
            p = self.current_profile()
            if p:
                variants = self._variants(p)
                if variants:
                    idx = next((i for i, v in enumerate(variants)
                                if v.get("quant") == self.configs.get(p["name"], {}).get("quant")), 0)
                    nxt = variants[(idx + 1) % len(variants)]
                    self._activate_settings_row({"key": "quant", "quant": nxt.get("quant")})
            return
        if low == "v":
            p = self.current_profile()
            if p and self._supports_vision(p):
                self.toggle_vision()
            return
        if low == "o":
            self.cycle_loop()
            return
        if low == "f":
            p = self.current_profile()
            if p:
                self._toggle_favorite(p)
            return
        if low == "r":
            p = self.current_profile()
            if p:
                self._refresh_quantizations_action(str(p.get("name") or ""))
            return
        if low == "d":
            p = self.current_profile()
            if p:
                cfg = self.configs.get(str(p["name"]), {})
                self._download_model(str(p["name"]), str(cfg.get("quant") or ""))
            return
        if key == "<delete>":
            p = self.current_profile()
            if p:
                self._activate_settings_row({"key": "delete_local"})
            return
        if key == "<ctrl-c>" or low == "q":
            self.running = False
            return

    def _handle_api_key(self, key: str) -> None:
        low = key.lower() if len(key) == 1 else key
        if key in ("<esc>", "1"):
            self.view = "main"
            self.set_notice("", "info")
        elif key == "<enter>" or low == "e":
            self._open_api_port_modal()
        elif key in ("<pgup>", "<up>"):
            self.api_scroll = max(0, self.api_scroll - (5 if key == "<pgup>" else 1))
        elif key in ("<pgdn>", "<down>"):
            self.api_scroll += 5 if key == "<pgdn>" else 1
        elif low == "r":
            if not self._trigger_poll(profiles=True, manual=True):
                self.refresh(keep_notice=False)
                if self.connected:
                    self.set_notice("更新しました", "ok")
        elif key == "<ctrl-c>" or low == "q":
            self.running = False

    # ---------- tuning view ----------
    @staticmethod
    def _tuning_key_for(model_id: str, quant: str, loop: int, vision: bool, ctx: int) -> str:
        return (
            f"{model_id}|{quant or 'default'}|loop{int(loop or 1)}|"
            f"vision-{'on' if vision else 'off'}|ctx{int(ctx or 0)}"
        )

    @staticmethod
    def _fmt_tuning_metrics(metrics: Any) -> str:
        if not isinstance(metrics, dict):
            return ""
        avg = metrics.get("decode_tok_s_avg")
        if avg is None:
            return ""
        try:
            txt = f"{float(avg):.2f} tok/s"
        except (TypeError, ValueError):
            return ""
        mn = metrics.get("decode_tok_s_min", metrics.get("min"))
        if isinstance(mn, (int, float)):
            txt += f" (min {float(mn):.2f})"
        return txt

    def _tuning_running(self) -> bool:
        st = self.tuning_status if isinstance(self.tuning_status, dict) else {}
        if st.get("running"):
            return True
        status = self.status if isinstance(self.status, dict) else {}
        tun = status.get("tuning")
        return bool(isinstance(tun, dict) and tun.get("running"))

    def _apply_tuning_status(self, status: Any) -> None:
        if not isinstance(status, dict):
            return
        running = bool(status.get("running"))
        job = status.get("job") if isinstance(status.get("job"), dict) else None
        self.tuning_status = {
            "running": running,
            "job": deepcopy(job) if job is not None else None,
        }
        prev = self._prev_tuning_run if isinstance(self._prev_tuning_run, dict) else {}
        was_running = bool(prev.get("running"))
        state = str((job or {}).get("state") or "")
        if was_running and not running:
            if state == "done":
                best = (job or {}).get("best_metrics")
                if not isinstance(best, dict):
                    best = ((job or {}).get("best") or {}).get("metrics")
                best = best if isinstance(best, dict) else {}
                msg = "自動チューニング完了"
                avg = best.get("decode_tok_s_avg")
                if isinstance(avg, (int, float)):
                    msg += f": {float(avg):.2f} tok/s"
                if (job or {}).get("saved"):
                    msg += "（自動プロファイル保存）"
                elif (job or {}).get("message"):
                    msg += f"（{str(job.get('message'))[:100]}）"
                self.set_notice(msg, "ok" if (job or {}).get("saved") else "info")
                self._trigger_poll(tuning=True)
            elif state == "cancelled":
                self.set_notice("自動チューニングを中止しました", "info")
                self._trigger_poll(tuning=True)
            elif state == "error":
                err = str((job or {}).get("error") or (job or {}).get("message") or "unknown error")
                self.set_notice("自動チューニング失敗: " + err[:160], "error")
                self._trigger_poll(tuning=True)
        self._prev_tuning_run = {
            "running": running,
            "job_id": str((job or {}).get("id") or ""),
            "state": state,
        }

    def _apply_tuning_data(self, data: Any) -> None:
        if not isinstance(data, dict) or not data:
            return
        if data.get("ok") is False and "entries" not in data and "targets" not in data:
            return
        self.tuning = deepcopy(data)
        self._tuning_dirty = False
        if isinstance(data.get("status"), dict):
            self._apply_tuning_status(data["status"])
        self._ensure_tuning_selection()

    def refresh_tuning(self, *, notify: bool = False) -> bool:
        if not hasattr(self.client, "get"):
            if notify:
                self.set_notice("チューニング情報を取得できません（API未対応）", "error")
            return False
        try:
            data = self.client.get("/api/tuning", timeout=8.0)
        except Exception as exc:  # noqa: BLE001
            if notify:
                self.set_notice(f"チューニング情報取得失敗: {exc}", "error")
            return False
        if not isinstance(data, dict) or not data:
            return False
        self._apply_tuning_data(data)
        return True

    def _open_tuning_view(self) -> None:
        if self.view not in ("tuning", "tuning_edit"):
            self._tuning_return_view = self.view
        self.view = "tuning"
        self.set_notice("", "info")
        self._ensure_tuning_selection()
        if not self._trigger_poll(tuning=True):
            self.refresh_tuning()

    def _profile_tuning_target(self, p: dict | None = None,
                               cfg: dict | None = None) -> dict | None:
        p = p if isinstance(p, dict) else self.current_profile()
        if not p:
            return None
        name = str(p.get("name") or "")
        if cfg is None:
            cfg = self.configs.get(name, {})
        cfg = cfg if isinstance(cfg, dict) else {}
        kind = "qwen4" if p.get("configurable") == "qwen4" else "standard"
        quant = str(cfg.get("quant") or p.get("selected_quant") or p.get("quant") or "default")
        loop = int(cfg.get("loop") or 1) if kind == "qwen4" else 1
        if "vision" in cfg:
            vision = bool(cfg.get("vision"))
        else:
            vision = bool(p.get("vision_enabled", p.get("default_vision", False))) \
                if self._supports_vision(p) else False
        try:
            ctx = int(cfg.get("ctx") or p.get("context") or p.get("ctx") or 0)
        except (TypeError, ValueError):
            ctx = 0
        key = self._tuning_key_for(name, quant, loop, vision, ctx)
        if kind == "qwen4":
            title = f"{name} {quant} loop{loop} Vision {'ON' if vision else 'OFF'} ctx{ctx}"
        else:
            title = f"{name} {quant} Vision {'ON' if vision else 'OFF'} ctx{ctx}"
        return {
            "key": key,
            "model_id": name,
            "quant": quant,
            "loop": loop,
            "vision": vision,
            "ctx": ctx,
            "kind": kind,
            "title": title,
        }

    def _tuning_targets(self) -> list[dict]:
        targets: list[dict] = []
        raw_targets = self.tuning.get("targets") if isinstance(self.tuning, dict) else None
        if isinstance(raw_targets, list):
            for item in raw_targets:
                if not isinstance(item, dict):
                    continue
                t = deepcopy(item)
                if not t.get("key"):
                    try:
                        t["key"] = self._tuning_key_for(
                            str(t.get("model_id") or ""), str(t.get("quant") or "default"),
                            int(t.get("loop") or 1), bool(t.get("vision")), int(t.get("ctx") or 0),
                        )
                    except (TypeError, ValueError):
                        continue
                t.setdefault("kind", "qwen4")
                if not t.get("title"):
                    t["title"] = str(t.get("key"))
                targets.append(t)
        current = self._profile_tuning_target()
        if current is not None:
            keys = {str(t.get("key") or "") for t in targets}
            if current["key"] not in keys:
                current["explicit"] = True
                targets.append(current)
        return targets

    def _ensure_tuning_selection(self) -> None:
        targets = self._tuning_targets()
        old = self.tuning_index
        if not targets:
            self.tuning_index = 0
        else:
            try:
                idx = int(self.tuning_index or 0)
            except (TypeError, ValueError):
                idx = 0
            self.tuning_index = max(0, min(idx, len(targets) - 1))
        if self.tuning_index != old:
            self.tuning_detail_scroll = 0
            self.tuning_scroll = 0

    def _current_tuning_target(self) -> dict | None:
        targets = self._tuning_targets()
        if not targets:
            return None
        try:
            idx = int(self.tuning_index or 0)
        except (TypeError, ValueError):
            idx = 0
        self.tuning_index = max(0, min(idx, len(targets) - 1))
        return targets[self.tuning_index]

    def _tuning_entry(self, target: dict | str | None = None) -> dict:
        key = ""
        if isinstance(target, str):
            key = target
        elif isinstance(target, dict):
            key = str(target.get("key") or "")
        elif target is None:
            cur = self._current_tuning_target()
            key = str(cur.get("key") or "") if cur else ""
        if not key or not isinstance(self.tuning, dict):
            return {}
        entries = self.tuning.get("entries")
        if not isinstance(entries, dict):
            return {}
        entry = entries.get(key)
        return entry if isinstance(entry, dict) else {}

    @staticmethod
    def _tuning_badges(target: dict, entry: dict) -> list[tuple[str, str]]:
        badges: list[tuple[str, str]] = []
        if isinstance(entry, dict):
            if entry.get("manual") is not None:
                badges.append(("[手動]", "bold magenta"))
            if entry.get("auto") is not None:
                badges.append(("[自動]", "bold cyan"))
        if target.get("explicit"):
            badges.append(("[明示]", "bold yellow"))
        if not badges:
            badges.append(("[基準]", "dim"))
        return badges

    def _tuning_summary_line(self, p: dict, cfg: dict) -> Text:
        target = self._profile_tuning_target(p, cfg)
        line = Text(no_wrap=True)
        line.append("チューニング [4 Tuning]: ", style="dim")
        if not target:
            line.append("[基準]", style="dim")
            return line
        entry = self._tuning_entry(target) or {}
        src = str(entry.get("active_source") or "baseline")
        label, style = {
            "manual": ("[手動]", "bold magenta"),
            "auto": ("[自動]", "bold cyan"),
            "baseline": ("[基準]", "dim"),
        }.get(src, (f"[{src}]", "dim"))
        if not entry and src == "baseline":
            label, style = "[基準]", "dim"
        line.append(label, style=style)
        metric_txt = self._fmt_tuning_metrics(entry.get("metrics"))
        if metric_txt:
            line.append(" " + metric_txt, style="bold green")
        eff = entry.get("config") if isinstance(entry.get("config"), dict) else None
        if eff:
            parts: list[str] = []
            if "cache_mib" in eff:
                parts.append(f"cache{eff.get('cache_mib')}")
            if "batch" in eff:
                parts.append(f"batch{eff.get('batch')}")
            if "ubatch" in eff:
                parts.append(f"ubatch{eff.get('ubatch')}")
            if "threads" in eff:
                parts.append(f"threads{eff.get('threads')}")
            if parts:
                line.append(" · " + " / ".join(parts), style="dim")
        if entry.get("resolve_error") or entry.get("manual_errors"):
            line.append(" ⚠", style="bold yellow")
        return line

    def request_reset_tuning(self, which: str) -> None:
        target = self._current_tuning_target()
        if not target:
            self.set_notice("チューニング対象がありません", "error")
            return
        entry = self._tuning_entry(target) or {}
        label = "手動" if which == "manual" else "自動"
        if not isinstance(entry.get(which), dict):
            self.set_notice(f"{label}プロファイルはありません", "info")
            return
        title = str(target.get("title") or target.get("key") or "")
        self._open_confirm(
            f"{label}チューニング削除",
            f"{title} の{label}プロファイルを削除しますか？\n"
            f"キー: {target.get('key')}",
            lambda w=which: self._post_reset_tuning(w),
        )

    def _post_reset_tuning(self, which: str) -> None:
        target = self._current_tuning_target()
        if not target:
            return
        key = str(target.get("key") or "")
        try:
            res = self.client.post("/api/tuning/reset", {"key": key, "which": which}, timeout=20.0)
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"削除失敗: {exc}", "error")
            return
        if not isinstance(res, dict) or not res.get("ok"):
            err = res.get("error") if isinstance(res, dict) else "unknown error"
            self.set_notice("削除失敗: " + str(err or "unknown error"), "error")
            return
        label = "手動" if which == "manual" else "自動"
        self.set_notice(f"{label}プロファイルを削除しました", "ok")
        if not self._trigger_poll(tuning=True):
            self.refresh_tuning()

    def start_tuning(self, mode: str) -> None:
        if self._tuning_running():
            self.set_notice("自動チューニングが実行中です（x で中止）", "info")
            return
        target = self._current_tuning_target()
        if not target:
            self.set_notice("チューニング対象がありません", "error")
            return
        mode_s = "full" if str(mode).lower() == "full" else "quick"
        server = self.status.get("server") if isinstance(self.status, dict) else {}
        server = server if isinstance(server, dict) else {}
        loaded = bool(server.get("running") or server.get("starting"))
        if loaded:
            title = str(target.get("title") or target.get("key") or "")
            mode_label = "フル" if mode_s == "full" else "クイック"
            self._open_confirm(
                "自動チューニング開始",
                f"ロード中のモデルを停止して{mode_label}チューニングを開始します。\n"
                f"対象: {title}\nよろしいですか？",
                lambda m=mode_s: self._post_start_tuning(m, True),
            )
            return
        self._post_start_tuning(mode_s, False)

    def _post_start_tuning(self, mode: str, confirm_stop: bool) -> None:
        target = self._current_tuning_target()
        if not target:
            self.set_notice("チューニング対象がありません", "error")
            return
        payload = {
            "target": target,
            "mode": mode,
            "confirm_stop": bool(confirm_stop),
        }
        try:
            res = self.client.post("/api/tuning/start", payload, timeout=30.0)
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"チューニング開始失敗: {exc}", "error")
            return
        if not isinstance(res, dict):
            self.set_notice("チューニング開始失敗: invalid response", "error")
            return
        if res.get("needs_confirmation") and not confirm_stop:
            title = str(target.get("title") or target.get("key") or "")
            mode_label = "フル" if mode == "full" else "クイック"
            self._open_confirm(
                "自動チューニング開始",
                f"ロード中のモデルを停止して{mode_label}チューニングを開始します。\n"
                f"対象: {title}\nよろしいですか？",
                lambda m=mode: self._post_start_tuning(m, True),
            )
            return
        if not res.get("ok"):
            err = str(res.get("error") or "開始に失敗しました")
            self.set_notice("チューニング開始失敗: " + err, "error")
            return
        status = {
            "running": bool(res.get("running", True)),
            "job": res.get("job") if isinstance(res.get("job"), dict) else None,
        }
        self._apply_tuning_status(status)
        if self._tuning_running():
            self.set_notice(
                f"自動チューニング（{'フル' if mode == 'full' else 'クイック'}）を開始しました",
                "ok",
            )
        else:
            self.set_notice("自動チューニングを開始しました", "ok")
        if not self._trigger_poll(tuning=True):
            self.refresh_tuning()

    def cancel_tuning(self) -> None:
        if not self._tuning_running():
            self.set_notice("実行中の自動チューニングはありません", "info")
            return
        try:
            res = self.client.post("/api/tuning/cancel", {}, timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"中止失敗: {exc}", "error")
            return
        if isinstance(res, dict) and res.get("ok") is False:
            self.set_notice("中止失敗: " + str(res.get("error") or "unknown error"), "error")
            return
        self.set_notice("自動チューニングの中止を要求しました", "info")
        if isinstance(res, dict) and ("running" in res or "job" in res):
            self._apply_tuning_status(res)
        if not self._trigger_poll(tuning=True):
            self.refresh_tuning()

    def _scroll_tuning_detail(self, delta: int) -> None:
        max_scroll = max(0, int(self._tuning_detail_max_scroll or 0))
        val = int(self.tuning_detail_scroll or 0) + int(delta)
        val = max(0, min(max_scroll, val))
        self.tuning_detail_scroll = val
        self.tuning_scroll = val

    def _handle_tuning_key(self, key: str) -> None:
        low = key.lower() if len(key) == 1 else key
        targets = self._tuning_targets()
        if key == "<esc>":
            back = self._tuning_return_view
            self.view = back if back in ("main", "models", "api", "settings") else "main"
            self.set_notice("", "info")
            return
        if key in ("<up>", "<down>") and targets:
            delta = -1 if key == "<up>" else 1
            self.tuning_index = (self.tuning_index + delta) % len(targets)
            self.tuning_detail_scroll = 0
            self.tuning_scroll = 0
            self.set_notice("", "info")
            return
        if key == "<pgup>":
            self._scroll_tuning_detail(-max(1, int(self._tuning_detail_page or 1)))
            return
        if key == "<pgdn>":
            self._scroll_tuning_detail(max(1, int(self._tuning_detail_page or 1)))
            return
        if key == "<home>":
            self.tuning_detail_scroll = 0
            self.tuning_scroll = 0
            return
        if key == "<end>":
            self._scroll_tuning_detail(10 ** 6)
            return
        if low == "q":
            self.start_tuning("quick")
        elif low == "f":
            self.start_tuning("full")
        elif low == "e" or key == "<enter>":
            self._open_tuning_edit()
        elif low == "x":
            self.cancel_tuning()
        elif low == "m":
            self.request_reset_tuning("manual")
        elif low == "a":
            self.request_reset_tuning("auto")
        elif low == "r":
            if not self._trigger_poll(tuning=True, manual=True):
                if self.refresh_tuning(notify=True):
                    self.set_notice("更新しました", "ok")
        elif key == "<ctrl-c>":
            self.running = False

    def _open_tuning_edit(self) -> None:
        target = self._current_tuning_target()
        if not target:
            self.set_notice("チューニング対象がありません", "error")
            return
        entry = self._tuning_entry(target) or {}
        manual = entry.get("manual") if isinstance(entry.get("manual"), dict) else None
        if manual is not None and isinstance(manual.get("config"), dict):
            cfg = manual["config"]
        elif isinstance(entry.get("config"), dict):
            cfg = entry["config"]
        elif isinstance(entry.get("baseline"), dict):
            cfg = entry["baseline"]
        else:
            cfg = {}
        self.tuning_edit_target = {
            "key": str(target.get("key") or ""),
            "target": deepcopy(target),
            "title": str(target.get("title") or target.get("key") or ""),
        }
        self.tuning_edit_buffer = json.dumps(cfg, ensure_ascii=False, indent=2)
        self.tuning_edit_cursor = len(self.tuning_edit_buffer)
        self.tuning_edit_scroll = 0
        self.tuning_edit_scroll_override = False
        self._tuning_return_view = "tuning"
        self.view = "tuning_edit"
        self.set_notice("手動チューニングJSONを編集中（Ctrl+S 保存 / Esc キャンセル）", "info")

    def _tuning_edit_lines(self) -> list[tuple[str, int, int]]:
        return _wrap_buffer(self.tuning_edit_buffer, max(8, int(self._tuning_edit_inner_w or 70)))

    def _tuning_edit_cursor_line(self,
                                 lines: list[tuple[str, int, int]] | None = None) -> tuple[int, int]:
        buf = self.tuning_edit_buffer
        self.tuning_edit_cursor = max(0, min(int(self.tuning_edit_cursor or 0), len(buf)))
        lines = lines if lines is not None else self._tuning_edit_lines()
        pos = self.tuning_edit_cursor
        for idx, (_raw, start, end) in enumerate(lines):
            if start <= pos <= end:
                return idx, pos - start
        return len(lines) - 1, len(lines[-1][0])

    def handle_tuning_edit_key(self, key: str) -> None:
        if key == "<ctrl-s>":
            self.save_tuning_edit()
            return
        if key in ("<esc>", "<ctrl-c>"):
            self.cancel_tuning_edit()
            return
        self.tuning_edit_scroll_override = False
        buf = self.tuning_edit_buffer
        self.tuning_edit_cursor = max(0, min(int(self.tuning_edit_cursor or 0), len(buf)))
        cur = self.tuning_edit_cursor
        if key == "<enter>":
            self.tuning_edit_buffer = buf[:cur] + "\n" + buf[cur:]
            self.tuning_edit_cursor = cur + 1
            return
        if key == "<tab>":
            self.tuning_edit_buffer = buf[:cur] + "  " + buf[cur:]
            self.tuning_edit_cursor = cur + 2
            return
        if key == "<backspace>":
            if cur > 0:
                self.tuning_edit_buffer = buf[:cur - 1] + buf[cur:]
                self.tuning_edit_cursor = cur - 1
            return
        if key == "<delete>":
            if cur < len(buf):
                self.tuning_edit_buffer = buf[:cur] + buf[cur + 1:]
            return
        if key == "<left>":
            self.tuning_edit_cursor = max(0, cur - 1)
            return
        if key == "<right>":
            self.tuning_edit_cursor = min(len(buf), cur + 1)
            return
        if key in ("<home>", "<end>", "<up>", "<down>", "<pgup>", "<pgdn>"):
            lines = self._tuning_edit_lines()
            line_idx, col = self._tuning_edit_cursor_line(lines)
            if key == "<home>":
                self.tuning_edit_cursor = lines[line_idx][1]
            elif key == "<end>":
                self.tuning_edit_cursor = lines[line_idx][2]
            elif key == "<up>" and line_idx > 0:
                prev = lines[line_idx - 1]
                self.tuning_edit_cursor = prev[1] + min(col, len(prev[0]))
            elif key == "<down>" and line_idx < len(lines) - 1:
                nxt = lines[line_idx + 1]
                self.tuning_edit_cursor = nxt[1] + min(col, len(nxt[0]))
            elif key == "<pgup>":
                target_line = max(0, line_idx - max(1, int(self._tuning_edit_inner_h or 1)))
                self.tuning_edit_cursor = lines[target_line][1] + min(col, len(lines[target_line][0]))
            elif key == "<pgdn>":
                target_line = min(len(lines) - 1, line_idx + max(1, int(self._tuning_edit_inner_h or 1)))
                self.tuning_edit_cursor = lines[target_line][1] + min(col, len(lines[target_line][0]))
            self.tuning_edit_cursor = max(0, min(self.tuning_edit_cursor, len(buf)))
            return
        if len(key) == 1 and ord(key) >= 32:
            self.tuning_edit_buffer = buf[:cur] + key + buf[cur:]
            self.tuning_edit_cursor = cur + 1

    def save_tuning_edit(self) -> None:
        try:
            cfg = json.loads(self.tuning_edit_buffer)
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"JSONエラー: {exc}", "error")
            return
        if not isinstance(cfg, dict):
            self.set_notice("JSONはオブジェクト { ... } で入力してください", "error")
            return
        edit = self.tuning_edit_target if isinstance(self.tuning_edit_target, dict) else {}
        key = str(edit.get("key") or "")
        target = edit.get("target") if isinstance(edit.get("target"), dict) else {}
        if not key:
            self.set_notice("編集対象がありません", "error")
            return
        try:
            res = self.client.post(
                "/api/tuning/manual",
                {"key": key, "target": target, "config": cfg},
                timeout=20.0,
            )
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"手動設定保存失敗: {exc}", "error")
            return
        if not isinstance(res, dict) or not res.get("ok"):
            err = res.get("error") if isinstance(res, dict) else "unknown error"
            self.set_notice("手動設定保存失敗: " + str(err or "unknown error"), "error")
            return
        self.view = "tuning"
        self.set_notice("手動チューニング設定を保存しました", "ok")
        if not self._trigger_poll(tuning=True):
            self.refresh_tuning()

    def cancel_tuning_edit(self) -> None:
        self.view = "tuning"
        self.tuning_edit_scroll_override = False
        self.set_notice("編集をキャンセルしました", "info")

    def start_prompt_edit(self) -> None:
        self.prompt_buffer = str(self.settings.get("system_prompt", ""))
        self.prompt_cursor = len(self.prompt_buffer)
        self._editor_scroll = 0
        self._editor_scroll_override = False
        self.editing_prompt = True
        self.set_notice("システムプロンプトを編集中（Ctrl+S 保存 / Esc キャンセル）", "info")

    def _cancel_prompt_edit(self) -> None:
        self.editing_prompt = False
        self._editor_scroll = 0
        self._editor_scroll_override = False
        self.set_notice("編集をキャンセルしました", "info")

    def save_prompt(self) -> None:
        try:
            res = self.client.post("/api/settings/system_prompt", {"prompt": self.prompt_buffer})
            if not res.get("ok"):
                self.set_notice("保存失敗: " + str(res.get("error", "unknown error")), "error")
                return
            for key in ("system_prompt", "default_system_prompt", "openai_url", "openai_running", "openai_error"):
                if key in res:
                    self.settings[key] = res[key]
            if "system_prompt" not in res:
                self.settings["system_prompt"] = self.prompt_buffer
            self.editing_prompt = False
            self._editor_scroll = 0
            self._editor_scroll_override = False
            self.prompt_scroll = 0
            if str(self.settings.get("system_prompt", "")).strip():
                self.set_notice("システムプロンプトを保存しました（APIに自動反映）", "ok")
            else:
                self.set_notice("システムプロンプトを空にしました（APIへは注入しません）", "info")
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"保存失敗: {exc}", "error")

    # ----- prompt editor cursor helpers -----
    def _clamp_cursor(self) -> None:
        if not isinstance(getattr(self, "prompt_cursor", None), int):
            self.prompt_cursor = len(self.prompt_buffer)
        self.prompt_cursor = max(0, min(self.prompt_cursor, len(self.prompt_buffer)))

    def _editor_lines(self) -> list[tuple[str, int, int]]:
        return _wrap_buffer(self.prompt_buffer, self._editor_inner_w)

    def _cursor_line(self, lines: list[tuple[str, int, int]] | None = None) -> tuple[int, int]:
        self._clamp_cursor()
        lines = lines if lines is not None else self._editor_lines()
        pos = self.prompt_cursor
        for idx, (_text, start, end) in enumerate(lines):
            if start <= pos <= end:
                return idx, pos - start
        return len(lines) - 1, len(lines[-1][0])

    def _insert_prompt(self, text: str) -> None:
        self._clamp_cursor()
        b = self.prompt_buffer
        c = self.prompt_cursor
        self.prompt_buffer = b[:c] + text + b[c:]
        self.prompt_cursor = c + len(text)

    def handle_prompt_key(self, key: str) -> None:
        self._clamp_cursor()
        if key == "<ctrl-s>":
            self.save_prompt()
            return
        if key in ("<esc>", "<ctrl-c>"):
            self._cancel_prompt_edit()
            return
        self._editor_scroll_override = False
        if key == "<enter>":
            self._insert_prompt("\n")
            return
        if key == "<backspace>":
            if self.prompt_cursor > 0:
                c = self.prompt_cursor
                self.prompt_buffer = self.prompt_buffer[:c - 1] + self.prompt_buffer[c:]
                self.prompt_cursor = c - 1
            return
        if key == "<delete>":
            c = self.prompt_cursor
            if c < len(self.prompt_buffer):
                self.prompt_buffer = self.prompt_buffer[:c] + self.prompt_buffer[c + 1:]
            return
        if key == "<left>":
            self.prompt_cursor = max(0, self.prompt_cursor - 1)
            return
        if key == "<right>":
            self.prompt_cursor = min(len(self.prompt_buffer), self.prompt_cursor + 1)
            return
        if key in ("<home>", "<end>", "<up>", "<down>", "<pgup>", "<pgdn>"):
            lines = self._editor_lines()
            line_idx, col = self._cursor_line(lines)
            if key == "<home>":
                self.prompt_cursor = lines[line_idx][1]
            elif key == "<end>":
                self.prompt_cursor = lines[line_idx][2]
            elif key == "<up>":
                if line_idx > 0:
                    prev = lines[line_idx - 1]
                    self.prompt_cursor = prev[1] + min(col, len(prev[0]))
            elif key == "<down>":
                if line_idx < len(lines) - 1:
                    nxt = lines[line_idx + 1]
                    self.prompt_cursor = nxt[1] + min(col, len(nxt[0]))
            elif key == "<pgup>":
                self.prompt_cursor = lines[max(0, line_idx - max(1, self._editor_inner_h))][1] + col
            elif key == "<pgdn>":
                self.prompt_cursor = lines[min(len(lines) - 1, line_idx + max(1, self._editor_inner_h))][1] + col
            self._clamp_cursor()
            return
        if len(key) == 1 and ord(key) >= 32:
            self._insert_prompt(key)

    # ----- mouse / wheel / hit testing -----
    def _add_click(self, x0: int, y0: int, x1: int, y1: int, action: str, arg: Any = None) -> None:
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
        self._clickables.append((int(x0), int(y0), int(x1), int(y1), action, arg))

    def _scroll_prompt(self, delta: int) -> None:
        prompt = str(self.settings.get("system_prompt", ""))
        if not prompt:
            return
        lines = _wrap_buffer(prompt, max(8, self._system_inner_w))
        max_scroll = max(0, len(lines) - max(1, self._system_inner_h))
        new = max(0, min(max_scroll, self.prompt_scroll + int(delta)))
        self.prompt_scroll = new

    def _handle_wheel(self, direction: str, x: int, y: int) -> bool:
        step = -1 if direction == "up" else 1
        if self.modal is not None:
            return False
        if self.view == "tuning":
            self._scroll_tuning_detail(step * 3)
            return True
        if self.view == "tuning_edit":
            lines = self._tuning_edit_lines()
            inner_h = max(1, int(self._tuning_edit_inner_h or 1))
            max_scroll = max(0, len(lines) - inner_h)
            scroll = max(0, min(max_scroll, int(self.tuning_edit_scroll or 0) + step * 3))
            self.tuning_edit_scroll = scroll
            self.tuning_edit_scroll_override = True
            return True
        if self.view == "models":
            if self.profiles:
                self.selected = (self.selected + step) % len(self.profiles)
                self.set_notice("", "info")
            return True
        if self.view == "settings":
            rows = self.settings_rows
            if rows:
                idx = self.settings_index
                for _ in range(max(1, len(rows))):
                    idx = (idx + step) % len(rows)
                    if not rows[idx].get("section"):
                        break
                self.settings_index = idx
            return True
        if self.view == "api":
            self.api_scroll = max(0, self.api_scroll + step * 3)
            return True
        sys_rect = self._rects.get("system")
        if sys_rect and sys_rect[0] <= x < sys_rect[0] + sys_rect[2] and sys_rect[1] <= y < sys_rect[1] + sys_rect[3]:
            if self.editing_prompt:
                if self.prompt_buffer:
                    self._editor_inner_w = max(8, sys_rect[2] - 4)
                    self._editor_inner_h = max(1, sys_rect[3] - 2)
                    lines = _wrap_buffer(self.prompt_buffer, self._editor_inner_w)
                    max_scroll = max(0, len(lines) - self._editor_inner_h)
                    if not self._editor_scroll_override:
                        self._editor_scroll = max(0, min(self._editor_scroll, max_scroll))
                        self._editor_scroll_override = True
                    self._editor_scroll = max(0, min(max_scroll, self._editor_scroll + step * 3))
            else:
                self._scroll_prompt(step * 3)
            return True
        models_rect = self._rects.get("models")
        if (models_rect and models_rect[0] <= x < models_rect[0] + models_rect[2]
                and models_rect[1] <= y < models_rect[1] + models_rect[3] and not self.editing_prompt):
            if self.profiles:
                self.selected = (self.selected + step) % len(self.profiles)
                self.set_notice("", "info")
            return True
        # Wheel anywhere else: scroll the prompt if it overflows, otherwise
        # move the model selection so the wheel never feels dead.
        if not self.editing_prompt:
            prompt = str(self.settings.get("system_prompt", ""))
            if prompt:
                lines = _wrap_buffer(prompt, max(8, self._system_inner_w))
                if len(lines) > max(1, self._system_inner_h):
                    self._scroll_prompt(step * 3)
                    return True
            if self.profiles:
                self.selected = (self.selected + step) % len(self.profiles)
                self.set_notice("", "info")
                return True
        return False

    def _on_prompt_click(self, x: int, y: int) -> None:
        rect = self._rects.get("system")
        if not rect:
            return
        inner_w = max(8, rect[2] - 4)
        inner_h = max(1, rect[3] - 2)
        inner_x = rect[0] + 2
        inner_y = rect[1] + 1
        if y < inner_y or y >= inner_y + inner_h:
            return
        row = y - inner_y
        if not self.editing_prompt:
            prev_scroll = self.prompt_scroll
            self.start_prompt_edit()
            lines = _wrap_buffer(self.prompt_buffer, inner_w)
            scroll = prev_scroll
        else:
            self._editor_inner_w = inner_w
            self._editor_inner_h = inner_h
            lines = _wrap_buffer(self.prompt_buffer, inner_w)
            scroll = self._editor_scroll
        scroll = max(0, min(scroll, max(0, len(lines) - inner_h)))
        idx = scroll + row
        if idx < 0 or idx >= len(lines):
            self._editor_scroll = scroll
            self._editor_scroll_override = False
            return
        raw, start, _end = lines[idx]
        col_cells = max(0, x - inner_x)
        acc = 0
        off = 0
        for ch in raw:
            cw = cell_len(ch)
            if acc + cw > col_cells:
                break
            acc += cw
            off += 1
        self.prompt_cursor = max(0, min(start + off, len(self.prompt_buffer)))
        self._editor_scroll = scroll
        self._editor_scroll_override = False
        self._clamp_cursor()

    def _invoke_action(self, action: str, arg: Any, double: bool, x: int, y: int) -> None:
        modal_actions = ("modal_submit", "modal_cancel", "modal_yes", "modal_no")
        if self.editing_prompt and action not in ("prompt_click", "save_prompt", "cancel_prompt") and action not in modal_actions:
            return
        if self.view == "tuning_edit" and action not in ("save_tuning_edit", "cancel_tuning_edit") and action not in modal_actions:
            return
        if action == "select_model":
            try:
                idx = int(arg)
            except (TypeError, ValueError):
                return
            if 0 <= idx < len(self.profiles):
                self.selected = idx
                self.set_notice("", "info")
                if double:
                    if self.view == "main":
                        self.load_selected()
                    else:
                        self._open_settings()
        elif action == "cycle_quant":
            self.cycle_quant()
        elif action == "set_quant":
            self.set_quant(str(arg))
        elif action == "toggle_vision":
            self.toggle_vision()
        elif action == "set_vision":
            self.set_vision(bool(arg))
        elif action == "cycle_loop":
            self.cycle_loop()
        elif action == "set_loop":
            try:
                self.set_loop(int(arg))
            except (TypeError, ValueError):
                pass
        elif action == "cycle_context":
            self.cycle_context()
        elif action == "edit_context":
            self.start_context_edit()
        elif action == "load":
            self.load_selected()
        elif action == "eject":
            self.eject()
        elif action == "edit_prompt":
            if not self.editing_prompt:
                self.start_prompt_edit()
        elif action == "prompt_click":
            self._on_prompt_click(x, y)
        elif action == "save_prompt":
            self.save_prompt()
        elif action == "cancel_prompt":
            self._cancel_prompt_edit()
        elif action == "open_settings":
            self._open_settings()
        elif action == "open_main":
            self.view = "main"
            self.set_notice("", "info")
        elif action == "open_models":
            self.view = "models"
            self.set_notice("", "info")
        elif action == "open_api":
            self.view = "api"
            self.set_notice("", "info")
        elif action == "open_tuning":
            self._open_tuning_view()
        elif action == "select_tuning_target":
            try:
                idx = int(arg)
            except (TypeError, ValueError):
                return
            targets = self._tuning_targets()
            if 0 <= idx < len(targets):
                self.tuning_index = idx
                self.tuning_detail_scroll = 0
                self.tuning_scroll = 0
                self.set_notice("", "info")
        elif action == "tuning_quick":
            self.start_tuning("quick")
        elif action == "tuning_full":
            self.start_tuning("full")
        elif action == "tuning_edit":
            self._open_tuning_edit()
        elif action == "tuning_cancel":
            self.cancel_tuning()
        elif action == "tuning_reset_manual":
            self.request_reset_tuning("manual")
        elif action == "tuning_reset_auto":
            self.request_reset_tuning("auto")
        elif action == "tuning_refresh":
            if not self._trigger_poll(tuning=True, manual=True):
                if self.refresh_tuning(notify=True):
                    self.set_notice("更新しました", "ok")
        elif action == "save_tuning_edit":
            self.save_tuning_edit()
        elif action == "cancel_tuning_edit":
            self.cancel_tuning_edit()
        elif action == "back_main":
            self.view = "main"
            self.set_notice("", "info")
        elif action == "back_prev":
            self.view = self._settings_return_view or "main"
            self.set_notice("", "info")
        elif action == "add_model":
            self._open_add_model_modal()
        elif action == "toggle_favorite":
            p = self.current_profile()
            if p:
                self._toggle_favorite(p)
        elif action == "delete_local":
            p = self.current_profile()
            if p:
                cfg = self.configs.get(str(p["name"]), {})
                q = str(cfg.get("quant") or p.get("selected_quant") or "—")
                self._open_confirm(
                    "ローカルファイル削除",
                    f"{self._profile_title(p)} の量子化 {q} のローカルファイルを削除します。\n"
                    f"JSONのモデル定義は残ります。よろしいですか？",
                    lambda model_id=str(p["name"]), quant=q: self._delete_local(model_id, quant),
                )
        elif action == "delete_json":
            p = self.current_profile()
            if p:
                if not p.get("in_json"):
                    self.set_notice("ローカル検出モデルはJSONに存在しません", "info")
                else:
                    mid = str(p["name"])
                    self._open_confirm(
                        "JSONからモデルを削除",
                        f"{self._profile_title(p)} [{mid}] を models.json から削除します。\n"
                        f"ローカルに保存されたファイルは削除しません。よろしいですか？",
                        lambda model_id=mid: self._delete_json_entry(model_id),
                    )
        elif action == "refresh_quantizations":
            p = self.current_profile()
            if p:
                self._refresh_quantizations_action(str(p["name"]))
        elif action == "download_quant":
            p = self.current_profile()
            if p:
                cfg = self.configs.get(str(p["name"]), {})
                self._download_model(str(p["name"]), str(cfg.get("quant") or p.get("selected_quant") or ""))
        elif action == "edit_api_port":
            self._open_api_port_modal()
        elif action == "settings_row":
            try:
                idx = int(arg)
            except (TypeError, ValueError):
                return
            if 0 <= idx < len(self.settings_rows):
                self.settings_index = idx
                self._activate_settings_row(self.settings_rows[idx])
        elif action == "modal_submit":
            self._modal_submit()
        elif action == "modal_cancel":
            self._modal_cancel()
        elif action == "modal_yes":
            self._modal_yes()
        elif action == "modal_no":
            self._modal_cancel()
        elif action == "refresh":
            if not self._trigger_poll(profiles=True, manual=True):
                self.refresh(keep_notice=False)
                if self.connected:
                    self.set_notice("更新しました", "ok")
        elif action == "quit":
            self.running = False

    def _handle_click(self, x: int, y: int, double: bool = False) -> bool:
        for (x0, y0, x1, y1, action, arg) in reversed(self._clickables):
            if x0 <= x <= x1 and y0 <= y <= y1:
                self._invoke_action(action, arg, double, x, y)
                return True
        return False

    def handle_key(self, key: str) -> None:
        if key.startswith("<click:") or key.startswith("<dblclick:"):
            is_dbl = key.startswith("<dblclick:")
            parts = key[1:-1].split(":")
            try:
                x, y = int(parts[1]), int(parts[2])
            except (ValueError, IndexError):
                return
            if not is_dbl:
                now = time.time()
                last_t, last_x, last_y = self._last_click
                if now - last_t <= 0.45 and abs(x - last_x) <= 1 and abs(y - last_y) <= 1:
                    is_dbl = True
                    self._last_click = (0.0, -1, -1)
                else:
                    self._last_click = (now, x, y)
            self._handle_click(x, y, double=is_dbl)
            return
        if key.startswith("<wheel:"):
            parts = key[1:-1].split(":")
            if len(parts) >= 4 and parts[1] in ("up", "down"):
                try:
                    x, y = int(parts[2]), int(parts[3])
                except ValueError:
                    return
                self._handle_wheel(parts[1], x, y)
            return
        if self.modal is not None:
            self.handle_modal_key(key)
            return
        if self.editing_prompt:
            self.handle_prompt_key(key)
            return
        if self.view == "tuning_edit":
            self.handle_tuning_edit_key(key)
            return
        if key == "<tab>":
            order = {"main": "models", "models": "api", "api": "tuning", "tuning": "main"}
            nxt = order.get(self.view, "main")
            if nxt == "tuning":
                self._open_tuning_view()
            else:
                self.view = nxt
                self.set_notice("", "info")
            return
        if key in ("1", "2", "3", "4"):
            if key == "4":
                self._open_tuning_view()
                return
            self.view = {"1": "main", "2": "models", "3": "api"}[key]
            self.set_notice("", "info")
            return
        if self.view == "models":
            self._handle_models_key(key)
            return
        if self.view == "settings":
            self._handle_settings_key(key)
            return
        if self.view == "api":
            self._handle_api_key(key)
            return
        if self.view == "tuning":
            self._handle_tuning_key(key)
            return
        if key == "<up>" and self.profiles:
            self.selected = (self.selected - 1) % len(self.profiles)
            self.set_notice("", "info")
            return
        if key == "<down>" and self.profiles:
            self.selected = (self.selected + 1) % len(self.profiles)
            self.set_notice("", "info")
            return
        if key == "<pgup>":
            self._scroll_prompt(-max(1, self._system_inner_h - 1))
            return
        if key == "<pgdn>":
            self._scroll_prompt(max(1, self._system_inner_h - 1))
            return
        if key == "<home>":
            self.prompt_scroll = 0
            return
        if key == "<end>":
            self._scroll_prompt(10 ** 6)
            return
        if key == "<enter>":
            self.load_selected()
            return
        if key == "<esc>":
            self.set_notice("", "info")
            return
        low = key.lower() if len(key) == 1 else key
        if low == "q":
            self.running = False
        elif low == "u":
            self.eject()
        elif low == "t":
            self.cycle_quant()
        elif low == "v":
            self.toggle_vision()
        elif low == "o":
            self.cycle_loop()
        elif low == "c":
            self.start_context_edit()
        elif low == "p":
            self.start_prompt_edit()
        elif low == "s" or low == "m":
            self._open_settings()
        elif low == "f":
            p = self.current_profile()
            if p:
                self._toggle_favorite(p)
        elif low == "r":
            if self._trigger_poll(profiles=True, manual=True):
                return
            self.refresh(keep_notice=False)
            if self.connected:
                self.set_notice("更新しました", "ok")
        elif key == "<ctrl-c>":
            self.running = False

    # ---------- data refresh ----------
    def _set_profiles(self, profiles: list[dict]) -> None:
        selected_name = ""
        if self.profiles:
            self.selected = max(0, min(self.selected, len(self.profiles) - 1))
            selected_name = str(self.profiles[self.selected].get("name", ""))
        self.profiles = list(profiles)
        self._ensure_configs()
        if selected_name:
            for i, p in enumerate(self.profiles):
                if p.get("name") == selected_name:
                    self.selected = i
                    break
            else:
                self.selected = max(0, min(self.selected, len(self.profiles) - 1))
        else:
            self.selected = max(0, min(self.selected, len(self.profiles) - 1))

    @staticmethod
    def _settings_from_status(status: dict, current: dict | None = None) -> dict:
        cur = current or {}
        return {
            "system_prompt": status.get("system_prompt", cur.get("system_prompt", "")),
            "default_system_prompt": status.get("default_system_prompt", cur.get("default_system_prompt", "")),
            "openai_url": status.get("openai_url", cur.get("openai_url", "")),
            "openai_running": status.get("openai_running", cur.get("openai_running", False)),
            "openai_error": status.get("openai_error", cur.get("openai_error", "")),
            "openai_port": status.get("openai_port", cur.get("openai_port", OPENAI_PORT)),
            "gui_port": status.get("gui_port", cur.get("gui_port", GUI_PORT)),
            "llama_port": status.get("llama_port", cur.get("llama_port", LLAMA_PORT)),
            "models_json": status.get("models_json", cur.get("models_json", "")),
        }

    def _handle_download_transition(self, download: dict | None) -> None:
        new = download if isinstance(download, dict) else {}
        prev = self._prev_download or {}
        old_status = str(prev.get("status") or "")
        new_status = str(new.get("status") or "")
        self.download = new or None
        if old_status == "downloading" and new_status == "done":
            self.set_notice(f"ダウンロード完了: {new.get('profile') or ''}", "ok")
            self._trigger_poll(profiles=True)
        elif old_status == "downloading" and new_status == "error":
            self.set_notice(f"ダウンロード失敗: {new.get('error') or 'unknown error'}", "error")
            self._trigger_poll(profiles=True)
        self._prev_download = dict(new)

    def _last_log_line(self, server: dict) -> str:
        log = str(server.get("log_tail") or "")
        lines = [ln.strip() for ln in log.splitlines() if ln.strip()]
        if not lines:
            return ""
        pick = ""
        for ln in reversed(lines[-40:]):
            low = ln.lower()
            if any(tok in low for tok in ("error", "failed", "invalid", "unknown", "cannot", "out of memory", "oom")):
                pick = ln
                break
        if not pick:
            pick = lines[-1]
        pick = " ".join(pick.split())
        return pick if len(pick) <= 160 else pick[:159] + "…"

    def _handle_server_transition(self, server: dict) -> None:
        running = bool(server.get("running"))
        starting = bool(server.get("starting"))
        error = str(server.get("error") or "").strip()
        prev = self._prev_server or {}
        was_running = bool(prev.get("running"))
        was_starting = bool(prev.get("starting"))

        if error and not running and not starting:
            if (self._awaiting_load or was_starting) and error != self._notified_error:
                detail = self._last_log_line(server)
                msg = "ロード失敗: " + error
                if detail and detail not in error:
                    msg += f" — {detail}"
                self.set_notice(msg, "error")
                self._notified_error = error
                self._awaiting_load = False
            self.last_load_error = error
        elif running:
            if self._awaiting_load:
                self.set_notice(f"ロード完了: {self._loaded_label()}", "ok")
                self._awaiting_load = False
            elif was_starting and not was_running:
                self.set_notice(f"ロード完了: {self._loaded_label()}", "ok")
            self.last_load_error = ""
            self._notified_error = ""
        elif starting:
            self.last_load_error = ""
        elif not running and not starting and was_starting:
            self.last_load_error = "サーバーが終了しました"
            self.set_notice("ロード失敗: サーバーが終了しました（ログを確認してください）", "error")
            self._awaiting_load = False
        self._prev_server = dict(server)

    def _apply_data(self, profiles: list[dict] | None, status: dict, keep_notice: bool = True) -> None:
        was_connected = self.connected
        if profiles is not None:
            self._set_profiles(profiles)
        if isinstance(status, dict):
            self.status = status
            self.settings = self._settings_from_status(status, self.settings)
            self.json_path = str(self.settings.get("models_json") or self.json_path or "")
            self._ensure_configs()
            self._handle_server_transition(status.get("server") or {})
            self._handle_download_transition(status.get("download"))
            if isinstance(status.get("tuning"), dict):
                self._apply_tuning_status(status["tuning"])
        self.connected = True
        if not keep_notice:
            self.set_notice("", "info")
        elif not was_connected:
            self.set_notice("APIに再接続しました", "ok")

    def refresh(self, keep_notice: bool = True) -> bool:
        try:
            profiles = self.client.get("/api/profiles", timeout=5.0)
            status = self.client.get("/api/status", timeout=10.0)
            self._apply_data(
                list(profiles.get("profiles") or []),
                status,
                keep_notice=keep_notice,
            )
            if hasattr(self.client, "get"):
                try:
                    self.refresh_tuning()
                except Exception:  # noqa: BLE001
                    pass
            self.last_poll = time.time()
            return True
        except Exception as exc:  # noqa: BLE001
            self.connected = False
            self.set_notice(f"API接続エラー: {exc}", "error")
            return False

    def apply_snapshot(self, snap: dict | None) -> bool:
        if not isinstance(snap, dict):
            return False
        if snap.get("error"):
            self.connected = False
            self._manual_refresh = False
            self.set_notice(f"API接続エラー: {snap['error']}", "error")
            return True
        status = snap.get("status")
        profiles = snap.get("profiles")
        if isinstance(status, dict):
            self._apply_data(profiles if isinstance(profiles, list) else None, status, keep_notice=True)
        if isinstance(snap.get("tuning"), dict):
            self._apply_tuning_data(snap["tuning"])
        if self._manual_refresh:
            self._manual_refresh = False
            self.connected = True
            self.set_notice("更新しました", "ok")
        self.last_poll = time.time()
        return True

    # ---------- rendering helpers ----------
    def _console_size(self) -> tuple[int, int]:
        try:
            size = self.console.size
            return max(1, int(size.width)), max(1, int(size.height))
        except Exception:  # noqa: BLE001
            return 80, 24

    def _selected_label(self, p: dict, cfg: dict) -> str:
        title = self._profile_title(p)
        star = "★ " if p.get("favorite") else ""
        if p.get("configurable") == "qwen4":
            return f"{star}{title} · {cfg.get('quant', '—')} [{p['name']}]"
        variants = self._variants(p)
        if len(variants) > 1:
            return f"{star}{title} · {cfg.get('quant', '—')} [{p['name']}]"
        return f"{star}{title} [{p['name']}]"

    def _loaded_label(self) -> str:
        server = self.status.get("server") or {}
        prof = server.get("profile") or ""
        opts = server.get("options") or {}
        prof_obj = self._profile_by_name(prof) if prof else None
        title = self._profile_title(prof_obj) if prof_obj else prof
        if server.get("starting"):
            warm = server.get("warmup") or {}
            if warm.get("active"):
                total = int(warm.get("total") or 0)
                done = int(warm.get("completed") or 0)
                q = f" · {opts.get('quant')}" if opts.get("quant") else ""
                return f"ウォームアップ中: {title}{q} ({done}/{total}) [{prof or '—'}]"
            if opts.get("quant"):
                return f"ロード中: {title} · {opts.get('quant')} [{prof}]"
            return f"ロード中: {title if prof else '—'} [{prof or '—'}]"
        if server.get("running"):
            tag = "外部サーバー" if server.get("external") else "ロード済み"
            if not prof:
                return tag
            if opts.get("quant") or opts.get("vision") is not None or opts.get("mode"):
                parts = []
                if opts.get("quant"):
                    parts.append(str(opts.get("quant")))
                loop_val = int(opts.get("loop", 1) or 1)
                if loop_val > 1:
                    parts.append(f"loop {loop_val}")
                if opts.get("vision") is not None:
                    parts.append("Vision ON" if opts.get("vision") else "Vision OFF")
                if server.get("ctx"):
                    parts.append(f"{int(server.get('ctx') or 0):,} ctx")
                detail = f"  ({', '.join(parts)})" if parts else ""
                return f"{tag}: {title} [{prof}]{detail}"
            return f"{tag}: {title} [{prof}]"
        return "未ロード"

    # ----- header -----
    def _header_panel(self) -> Panel:
        server = self.status.get("server") or {}
        running = bool(server.get("running"))
        starting = bool(server.get("starting"))
        spin = "◐◓◑◒"[int(time.time() * 4) % 4]
        if not self.connected:
            status_text = Text("✖ API disconnected", style="bold red")
        elif self._tuning_running():
            status_text = Text(f"{spin} Tuning…", style="bold yellow")
        elif starting:
            status_text = Text(f"{spin} Loading…", style="bold yellow")
        elif running:
            status_text = Text("● Loaded" + (" (external)" if server.get("external") else ""), style="bold green")
        elif self.last_load_error:
            status_text = Text("✖ Load failed", style="bold red")
        else:
            status_text = Text("○ Not loaded", style="bold #98A4B8")

        w, _h = self._console_size()
        inner_w = max(20, w - 4)
        p = self.current_profile()
        selected_label = "—"
        if p:
            selected_label = self._selected_label(p, self.configs.get(p["name"], {}))

        top = Table.grid(expand=True)
        top.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        top.add_column(justify="right", no_wrap=True)
        title = Text(no_wrap=True, overflow="ellipsis")
        title.append("HIKARI-K", style="bold #BCA9FF")
        title.append("  TUI ", style="bold white")
        tabs = (("main", "1 Main"), ("models", "2 Models"), ("api", "3 API"), ("tuning", "4 Tuning"))
        tab_actions = {
            "main": "open_main", "models": "open_models",
            "api": "open_api", "tuning": "open_tuning",
        }
        header_rect = self._rects.get("header") if isinstance(self._rects, dict) else None
        tab_pos = cell_len("HIKARI-K  TUI ")
        tab_x = (int(header_rect[0]) + 2) if header_rect else 0
        tab_y = (int(header_rect[1]) + 1) if header_rect else 0
        for view_id, label in tabs:
            active = (
                self.view == view_id
                or (view_id == "main" and self.view == "settings")
                or (view_id == "tuning" and self.view == "tuning_edit")
            )
            token = f" {label} "
            title.append(token, style="bold white on #3A2E5C" if active else "dim")
            if header_rect:
                self._add_click(
                    tab_x + tab_pos, tab_y,
                    tab_x + tab_pos + cell_len(token) - 1, tab_y,
                    tab_actions[view_id],
                )
            tab_pos += cell_len(token)
        top.add_row(title, status_text)

        api_url = self.settings.get("openai_url") or f"http://127.0.0.1:{OPENAI_PORT}/v1"
        api_running = bool(self.settings.get("openai_running"))
        dl_txt = ""
        if isinstance(self.download, dict) and self.download.get("status") == "downloading":
            dl_txt = f" · DL {float(self.download.get('pct') or 0):.0f}%"
        if inner_w >= 92:
            api = Text(f"OpenAI API: {api_url}\n{'openai ok' if api_running else 'openai unavailable'}{dl_txt}", style="dim")
        else:
            short_url = api_url.replace("http://", "").replace("/v1", "")
            api = Text(f"API {short_url}\n{'ok' if api_running else 'unavailable'}{dl_txt}", style="dim")

        bottom = Table.grid(expand=True)
        bottom.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        bottom.add_column(justify="right", no_wrap=True)
        sel = Text(no_wrap=True, overflow="ellipsis")
        sel.append("選択: ", style="dim")
        sel.append(selected_label, style="bold white")
        sel.append("\n" + self._loaded_label(), style="white")
        bottom.add_row(sel, api)
        return Panel(Group(top, bottom), border_style="bright_blue", padding=(0, 1))

    # ----- models -----
    def _models_panel(self, width: int, height: int) -> Panel:
        inner_w = max(10, width - 4)
        if not self.profiles:
            body = Text("モデルが見つかりません。r で更新してください。", style="dim")
            return Panel(body, title="MODELS", border_style="grey37", padding=(0, 1))
        n = len(self.profiles)
        usable_rows = max(1, height - 2)
        rows_budget = max(1, usable_rows - 2)  # header + rule
        start, end = 0, n
        if n > rows_budget:
            start, end = 0, min(n, rows_budget)
            for cap in range(rows_budget, 0, -1):
                s = max(0, min(self.selected - cap // 2, n - cap))
                e = min(n, s + cap)
                total = cap + (1 if s > 0 else 0) + (1 if e < n else 0)
                if total <= rows_budget:
                    start, end = s, e
                    break
        state_w = 7
        model_w = max(6, inner_w - 2 - 1 - state_w)
        show_id = model_w >= 28
        lines: list[Text] = []
        model_rows: list[tuple[int, int]] = []

        header = Text(no_wrap=True)
        header.append("  ")
        header.append("MODEL / ID".ljust(model_w)[:model_w], style="bold #98A4B8")
        header.append(" ")
        header.append("STATE".rjust(state_w), style="bold #98A4B8")
        lines.append(_fit_line(header, inner_w))
        lines.append(Text("─" * inner_w, style="grey37", no_wrap=True))

        server = self.status.get("server") or {}
        loaded_profile = server.get("profile") or ""
        is_loaded = bool(server.get("running") or server.get("starting"))
        for idx in range(start, end):
            p = self.profiles[idx]
            name = p.get("name", "")
            title = ("★ " if p.get("favorite") else "") + self._profile_title(p)
            selected = idx == self.selected
            loaded = loaded_profile == name and is_loaded
            if loaded:
                state = "loading" if server.get("starting") else "loaded"
                state_style = "yellow" if server.get("starting") else "bold green"
            elif p.get("available"):
                state = "local"
                state_style = "green"
            else:
                state = "missing"
                state_style = "red"

            model_txt = Text(no_wrap=True)
            model_txt.append(title, style="bold #FFD166" if p.get("favorite") else "bold white")
            if show_id:
                model_txt.append(" · ", style="dim")
                model_txt.append(name, style="dim")
            model_txt = _fit_line(model_txt, model_w)
            row = Text(style="on #252D42" if selected else "white", no_wrap=True)
            row.append("▶ " if selected else "  ", style="bold #BCA9FF" if selected else "dim")
            row.append_text(model_txt)
            row.append(" ")
            row.append(state.rjust(state_w), style=state_style)
            model_rows.append((idx, len(lines)))
            lines.append(_fit_line(row, inner_w))

        if start > 0:
            lines.append(_fit_line(Text(f"… 上に {start} 件", style="dim"), inner_w))
        if end < n:
            lines.append(_fit_line(Text(f"… 下に {n - end} 件", style="dim"), inner_w))

        lines = lines[:usable_rows]
        rect = self._rects.get("models")
        if rect is not None:
            content_x = rect[0] + 2
            content_y = rect[1] + 1
            for idx, line_no in model_rows:
                if line_no >= len(lines):
                    continue
                y = content_y + line_no
                self._add_click(rect[0] + 1, y, rect[0] + rect[2] - 2, y, "select_model", idx)
        title_txt = f"MODELS  ({self.selected + 1}/{n})  ↑/↓"
        return Panel(Text("\n").join(lines), title=title_txt, border_style="grey37", padding=(0, 1))

    # ----- config -----
    @staticmethod
    def _qwen4_mode_short(cfg: dict) -> str:
        vis = bool(cfg.get("vision"))
        ctx = int(cfg.get("ctx") or 0)
        if not vis:
            return "テキスト"
        return "画像ショート" if ctx < 65536 else "画像ロング"

    @staticmethod
    def _qwen4_mode_long(cfg: dict) -> str:
        vis = bool(cfg.get("vision"))
        ctx = int(cfg.get("ctx") or 0)
        if not vis:
            return "テキスト専用"
        return "画像ショート（GPU0 mmproj）" if ctx < 65536 else "画像ロング（CPU mmproj）"

    @staticmethod
    def _loop_label(p: dict, cfg: dict) -> str:
        val = int(cfg.get("loop") or 0)
        for item in p.get("loops") or []:
            if int(item.get("value", 0)) == val:
                return str(item.get("label", val))
        return str(val)

    @staticmethod
    def _selected_variant_label(p: dict, cfg: dict) -> str:
        return str(cfg.get("quant") or "—")

    def _vision_line(self, p: dict, cfg: dict, *, compact: bool = False) -> Text:
        l = Text()
        if not self._supports_vision(p):
            l.append("画像: 非対応", style="dim")
            return l
        vis = bool(cfg.get("vision"))
        l.append("画像[v]: " if compact else "画像入力 [v]: ", style="dim")
        l.append("● ON  " if vis else "○ ON  ", style="bold #BCA9FF" if vis else "white")
        l.append("○ OFF" if vis else "● OFF", style="bold #BCA9FF" if not vis else "white")
        return l

    def _quant_line(self, p: dict, cfg: dict, variants: list[dict], *, compact: bool = False,
                    suffix: bool = True) -> Text:
        quant = str(cfg.get("quant") or "")
        l = Text()
        l.append("量子化[t]: " if compact else "量子化 [t]: ", style="dim")
        for item in variants:
            q = str(item.get("quant", ""))
            on = q == quant
            avail = "" if item.get("available") else ("(未導入)" if suffix else "×")
            l.append(("● " if on else "○ ") + q + avail + (" " if compact else "  "),
                     style="bold #BCA9FF" if on else ("red" if not item.get("available") else "white"))
        return l

    def _config_lines(self, mode: str, p: dict, cfg: dict) -> list[Text]:
        lines: list[Text] = []
        name = str(p.get("name", ""))
        title = self._profile_title(p)
        star = " ★" if p.get("favorite") else ""
        is_q4 = p.get("configurable") == "qwen4"
        variants = self._variants(p)
        quant = str(cfg.get("quant") or "")
        v = self._variant(p, quant) or (variants[0] if variants else {})
        available = bool(v.get("available", p.get("available")))
        size_gb = float(v.get("size_gb") or p.get("size_gb") or 0)
        vis = bool(cfg.get("vision"))
        loops = p.get("loops") or []
        qual = self._loop_label(p, cfg) if is_q4 else ""
        loop_val = int(cfg.get("loop") or 0) if is_q4 else 0
        ctx = int(cfg.get("ctx") or p.get("ctx") or 0)
        ctx_max = self._ctx_max_of(p)
        status_txt = "ローカル" if available else "未導入"
        status_style = "green" if available else "red"

        if mode == "full":
            lines.append(Text(title + star, style="bold white"))
            l = Text(); l.append("モデルID: ", style="dim"); l.append(name, style="cyan"); lines.append(l)
            lines.append(self._quant_line(p, cfg, variants))
            if self._supports_vision(p):
                lines.append(self._vision_line(p, cfg))
            else:
                lines.append(Text("画像入力: 非対応", style="dim"))
            if is_q4:
                l = Text(); l.append("loop [o]: ", style="dim")
                for item in loops:
                    on = int(item.get("value", 0)) == loop_val
                    l.append(("● " if on else "○ ") + str(item.get("label", "")),
                             style="bold #BCA9FF" if on else "white")
                    l.append("  ")
                lines.append(l)
            lines.append(Text(f"コンテキスト [c]: {ctx:,} / {ctx_max:,} tokens"))
            if is_q4:
                lines.append(Text(f"動作モード: {self._qwen4_mode_long(cfg)}", style="dim"))
            lines.append(self._tuning_summary_line(p, cfg))
            if available:
                lines.append(Text(f"状態: ローカル · {size_gb:.2f} GB", style="green"))
            else:
                lines.append(Text("状態: 未導入（選択中の量子化は未ダウンロード）", style="red"))
            lines.append(Text(self._loaded_label(), style="bold"))
        elif mode == "medium":
            l = Text(); l.append(f"{title} · {quant}{star} ", style="bold white"); l.append(f"[{name}]", style="cyan")
            lines.append(l)
            lines.append(self._quant_line(p, cfg, variants, suffix=False))
            lines.append(self._vision_line(p, cfg))
            if is_q4:
                l = Text(); l.append("loop [o]: ", style="dim")
                for item in loops:
                    on = int(item.get("value", 0)) == loop_val
                    l.append(("● " if on else "○ ") + str(item.get("label", "")),
                             style="bold #BCA9FF" if on else "white")
                    l.append("  ")
                lines.append(l)
            lines.append(Text(f"ctx [c]: {ctx:,} / {ctx_max:,}" + (
                f" · {self._qwen4_mode_short(cfg)}" if is_q4 else ""), style="dim"))
            lines.append(self._tuning_summary_line(p, cfg))
            lines.append(Text(f"状態: {status_txt}" + (f" · {size_gb:.2f} GB" if available else ""), style=status_style))
            lines.append(Text(self._loaded_label(), style="bold"))
        elif mode == "compact":
            l = Text(); l.append(f"{title} · {quant}{star} ", style="bold white"); l.append(f"[{name}]", style="cyan")
            lines.append(l)
            lines.append(self._quant_line(p, cfg, variants, compact=True, suffix=False))
            l = self._vision_line(p, cfg, compact=True)
            if is_q4:
                l.append("  loop[o]: ", style="dim")
                l.append(qual)
            lines.append(l)
            l = Text()
            l.append(f"ctx[c]: {ctx:,}/{ctx_max:,} · ", style="dim")
            l.append(status_txt, style=status_style)
            lines.append(l)
            lines.append(self._tuning_summary_line(p, cfg))
        else:  # minimal
            l = Text(); l.append(f"{title}{star} ", style="bold white"); l.append(f"[{name}]", style="cyan")
            lines.append(l)
            lines.append(self._quant_line(p, cfg, variants, compact=True, suffix=False))
            l = self._vision_line(p, cfg, compact=True)
            l.append(f"  ctx:{ctx:,}/{ctx_max:,}")
            lines.append(l)
            lines.append(self._tuning_summary_line(p, cfg))
        return lines

    def _config_text(self, mode: str, p: dict, cfg: dict) -> Text:
        out = Text()
        for i, line in enumerate(self._config_lines(mode, p, cfg)):
            if i:
                out.append("\n")
            out.append_text(line)
        return out

    def _config_line_count(self, mode: str, p: dict, cfg: dict, inner_w: int) -> int:
        return len(_wrap_lines(self.console, self._config_text(mode, p, cfg), max(1, inner_w)))

    def _config_action_specs(self, mode: str, p: dict, cfg: dict) -> dict[int, list[tuple[str, str, Any]]]:
        """Map logical config line -> [(clickable marker, action, arg)]."""
        specs: dict[int, list[tuple[str, str, Any]]] = {}
        lines = self._config_lines(mode, p, cfg)
        variants = self._variants(p)
        loops = p.get("loops") or []
        for i, line in enumerate(lines):
            plain = line.plain
            entries: list[tuple[str, str, Any]] = []
            if "量子化" in plain:
                entries.append(("量子化", "cycle_quant", None))
                for item in variants:
                    q = str(item.get("quant", ""))
                    if q and q in plain:
                        entries.append((q, "set_quant", q))
            if self._supports_vision(p) and "画像" in plain:
                entries.extend([
                    ("画像", "toggle_vision", None),
                    ("ON", "set_vision", True),
                    ("OFF", "set_vision", False),
                ])
            if p.get("configurable") == "qwen4" and "loop" in plain:
                entries.append(("loop", "cycle_loop", None))
                if mode == "full":
                    for item in loops:
                        label = str(item.get("label", ""))
                        if label and label in plain:
                            entries.append((label, "set_loop", int(item.get("value", 0))))
            combined = any(k in plain for k in ("量子化", "画像", "loop"))
            if "ctx" in plain:
                entries.append(("ctx" if combined else "", "edit_context", None))
            elif "コンテキスト" in plain:
                entries.append(("コンテキスト" if combined else "", "edit_context", None))
            if "チューニング" in plain:
                entries.append(("チューニング", "open_tuning", None))
            if entries:
                specs[i] = entries
        return specs

    def _register_config_clicks(self, mode: str, p: dict, cfg: dict, rect: tuple[int, int, int, int], inner_w: int) -> None:
        lines = self._config_lines(mode, p, cfg)
        specs = self._config_action_specs(mode, p, cfg)
        content_x = rect[0] + 2
        content_y = rect[1] + 1
        max_y = rect[1] + rect[3] - 2
        y = content_y
        for i, line in enumerate(lines):
            wrapped = _wrap_lines(self.console, line, inner_w)
            h = len(wrapped)
            line_specs = specs.get(i)
            if line_specs and y <= max_y:
                if len(line_specs) == 1 and line_specs[0][0] == "":
                    self._add_click(content_x, y, content_x + inner_w - 1, min(max_y, y + h - 1), line_specs[0][1], line_specs[0][2])
                else:
                    for j, wline in enumerate(wrapped):
                        if y + j > max_y:
                            break
                        plain = wline.plain
                        for marker, action, arg in line_specs:
                            if not marker:
                                continue
                            start = 0
                            while True:
                                idx = plain.find(marker, start)
                                if idx < 0:
                                    break
                                pre = cell_len(plain[:idx])
                                mw = cell_len(marker)
                                if mw > 0:
                                    self._add_click(content_x + pre, y + j, content_x + pre + mw - 1, y + j, action, arg)
                                start = idx + max(1, len(marker))
            y += h
            if y > max_y:
                break

    def _config_panel(self, width: int, height: int, mode: str) -> Panel:
        p = self.current_profile()
        if not p:
            return Panel(Text("—", style="dim"), title="MODEL CONFIG", border_style="grey37", padding=(0, 1))
        cfg = self.configs.get(p["name"], {})
        inner_w = max(10, width - 4)
        inner_h = max(1, height - 2)
        body = _clip_text(self.console, self._config_text(mode, p, cfg), inner_w, inner_h)
        rect = self._rects.get("config")
        if rect is not None:
            self._register_config_clicks(mode, p, cfg, rect, inner_w)
        return Panel(body, title="MODEL CONFIG", border_style="grey37", padding=(0, 1))

    # ----- resources -----
    def _resources_data(self) -> dict:
        sysinfo = self.status.get("system") or {}
        gpus = list(sysinfo.get("gpu") or [])
        ram_total = float(sysinfo.get("ram_total_gb") or 0)
        ram_used = float(sysinfo.get("ram_used_gb") or 0)
        ram_pct = float(sysinfo.get("ram_pct") or 0)
        return {
            "ram_total": ram_total, "ram_used": ram_used, "ram_pct": ram_pct,
            "gpus": gpus,
            "rss": sysinfo.get("server_rss_mb"),
            "cpu": float(sysinfo.get("cpu_pct") or 0),
        }

    def _resources_row_count(self, compact: bool) -> int:
        gpus = self._resources_data()["gpus"]
        if compact:
            return 3
        return 3 + min(3, len(gpus))

    def _resources_lines(self, inner_w: int, compact: bool) -> list[Text]:
        d = self._resources_data()
        gpus = d["gpus"]
        label_w = 7
        detail_min = 17
        bar_w = max(6, min(22, inner_w - label_w - 1 - detail_min))
        detail_w = max(8, inner_w - label_w - 1 - bar_w)
        lines: list[Text] = []

        def row(label: str, bar: Text, detail: str, detail_style: str = "white") -> Text:
            line = Text(no_wrap=True)
            line.append(label.ljust(label_w), style="bold #98A4B8")
            line.append_text(bar)
            line.append(" ")
            det = Text(detail, style=detail_style, no_wrap=True)
            if cell_len(det.plain) > detail_w:
                det.truncate(detail_w, overflow="ellipsis")
            line.append_text(det)
            return _fit_line(line, inner_w)

        lines.append(row(
            "RAM", _bar(d["ram_pct"], bar_w),
            f"{d['ram_used']:.1f}/{d['ram_total']:.1f} GB  {d['ram_pct']:.0f}%",
        ))
        if gpus:
            g = gpus[0]
            used = float(g.get("used_mib") or 0)
            total = float(g.get("total_mib") or 0)
            pct = used / total * 100.0 if total else 0.0
            lines.append(row(
                "VRAM", _bar(pct, bar_w),
                f"{used/1024:.2f}/{total/1024:.2f} GB  {pct:.0f}%",
            ))
            if compact:
                rss = d["rss"]
                rss_txt = f"RSS {float(rss):.0f}MB" if rss else "RSS —"
                detail = (
                    f"{float(g.get('util_pct') or 0):.0f}% {float(g.get('temp_c') or 0):.0f}°C · "
                    f"{rss_txt} · CPU {d['cpu']:.0f}%"
                )
                line = Text(no_wrap=True)
                line.append(f"GPU{g.get('index', '0')}"[:label_w].ljust(label_w), style="bold #98A4B8")
                det = Text(detail, style="white", no_wrap=True)
                avail = inner_w - label_w
                if cell_len(det.plain) > avail:
                    det.truncate(avail, overflow="ellipsis")
                line.append_text(det)
                lines.append(_fit_line(line, inner_w))
            else:
                for i, g2 in enumerate(gpus[:3]):
                    util = float(g2.get("util_pct") or 0)
                    lbl = f"GPU{g2.get('index', i)}"[:label_w].ljust(label_w)
                    det = f"{util:.0f}% · {float(g2.get('temp_c') or 0):.0f}°C · {g2.get('name', '')}".rstrip(" ·")
                    det_text = Text(det, style="white", no_wrap=True)
                    if cell_len(det_text.plain) > detail_w:
                        det_text.truncate(detail_w, overflow="ellipsis")
                    line = Text(no_wrap=True)
                    line.append(lbl, style="bold #98A4B8")
                    line.append_text(_bar(util, bar_w, kind="util"))
                    line.append(" ")
                    line.append_text(det_text)
                    lines.append(_fit_line(line, inner_w))
                rss = d["rss"]
                rss_txt = f"RSS {float(rss):.0f} MB" if rss else "RSS —"
                line = Text(no_wrap=True)
                line.append("SERVER".ljust(label_w), style="bold #98A4B8")
                det = Text(f"{rss_txt} · CPU {d['cpu']:.0f}%", style="white", no_wrap=True)
                avail = inner_w - label_w
                if cell_len(det.plain) > avail:
                    det.truncate(avail, overflow="ellipsis")
                line.append_text(det)
                lines.append(_fit_line(line, inner_w))
        else:
            lines.append(row("VRAM", _bar(0, bar_w), "—", "dim"))
            rss = d["rss"]
            rss_txt = f"RSS {float(rss):.0f} MB" if rss else "RSS —"
            line = Text(no_wrap=True)
            line.append(("GPU" if compact else "SERVER").ljust(label_w), style="bold #98A4B8")
            line.append_text(Text(f"{rss_txt} · CPU {d['cpu']:.0f}%", style="white"))
            lines.append(_fit_line(line, inner_w))
        return lines

    def _resources_panel(self, width: int, height: int, compact: bool) -> Panel:
        inner_w = max(10, width - 4)
        inner_h = max(1, height - 2)
        lines = self._resources_lines(inner_w, compact)[:inner_h]
        return Panel(Text("\n").join(lines), title="RESOURCES", border_style="grey37", padding=(0, 1))

    # ----- system prompt / editor -----
    def _editor_title(self, width: int) -> str:
        lines = self._editor_lines()
        line_idx, _col = self._cursor_line(lines)
        full = f"SYSTEM PROMPT 編集中 ({line_idx + 1}/{len(lines)}行) — Ctrl+S 保存 / Esc キャンセル"
        if cell_len(full) <= width - 4:
            return full
        mid = f"SYSTEM PROMPT 編集中 {line_idx + 1}/{len(lines)}行 [Ctrl+S保存 / Esc取消]"
        if cell_len(mid) <= width - 4:
            return mid
        return "SYSTEM PROMPT 編集中"

    def _editor_body(self, inner_w: int, inner_h: int) -> Text:
        self._editor_inner_w = max(8, inner_w)
        self._editor_inner_h = max(1, inner_h)
        self._clamp_cursor()
        lines = _wrap_buffer(self.prompt_buffer, self._editor_inner_w)
        cursor_line, cursor_col = self._cursor_line(lines)
        scroll = max(0, int(getattr(self, "_editor_scroll", 0) or 0))
        if not getattr(self, "_editor_scroll_override", False):
            if cursor_line < scroll:
                scroll = cursor_line
            if cursor_line >= scroll + self._editor_inner_h:
                scroll = cursor_line - self._editor_inner_h + 1
        scroll = max(0, min(scroll, max(0, len(lines) - self._editor_inner_h)))
        self._editor_scroll = scroll
        visible = lines[scroll:scroll + self._editor_inner_h]
        out = Text()
        for i, (raw, _start, _end) in enumerate(visible):
            line_no = scroll + i
            if i:
                out.append("\n")
            if line_no != cursor_line:
                out.append(raw, style="bold white")
                continue
            col = max(0, min(cursor_col, len(raw)))
            before, rest = raw[:col], raw[col:]
            out.append(before, style="bold white")
            if rest:
                out.append(rest[0], style="bold white on #BCA9FF")
                out.append(rest[1:], style="bold white")
            else:
                out.append("▌", style="bold #BCA9FF")
        return out

    def _system_panel(self, width: int, height: int) -> Panel:
        inner_w = max(10, width - 4)
        inner_h = max(1, height - 2)
        self._system_inner_w = inner_w
        self._system_inner_h = inner_h
        rect = self._rects.get("system")
        if rect is not None:
            # Click anywhere on the prompt body: enter edit / move the cursor.
            self._add_click(rect[0] + 2, rect[1] + 1, rect[0] + rect[2] - 3,
                            rect[1] + rect[3] - 2, "prompt_click")
        if self.editing_prompt:
            body = self._editor_body(inner_w, inner_h)
            title = self._editor_title(width)
            return Panel(body, title=title, border_style="magenta", padding=(0, 1))
        prompt = str(self.settings.get("system_prompt", ""))
        scroll_info = ""
        if prompt:
            plines = _wrap_buffer(prompt, inner_w)
            total = len(plines)
            max_scroll = max(0, total - inner_h)
            self.prompt_scroll = max(0, min(int(self.prompt_scroll or 0), max_scroll))
            visible = plines[self.prompt_scroll:self.prompt_scroll + inner_h]
            body = Text("\n").join(Text(raw, style="white") for raw, _s, _e in visible)
            if total > inner_h:
                end_line = self.prompt_scroll + len(visible)
                scroll_info = f" [{self.prompt_scroll + 1}-{end_line}/{total}行]"
        else:
            body = Text("(空 — APIには注入されません)", style="dim")
        full_title = "SYSTEM PROMPT  [p: 編集] — /v1/chat/completions に自動注入"
        mid_title = "SYSTEM PROMPT  [p: 編集] — APIに自動注入"
        title = "SYSTEM PROMPT [p]"
        for base in (full_title, mid_title, "SYSTEM PROMPT [p]"):
            if cell_len(base + scroll_info) <= width - 4:
                title = base + scroll_info
                break
        return Panel(body, title=title, border_style="grey37", padding=(0, 1))

    # ----- footer -----
    def _footer_inner_width(self, width: int, compact_border: bool) -> int:
        return max(10, width - (2 if compact_border else 4))

    def _choose_key_hints(self, inner_w: int) -> Text:
        for hint in (KEY_HINTS_FULL, KEY_HINTS_COMPACT):
            txt = Text(hint, style="dim")
            if len(_wrap_lines(self.console, txt, inner_w)) <= 1:
                return txt
        return Text(KEY_HINTS_COMPACT, style="dim")

    def _screen_key_hints(self) -> str | None:
        if self.modal is not None:
            return KEY_HINTS_MODAL_CONFIRM if self.modal.get("kind") == "confirm" else KEY_HINTS_MODAL_INPUT
        if self.editing_prompt:
            return KEY_HINTS_EDIT
        if self.view == "models":
            return KEY_HINTS_MODELS
        if self.view == "settings":
            return KEY_HINTS_SETTINGS
        if self.view == "api":
            return KEY_HINTS_API
        if self.view == "tuning":
            return KEY_HINTS_TUNING
        if self.view == "tuning_edit":
            return KEY_HINTS_TUNING_EDIT
        return None

    def _footer_parts(self, width: int, compact_border: bool) -> tuple[Text, Text, int]:
        inner_w = self._footer_inner_width(width, compact_border)
        kind_style = {"ok": "bold green", "error": "bold red", "info": "cyan"}.get(self.notice_kind, "cyan")
        notice_txt = Text(" " if not self.notice else self.notice, style=kind_style)
        hint = self._screen_key_hints()
        if hint is not None:
            keys = Text(hint, style="dim")
        else:
            keys = self._choose_key_hints(inner_w)
        notice_clipped = _clip_text(self.console, notice_txt, inner_w, 2)
        keys_clipped = _clip_text(self.console, keys, inner_w, 2)
        height = len(_wrap_lines(self.console, notice_clipped, inner_w)) + len(_wrap_lines(self.console, keys_clipped, inner_w))
        if not compact_border:
            height += 2
        return notice_clipped, keys_clipped, height

    def _footer_panel(self, width: int, compact_border: bool, notice_txt: Text, keys_txt: Text) -> Panel | Padding:
        content = Group(notice_txt, keys_txt)
        if compact_border:
            return Padding(content, (0, 1))
        return Panel(content, border_style="grey37", padding=(0, 1))

    def _register_footer_clicks(self, rect: tuple[int, int, int, int], compact: bool,
                                notice_txt: Text, keys_txt: Text, inner_w: int) -> None:
        if compact:
            content_x = rect[0] + 1
            content_y = rect[1]
        else:
            content_x = rect[0] + 2
            content_y = rect[1] + 1
        notice_lines = _wrap_lines(self.console, notice_txt, inner_w)
        key_lines = _wrap_lines(self.console, keys_txt, inner_w)[:2]
        keys_y = content_y + len(notice_lines)
        if self.modal is not None:
            tokens = SCREEN_KEY_TOKENS["modal"]
        elif self.editing_prompt:
            tokens = EDIT_KEY_TOKENS
        elif self.view in SCREEN_KEY_TOKENS:
            tokens = SCREEN_KEY_TOKENS[self.view]
        else:
            tokens = NORMAL_KEY_TOKENS
        for i, line in enumerate(key_lines):
            plain = line.plain
            for token, action in tokens:
                start = 0
                while True:
                    idx = plain.find(token, start)
                    if idx < 0:
                        break
                    pre = cell_len(plain[:idx])
                    tw = cell_len(token)
                    if tw > 0:
                        self._add_click(content_x + pre, keys_y + i,
                                        content_x + pre + tw - 1, keys_y + i, action)
                    start = idx + max(1, len(token))

    # ----- allocation -----
    def _allocate_right(self, body_h: int, inner_w: int, editing: bool) -> dict:
        p = self.current_profile()
        cfg = self.configs.get(p["name"], {}) if p else {}
        counts = {}
        for mode in CONFIG_MODES:
            if p:
                counts[mode] = self._config_line_count(mode, p, cfg, inner_w)
            else:
                counts[mode] = 1
        compact_res_sz = self._resources_row_count(True) + 2
        full_res_sz = self._resources_row_count(False) + 2
        min_sys = 4
        if editing:
            res_compact = True
            res_sz = compact_res_sz
            chosen = "minimal"
            for mode in CONFIG_MODES:
                if counts[mode] + 2 <= 5:
                    chosen = mode
            cfg_sz = min(5, counts[chosen] + 2)
            if res_sz + cfg_sz + 4 > body_h:
                cfg_sz = max(4, body_h - res_sz - 4)
                chosen = "minimal"
            sys_sz = max(4, body_h - res_sz - cfg_sz)
            # Ensure exact fit if body_h was tiny
            if res_sz + cfg_sz + sys_sz != body_h:
                sys_sz = max(1, body_h - res_sz - cfg_sz)
            return {
                "res_sz": res_sz, "res_compact": res_compact,
                "cfg_sz": cfg_sz, "cfg_mode": chosen, "sys_sz": sys_sz,
            }
        use_full_res = (
            body_h >= 20
            and full_res_sz + 8 + 5 <= body_h
        )
        res_compact = not use_full_res
        res_sz = full_res_sz if use_full_res else compact_res_sz
        min_sys = 5 if body_h >= 18 else 4
        max_cfg = body_h - res_sz - min_sys
        chosen = None
        for mode in CONFIG_MODES:
            if counts[mode] + 2 <= max_cfg:
                chosen = mode
        if chosen is None:
            chosen = "minimal"
            cfg_sz = max(4, min(max_cfg, counts["minimal"] + 2))
        else:
            cfg_sz = counts[chosen] + 2
        if cfg_sz > max_cfg:
            cfg_sz = max(4, max_cfg)
        sys_sz = body_h - res_sz - cfg_sz
        if sys_sz < 4:
            sys_sz = 4
            cfg_sz = max(4, body_h - res_sz - sys_sz)
        return {
            "res_sz": res_sz, "res_compact": res_compact,
            "cfg_sz": cfg_sz, "cfg_mode": chosen, "sys_sz": sys_sz,
        }

    # ---------- rendering ----------
    def _too_small_panel(self, w: int, h: int) -> Panel:
        msg = Text()
        msg.append("端末サイズが小さすぎます\n\n", style="bold yellow")
        msg.append(f"現在: {w}x{h}  /  最小: {MIN_WIDTH}x{MIN_HEIGHT}\n", style="white")
        msg.append("端末ウィンドウを広げると自動で再描画されます。\n", style="dim")
        msg.append("終了: q または Ctrl+C", style="dim")
        return Panel(msg, title="HIKARI-K TUI", border_style="yellow", padding=(1, 2))

    def _build_modal_panel(self, w: int, h: int, m: dict) -> tuple[Panel, int, int, int, int]:
        kind = str(m.get("kind") or "input")
        box_w = max(50, min(w - 8, 76))
        inner_w = max(20, box_w - 6)
        lines: list[Text] = []
        button_tokens: list[tuple[str, str]] = []
        if kind == "confirm":
            for raw in str(m.get("message") or "").splitlines() or [""]:
                for chunk, _s, _e in _wrap_buffer(raw, inner_w):
                    lines.append(Text(chunk, style="white"))
            lines.append(Text(""))
            lines.append(Text("[ はい (Enter / y) ]    [ いいえ (Esc / n) ]", style="bold white"))
            button_tokens = [("はい", "modal_yes"), ("いいえ", "modal_no")]
            title = str(m.get("title") or "確認")
            border_style = "yellow"
        else:
            lines.append(_fit_line(Text(str(m.get("hint") or ""), style="dim"), inner_w))
            buf = str(m.get("buffer", ""))
            cur = max(0, min(int(m.get("cursor", len(buf))), len(buf)))
            wrapped = _wrap_buffer(buf, inner_w)
            cur_line = 0
            col = 0
            for idx, (raw, start, end) in enumerate(wrapped):
                if start <= cur <= end:
                    cur_line = idx
                    col = cur - start
                    break
            max_vis = 4
            scroll = max(0, min(cur_line - max_vis + 1, max(0, len(wrapped) - max_vis)))
            if cur_line < scroll:
                scroll = cur_line
            vis = wrapped[scroll:scroll + max_vis]
            for i, (raw, _start, _end) in enumerate(vis):
                line_no = scroll + i
                if line_no == cur_line:
                    col = max(0, min(col, len(raw)))
                    before, rest = raw[:col], raw[col:]
                    t = Text(); t.append(before, style="bold white")
                    if rest:
                        t.append(rest[0], style="bold white on #BCA9FF")
                        t.append(rest[1:], style="bold white")
                    else:
                        t.append("▌", style="bold #BCA9FF")
                    lines.append(t)
                else:
                    lines.append(Text(raw, style="bold white"))
            lines.append(Text(""))
            err = str(m.get("error") or "")
            if err:
                lines.append(Text("エラー: " + err, style="bold red"))
            else:
                lines.append(Text(" "))
            lines.append(Text("[ 確定 (Enter) ]    [ キャンセル (Esc) ]", style="bold white"))
            button_tokens = [("確定", "modal_submit"), ("キャンセル", "modal_cancel")]
            title = str(m.get("title") or "入力")
            border_style = "magenta"
        box_h = len(lines) + 4  # border 2 + vertical padding 2
        if box_h > h - 2:
            keep = max(1, h - 6)
            lines = lines[:keep]
            box_h = len(lines) + 4
        body = Text("\n").join(lines)
        panel = Panel(body, title=title, border_style=border_style, padding=(1, 2),
                      width=box_w, height=box_h, expand=False)
        x = max(0, (w - box_w) // 2)
        y = max(0, (h - box_h) // 2)
        content_x = x + 3
        content_y = y + 2
        for i, line in enumerate(lines):
            plain = line.plain
            for token, action in button_tokens:
                idx = plain.find(token)
                if idx >= 0:
                    pre = cell_len(plain[:idx])
                    tw = cell_len(token)
                    self._add_click(content_x + pre, content_y + i,
                                    content_x + pre + tw - 1, content_y + i, action)
        return panel, x, y, box_w, box_h

    # ----- tuning view -----
    @staticmethod
    def _tuning_source_label(src: str) -> str:
        return {
            "manual": "手動プロファイル",
            "auto": "自動プロファイル",
            "baseline": "基準値（ポータブル既定）",
        }.get(str(src or ""), str(src or "不明"))

    @staticmethod
    def _tuning_metric_lines(metrics: Any, style: str = "white") -> list[Text]:
        if not isinstance(metrics, dict):
            return []
        lines: list[Text] = []
        parts: list[str] = []
        avg = metrics.get("decode_tok_s_avg")
        if isinstance(avg, (int, float)) and not isinstance(avg, bool):
            parts.append(f"decode平均 {float(avg):.2f} tok/s")
        mn = metrics.get("decode_tok_s_min")
        if isinstance(mn, (int, float)) and not isinstance(mn, bool):
            parts.append(f"最小 {float(mn):.2f}")
        mx = metrics.get("decode_tok_s_max")
        if isinstance(mx, (int, float)) and not isinstance(mx, bool):
            parts.append(f"最大 {float(mx):.2f}")
        pf = metrics.get("prefill_tok_s_avg")
        if isinstance(pf, (int, float)) and not isinstance(pf, bool):
            parts.append(f"prefill {float(pf):.2f} tok/s")
        load = metrics.get("load_s")
        if isinstance(load, (int, float)) and not isinstance(load, bool):
            parts.append(f"ロード {float(load):.2f}s")
        ram = metrics.get("ram_peak_mb")
        if isinstance(ram, (int, float)) and not isinstance(ram, bool):
            parts.append(f"RAM頂点 {float(ram):.0f} MB")
        vram = metrics.get("vram_peak_mib")
        if isinstance(vram, list) and vram:
            gtxt: list[str] = []
            for g in vram:
                if not isinstance(g, dict):
                    continue
                used = g.get("used_mib")
                if isinstance(used, (int, float)):
                    gtxt.append(f"GPU{g.get('index', '?')} {int(used)}MiB")
            if gtxt:
                parts.append("VRAM頂点 " + "/".join(gtxt))
        passes = metrics.get("passes")
        if isinstance(passes, int) and not isinstance(passes, bool):
            parts.append(f"{passes}パス")
        if parts:
            lines.append(Text("  指標: " + " · ".join(parts), style=style))
        extra: list[str] = []
        if isinstance(metrics.get("source"), str) and metrics["source"]:
            extra.append("source=" + metrics["source"])
        if isinstance(metrics.get("measured_at"), str) and metrics["measured_at"]:
            extra.append("計測 " + metrics["measured_at"])
        if extra:
            lines.append(Text("  " + " · ".join(extra), style="dim"))
        return lines

    def _tuning_job_lines(self, lines: list[Text], job: dict, running: bool) -> None:
        state = str(job.get("state") or "unknown")
        mode = str(job.get("mode") or "")
        stage = str(job.get("stage") or "")
        head = f"  状態: {state}"
        if mode:
            head += f" · mode={mode}"
        if stage:
            head += f" · stage={stage}"
        if job.get("id"):
            head += f" · id={job.get('id')}"
        head_style = "bold yellow" if running else ("bold green" if state == "done" else "white")
        lines.append(Text(head, style=head_style))
        jtitle = str(job.get("title") or "")
        if jtitle:
            lines.append(Text("  対象: " + jtitle, style="white"))
        jkey = str(job.get("key") or "")
        if jkey:
            lines.append(Text("  キー: " + jkey, style="dim"))
        if job.get("message"):
            lines.append(Text("  メッセージ: " + str(job["message"]), style="white"))
        cur = job.get("current") if isinstance(job.get("current"), dict) else None
        if cur:
            bits = [str(cur.get(k)) for k in ("label", "detail") if cur.get(k)]
            if cur.get("index") is not None:
                bits.append(f"#{cur.get('index')}")
            if bits:
                lines.append(Text("  現在: " + " — ".join(bits), style="yellow"))
        ts = job.get("total_screen")
        cs = job.get("completed_screen")
        tf = job.get("total_finalists")
        cf = job.get("completed_finalists")
        prog: list[str] = []
        if isinstance(ts, int) and not isinstance(ts, bool) and ts > 0:
            prog.append(f"スクリーニング {int(cs or 0)}/{ts}")
        if isinstance(tf, int) and not isinstance(tf, bool) and tf > 0:
            prog.append(f"ファイナリスト {int(cf or 0)}/{tf}")
        if prog:
            lines.append(Text("  進捗: " + " · ".join(prog), style="white"))
        cands = job.get("candidates")
        if running and isinstance(cands, list) and cands:
            lines.append(Text(f"  完了候補: {len(cands)} 件", style="dim"))
        best = job.get("best_metrics")
        if not isinstance(best, dict):
            best_obj = job.get("best")
            best = best_obj.get("metrics") if isinstance(best_obj, dict) else None
        if isinstance(best, dict) and best:
            lines.append(Text("  最良:", style="bold green"))
            lines.extend(self._tuning_metric_lines(best))
            best_cfg = job.get("best_config")
            if not isinstance(best_cfg, dict) and isinstance(job.get("best"), dict):
                best_cfg = job["best"].get("config")
            if isinstance(best_cfg, dict):
                try:
                    cfg_txt = json.dumps(best_cfg, ensure_ascii=False, sort_keys=True)
                except Exception:  # noqa: BLE001
                    cfg_txt = str(best_cfg)
                lines.append(Text("  最良設定: " + cfg_txt, style="white"))
        if "saved" in job:
            lines.append(Text(
                "  自動プロファイル保存: " + ("はい" if job.get("saved") else "いいえ"),
                style="white",
            ))
        if job.get("error"):
            lines.append(Text("  エラー: " + str(job["error"]), style="bold red"))
        if job.get("log_dir"):
            lines.append(Text("  ログ: " + str(job["log_dir"]), style="dim"))
        for w in job.get("warnings") or []:
            lines.append(Text("  警告: " + str(w), style="yellow"))

    def _tuning_detail_raw_lines(self) -> list[Text]:
        lines: list[Text] = []
        target = self._current_tuning_target()
        if not target:
            lines.append(Text("チューニング対象がありません。", style="dim"))
            return lines
        entry = self._tuning_entry(target) or {}
        title = str(target.get("title") or target.get("key") or "")
        lines.append(Text("対象: " + title, style="bold white"))
        lines.append(Text("キー: " + str(target.get("key") or ""), style="cyan"))
        if target.get("explicit"):
            lines.append(Text("スコープ外の現在モデル設定です（明示選択）", style="yellow"))
        src = str(entry.get("active_source") or "baseline")
        src_style = {"manual": "bold magenta", "auto": "bold cyan"}.get(src, "white")
        lines.append(Text("適用: " + self._tuning_source_label(src), style=src_style))
        if entry.get("resolve_error"):
            lines.append(Text("解決エラー: " + str(entry.get("resolve_error")), style="bold red"))
        if not entry:
            lines.append(Text("この対象のプロファイル情報はまだありません（r で更新）", style="dim"))
        hw = self.tuning.get("hardware") if isinstance(self.tuning, dict) else None
        hw = hw if isinstance(hw, dict) else {}
        hw_fp = str(hw.get("fingerprint") or "")
        if hw:
            bits: list[str] = []
            cpu = str(hw.get("cpu") or "")
            if cpu:
                bits.append(cpu)
            threads = hw.get("cpu_threads")
            if isinstance(threads, int) and threads:
                bits.append(f"{threads}スレッド")
            ram = hw.get("ram_total_gb")
            if isinstance(ram, (int, float)) and ram:
                bits.append(f"RAM {float(ram):.1f}GB")
            if bits:
                lines.append(Text("ハードウェア: " + " / ".join(bits), style="dim"))
            gtxt: list[str] = []
            for g in hw.get("gpus") or []:
                if not isinstance(g, dict):
                    continue
                nm = str(g.get("name") or f"GPU{g.get('index', '?')}")
                mib = g.get("vram_total_mib")
                if isinstance(mib, (int, float)):
                    gtxt.append(f"{nm} {int(mib)}MiB")
                else:
                    gtxt.append(nm)
            if gtxt:
                lines.append(Text("GPU: " + " · ".join(gtxt), style="dim"))
            if hw_fp:
                lines.append(Text("HW指紋: " + hw_fp, style="dim"))
        if isinstance(self.tuning, dict):
            store_path = str(self.tuning.get("path") or "tuning.json")
            exists = bool(self.tuning.get("exists"))
            logs_dir = str(self.tuning.get("logs_dir") or "")
        else:
            store_path, exists, logs_dir = "tuning.json", False, ""
        lines.append(Text("ストア: " + store_path + ("" if exists else "（未作成）"), style="dim"))
        if logs_dir:
            lines.append(Text("ログ: " + logs_dir, style="dim"))

        def add_json(label: str, cfg: Any, style: str = "white") -> None:
            if not isinstance(cfg, dict):
                return
            if label:
                lines.append(Text(label, style="dim"))
            try:
                raw = json.dumps(cfg, ensure_ascii=False, indent=2)
            except Exception:  # noqa: BLE001
                raw = str(cfg)
            for jl in raw.splitlines():
                lines.append(Text("  " + jl, style=style))

        lines.append(Text(""))
        lines.append(Text("■ 手動プロファイル", style="bold magenta"))
        manual = entry.get("manual") if isinstance(entry.get("manual"), dict) else None
        if manual:
            meta: list[str] = []
            if manual.get("updated_at"):
                meta.append("更新 " + str(manual["updated_at"]))
            mfp = str(manual.get("hardware_fingerprint") or "")
            if mfp:
                meta.append("HW一致" if (not hw_fp or mfp == hw_fp) else "別HW（警告付きで適用）")
            lines.append(Text(
                "  状態: あり" + (" — " + " · ".join(meta) if meta else ""),
                style="white",
            ))
            lines.extend(self._tuning_metric_lines(manual.get("metrics")))
            add_json("  設定:", manual.get("config"))
            errs = entry.get("manual_errors") or []
            if errs:
                lines.append(Text(
                    "  検証エラー: " + "; ".join(str(e) for e in errs),
                    style="bold red",
                ))
        else:
            lines.append(Text("  状態: なし", style="dim"))

        lines.append(Text(""))
        lines.append(Text("■ 自動プロファイル", style="bold cyan"))
        auto = entry.get("auto") if isinstance(entry.get("auto"), dict) else None
        if auto:
            ok = bool(entry.get("auto_ok"))
            meta = []
            if auto.get("mode"):
                meta.append(f"mode={auto['mode']}")
            if auto.get("measured_at"):
                meta.append("計測 " + str(auto["measured_at"]))
            afp = str(auto.get("hardware_fingerprint") or "")
            if afp and hw_fp:
                meta.append("HW一致" if afp == hw_fp else "HW不一致")
            aart = str(auto.get("artifact_fingerprint") or "")
            cart = str(entry.get("artifact_fingerprint") or "")
            if aart and cart:
                meta.append("成果物一致" if aart == cart else "成果物不一致")
            state_txt = "あり" + ("（適用可能）" if ok else "（適用外）")
            lines.append(Text(
                "  状態: " + state_txt + (" — " + " · ".join(meta) if meta else ""),
                style="white" if ok else "yellow",
            ))
            lines.extend(self._tuning_metric_lines(auto.get("metrics")))
            add_json("  設定:", auto.get("config"))
        else:
            lines.append(Text("  状態: なし", style="dim"))

        lines.append(Text(""))
        lines.append(Text("■ 適用設定（基準 + プロファイル）", style="bold #BCA9FF"))
        cfg = entry.get("config")
        if isinstance(cfg, dict):
            add_json("", cfg)
        else:
            lines.append(Text("  取得中…", style="dim"))
        if src != "baseline" and isinstance(entry.get("baseline"), dict):
            add_json("  基準設定（ポータブル既定）:", entry.get("baseline"), style="dim")

        lines.append(Text(""))
        lines.append(Text("■ 自動チューニングジョブ", style="bold cyan"))
        st = self.tuning_status if isinstance(self.tuning_status, dict) and self.tuning_status else {}
        if not st and isinstance(self.tuning, dict) and isinstance(self.tuning.get("status"), dict):
            st = self.tuning["status"]
        job = st.get("job") if isinstance(st.get("job"), dict) else None
        running = bool(st.get("running")) or bool(
            isinstance(job, dict) and job.get("state") == "running"
        )
        if isinstance(job, dict):
            self._tuning_job_lines(lines, job, running)
        else:
            lines.append(Text("  ジョブなし", style="dim"))
        last_run = self.tuning.get("last_run") if isinstance(self.tuning, dict) else None
        if isinstance(last_run, dict):
            same_job = isinstance(job, dict) and str(last_run.get("id") or "") == str(job.get("id") or "")
            if not same_job:
                lines.append(Text(""))
                lines.append(Text("■ 前回の実行", style="bold cyan"))
                self._tuning_job_lines(lines, last_run, False)

        warnings: list[str] = []
        seen: set[str] = set()
        sources: list[Any] = [
            entry.get("warnings"),
            entry.get("manual_errors"),
            self.tuning.get("store_warnings") if isinstance(self.tuning, dict) else None,
        ]
        for src_list in sources:
            for item in src_list or []:
                text_w = str(item)
                if text_w and text_w not in seen:
                    seen.add(text_w)
                    warnings.append(text_w)
        if warnings:
            lines.append(Text(""))
            lines.append(Text("■ 警告", style="bold yellow"))
            for w in warnings:
                lines.append(Text("  - " + w, style="yellow"))
        return lines

    def _tuning_detail_lines(self, inner_w: int | None = None) -> list[Text]:
        width = max(16, int(inner_w or 64))
        out: list[Text] = []
        for line in self._tuning_detail_raw_lines():
            out.extend(_wrap_lines(self.console, line, width))
        return out

    def _tuning_target_row_lines(self, target: dict, entry: dict, selected: bool,
                                 inner_w: int) -> tuple[Text, Text]:
        bg = "on #252D42" if selected else ""
        title = str(target.get("title") or target.get("key") or "")
        badges = self._tuning_badges(target, entry)
        badge_txt = "".join(b[0] for b in badges)
        marker = "▶ " if selected else "  "
        avail = max(4, inner_w - cell_len(marker) - cell_len(badge_txt) - 1)
        row1 = Text(no_wrap=True, style=bg)
        row1.append(marker, style="bold #BCA9FF" if selected else "dim")
        row1.append_text(_fit_line(Text(title, style="bold white"), avail))
        row1.append(" ")
        for text_b, style_b in badges:
            row1.append(text_b, style=style_b)
        row1 = _fit_line(row1, inner_w)

        src = str(entry.get("active_source") or "baseline")
        src_label = {"manual": "手動", "auto": "自動", "baseline": "基準"}.get(src, src)
        pieces = [f"適用: {src_label}"]
        metric = self._fmt_tuning_metrics(entry.get("metrics"))
        if metric:
            pieces.append(metric)
        eff = entry.get("config") if isinstance(entry.get("config"), dict) else None
        if eff:
            kv: list[str] = []
            for k in ("cache_mib", "batch", "ubatch", "threads"):
                if k in eff:
                    kv.append(f"{k}={eff[k]}")
            if kv:
                pieces.append(" ".join(kv))
        info = " · ".join(pieces)
        warn = bool(entry.get("manual_errors") or entry.get("resolve_error"))
        row2 = Text(no_wrap=True, style=bg)
        row2.append("   ")
        if warn:
            info += " ⚠"
        row2.append_text(_fit_line(
            Text(info, style="yellow" if warn else ("white" if selected else "dim")),
            max(1, inner_w - 3),
        ))
        row2 = _fit_line(row2, inner_w)
        return row1, row2

    def _render_tuning_screen(self, w: int, h: int) -> Layout | Panel:
        header_h = 5
        compact_footer = h < 30
        notice_txt, keys_txt, footer_h = self._footer_parts(w, compact_footer)
        body_h = h - header_h - footer_h
        if body_h < 8:
            return self._too_small_panel(w, h)
        footer_rect = (0, header_h + body_h, w, footer_h)
        left_w = max(34, int(w * 0.42))
        left_w = min(left_w, max(28, w - 34))
        right_w = w - left_w
        self._rects = {
            "header": (0, 0, w, header_h),
            "tuning_left": (0, header_h, left_w, body_h),
            "tuning_right": (left_w, header_h, right_w, body_h),
            "footer": footer_rect,
        }
        targets = self._tuning_targets()
        if targets:
            try:
                idx = int(self.tuning_index or 0)
            except (TypeError, ValueError):
                idx = 0
            self.tuning_index = max(0, min(idx, len(targets) - 1))
        else:
            self.tuning_index = 0
        left_inner_w = max(10, left_w - 4)
        left_inner_h = max(1, body_h - 2)
        left_lines: list[Text] = []
        click_rows: list[tuple[int, int, int]] = []
        if not targets:
            left_lines.append(Text("チューニング対象がありません", style="dim"))
        else:
            per = max(1, left_inner_h // 2)
            total_t = len(targets)
            start = max(0, min(self.tuning_index - per // 2, total_t - per)) if total_t > per else 0
            end = min(total_t, start + per)
            while per > 1:
                need = (1 if start > 0 else 0) + per * 2 + (1 if end < total_t else 0)
                if need <= left_inner_h:
                    break
                per -= 1
                start = max(0, min(self.tuning_index - per // 2, total_t - per))
                end = min(total_t, start + per)
            if start > 0:
                left_lines.append(_fit_line(Text(f"… 上に {start} 件", style="dim"), left_inner_w))
            for idx in range(start, end):
                t = targets[idx]
                entry = self._tuning_entry(t) or {}
                row1, row2 = self._tuning_target_row_lines(
                    t, entry, idx == self.tuning_index, left_inner_w,
                )
                first = len(left_lines)
                left_lines.append(row1)
                left_lines.append(row2)
                click_rows.append((idx, first, first + 1))
            if end < total_t:
                left_lines.append(_fit_line(Text(f"… 下に {total_t - end} 件", style="dim"), left_inner_w))
        left_lines = left_lines[:left_inner_h]
        content_y = header_h + 1
        for idx, first, last in click_rows:
            if first >= len(left_lines):
                continue
            last = min(last, len(left_lines) - 1)
            self._add_click(1, content_y + first, left_w - 2, content_y + last,
                            "select_tuning_target", idx)
        left_title = f"TUNING TARGETS ({self.tuning_index + 1}/{max(1, len(targets))})"
        if cell_len(left_title) > left_w - 4:
            left_title = "TUNING TARGETS"
        left_panel = Panel(
            Text("\n").join(left_lines) if left_lines else Text("—", style="dim"),
            title=left_title, border_style="grey37", padding=(0, 1),
        )

        right_inner_w = max(10, right_w - 4)
        right_inner_h = max(1, body_h - 2)
        detail = self._tuning_detail_lines(right_inner_w)
        total = len(detail)
        max_scroll = max(0, total - right_inner_h)
        scroll = max(0, min(int(self.tuning_detail_scroll or 0), max_scroll))
        self.tuning_detail_scroll = scroll
        self._tuning_detail_max_scroll = max_scroll
        self._tuning_detail_page = max(1, right_inner_h - 1)
        visible = detail[scroll:scroll + right_inner_h]
        right_title = "TUNING DETAIL"
        if total > right_inner_h:
            right_title += f" [{scroll + 1}-{scroll + len(visible)}/{total}行]"
        if cell_len(right_title) > right_w - 4:
            right_title = "TUNING DETAIL"
        right_panel = Panel(
            Text("\n").join(visible) if visible else Text("—", style="dim"),
            title=right_title, border_style="grey37", padding=(0, 1),
        )

        layout = Layout()
        layout.split_column(
            Layout(name="header", size=header_h),
            Layout(name="body"),
            Layout(name="footer", size=footer_h),
        )
        layout["body"].split_row(
            Layout(name="targets", size=left_w),
            Layout(name="detail"),
        )
        layout["header"].update(self._header_panel())
        layout["targets"].update(left_panel)
        layout["detail"].update(right_panel)
        layout["footer"].update(self._footer_panel(w, compact_footer, notice_txt, keys_txt))
        self._register_footer_clicks(
            footer_rect, compact_footer, notice_txt, keys_txt,
            self._footer_inner_width(w, compact_footer),
        )
        return layout

    def _tuning_edit_title(self, width: int, line_no: int, total_lines: int) -> str:
        edit = self.tuning_edit_target if isinstance(self.tuning_edit_target, dict) else {}
        ttl = str(edit.get("title") or edit.get("key") or "")
        candidates = [
            f"TUNING JSON 編集中 — {ttl} ({line_no + 1}/{total_lines}行) [Ctrl+S 保存 / Esc キャンセル]",
            f"TUNING JSON ({line_no + 1}/{total_lines}行) [Ctrl+S保存 / Esc取消]",
            "TUNING JSON 編集中",
        ]
        limit = max(10, width - 4)
        for cand in candidates:
            if cell_len(cand) <= limit:
                return cand
        return "TUNING JSON"

    def _tuning_edit_body(self, inner_w: int, inner_h: int) -> Text:
        self._tuning_edit_inner_w = max(8, inner_w)
        self._tuning_edit_inner_h = max(1, inner_h)
        lines = self._tuning_edit_lines()
        cursor_line, cursor_col = self._tuning_edit_cursor_line(lines)
        scroll = max(0, int(self.tuning_edit_scroll or 0))
        if not getattr(self, "tuning_edit_scroll_override", False):
            if cursor_line < scroll:
                scroll = cursor_line
            if cursor_line >= scroll + self._tuning_edit_inner_h:
                scroll = cursor_line - self._tuning_edit_inner_h + 1
        scroll = max(0, min(scroll, max(0, len(lines) - self._tuning_edit_inner_h)))
        self.tuning_edit_scroll = scroll
        visible = lines[scroll:scroll + self._tuning_edit_inner_h]
        out = Text()
        for i, (raw, _start, _end) in enumerate(visible):
            line_no = scroll + i
            if i:
                out.append("\n")
            if line_no != cursor_line:
                out.append(raw, style="bold white")
                continue
            col = max(0, min(cursor_col, len(raw)))
            before, rest = raw[:col], raw[col:]
            out.append(before, style="bold white")
            if rest:
                out.append(rest[0], style="bold white on #BCA9FF")
                out.append(rest[1:], style="bold white")
            else:
                out.append("▌", style="bold #BCA9FF")
        return out

    def _render_tuning_edit_screen(self, w: int, h: int) -> Layout | Panel:
        header_h = 5
        compact_footer = h < 30
        notice_txt, keys_txt, footer_h = self._footer_parts(w, compact_footer)
        body_h = h - header_h - footer_h
        if body_h < 8:
            return self._too_small_panel(w, h)
        footer_rect = (0, header_h + body_h, w, footer_h)
        self._rects = {
            "header": (0, 0, w, header_h),
            "tuning_edit": (0, header_h, w, body_h),
            "footer": footer_rect,
        }
        inner_w = max(10, w - 4)
        inner_h = max(1, body_h - 2)
        body = self._tuning_edit_body(inner_w, inner_h)
        lines = self._tuning_edit_lines()
        line_no, _col = self._tuning_edit_cursor_line(lines)
        title = self._tuning_edit_title(w, line_no, len(lines))
        body_panel = Panel(body, title=title, border_style="magenta", padding=(0, 1))
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=header_h),
            Layout(name="body"),
            Layout(name="footer", size=footer_h),
        )
        layout["header"].update(self._header_panel())
        layout["body"].update(body_panel)
        layout["footer"].update(self._footer_panel(w, compact_footer, notice_txt, keys_txt))
        self._register_footer_clicks(
            footer_rect, compact_footer, notice_txt, keys_txt,
            self._footer_inner_width(w, compact_footer),
        )
        return layout

    def _render_current_view(self, w: int, h: int) -> Any:
        if self.view == "models":
            return self._render_models_screen(w, h)
        if self.view == "settings":
            return self._render_settings_screen(w, h)
        if self.view == "api":
            return self._render_api_screen(w, h)
        if self.view == "tuning":
            return self._render_tuning_screen(w, h)
        if self.view == "tuning_edit":
            return self._render_tuning_edit_screen(w, h)
        return self._render_main()

    def _render_modal(self, w: int, h: int) -> Any:
        m = self.modal or {}
        # Render the underlying screen normally, then overlay a centered popup.
        self.modal = None
        try:
            base = self._render_current_view(w, h)
        finally:
            self.modal = m
        self._clickables = []
        self._rects = {}
        popup, x, y, box_w, box_h = self._build_modal_panel(w, h, m)
        return _OverlayRenderable(base, popup, x, y, box_w, box_h)

    def _render_models_screen(self, w: int, h: int) -> Layout | Panel:
        header_h = 5
        compact_footer = h < 30
        notice_txt, keys_txt, footer_h = self._footer_parts(w, compact_footer)
        body_h = h - header_h - footer_h
        if body_h < 8:
            return self._too_small_panel(w, h)
        footer_rect = (0, header_h + body_h, w, footer_h)
        self._rects = {
            "header": (0, 0, w, header_h),
            "models": (0, header_h, w, body_h),
            "footer": footer_rect,
        }
        inner_w = max(10, w - 4)
        inner_h = max(1, body_h - 2)
        lines: list[Text] = []
        row_map: list[tuple[int, int]] = []
        n = len(self.profiles)
        if not self.profiles:
            lines.append(Text("モデルがありません。a でHugging Face URLを追加、r で更新してください。", style="dim"))
        else:
            rows_budget = max(1, inner_h - 2)
            start, end = 0, n
            if n > rows_budget:
                start, end = 0, min(n, rows_budget)
                for cap in range(rows_budget, 0, -1):
                    s = max(0, min(self.selected - cap // 2, n - cap))
                    e = min(n, s + cap)
                    total = cap + (1 if s > 0 else 0) + (1 if e < n else 0)
                    if total <= rows_budget:
                        start, end = s, e
                        break
            state_w, quant_w, src_w, star_w = 7, 11, 5, 2
            model_w = max(10, inner_w - 2 - star_w - 1 - quant_w - 1 - state_w - 1 - src_w)
            header = Text(no_wrap=True)
            header.append("  ")
            header.append("★".ljust(star_w), style="bold #FFD166")
            header.append("MODEL / ID".ljust(model_w)[:model_w], style="bold #98A4B8")
            header.append(" ")
            header.append("QUANT".ljust(quant_w)[:quant_w], style="bold #98A4B8")
            header.append(" ")
            header.append("STATE".ljust(state_w)[:state_w], style="bold #98A4B8")
            header.append(" ")
            header.append("SRC".ljust(src_w)[:src_w], style="bold #98A4B8")
            lines.append(_fit_line(header, inner_w))
            lines.append(Text("─" * inner_w, style="grey37", no_wrap=True))
            server = self.status.get("server") or {}
            loaded_profile = server.get("profile") or ""
            is_loaded = bool(server.get("running") or server.get("starting"))
            for idx in range(start, end):
                p = self.profiles[idx]
                name = str(p.get("name") or "")
                cfg = self.configs.get(name, {})
                selected = idx == self.selected
                loaded = loaded_profile == name and is_loaded
                if loaded:
                    state = "loading" if server.get("starting") else "loaded"
                    state_style = "yellow" if server.get("starting") else "bold green"
                elif p.get("selected_available", p.get("available")):
                    state = "local"
                    state_style = "green"
                else:
                    state = "missing"
                    state_style = "red"
                quant = str(cfg.get("quant") or p.get("selected_quant") or "—")
                src = "local" if not p.get("in_json") else "json"
                row = Text(style="on #252D42" if selected else "white", no_wrap=True)
                row.append("▶ " if selected else "  ", style="bold #BCA9FF" if selected else "dim")
                row.append("★ " if p.get("favorite") else "  ", style="bold #FFD166")
                mtext = Text(no_wrap=True)
                mtext.append(self._profile_title(p), style="bold white")
                if model_w >= 26:
                    mtext.append(" · ", style="dim")
                    mtext.append(name, style="dim")
                row.append_text(_fit_line(mtext, model_w))
                row.append(" ")
                row.append_text(_fit_line(Text(quant, style="cyan"), quant_w))
                row.append(" ")
                row.append(state.ljust(state_w)[:state_w], style=state_style)
                row.append(" ")
                row.append(src.ljust(src_w)[:src_w], style="dim")
                row_map.append((idx, len(lines)))
                lines.append(_fit_line(row, inner_w))
            if start > 0:
                lines.append(_fit_line(Text(f"… 上に {start} 件", style="dim"), inner_w))
            if end < n:
                lines.append(_fit_line(Text(f"… 下に {n - end} 件", style="dim"), inner_w))
        lines = lines[:inner_h]
        content_y = header_h + 1
        for idx, line_no in row_map:
            if line_no >= len(lines):
                continue
            y = content_y + line_no
            self._add_click(1, y, w - 2, y, "select_model", idx)
        title = f"MODEL MANAGER ({self.selected + 1}/{max(1, n)})  JSON: {self.json_path or 'models.json'}"
        body_panel = Panel(Text("\n").join(lines), title=title, border_style="grey37", padding=(0, 1))
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=header_h),
            Layout(name="body"),
            Layout(name="footer", size=footer_h),
        )
        layout["header"].update(self._header_panel())
        layout["body"].update(body_panel)
        layout["footer"].update(self._footer_panel(w, compact_footer, notice_txt, keys_txt))
        self._register_footer_clicks(
            footer_rect, compact_footer, notice_txt, keys_txt,
            self._footer_inner_width(w, compact_footer),
        )
        return layout

    def _build_settings_rows(self, p: dict) -> list[dict]:
        cfg = self.configs.get(p.get("name", ""), {})
        in_json = bool(p.get("in_json"))
        variants = self._variants(p)
        selected_quant = str(cfg.get("quant") or p.get("selected_quant") or "")
        selected_variant = self._variant(p, selected_quant) or (variants[0] if variants else {})
        selected_available = bool(selected_variant.get("available")) if variants else bool(p.get("available"))
        supports_vision = self._supports_vision(p)
        rows: list[dict] = [
            {"key": "id", "label": "モデルID", "value": p.get("name", ""), "disabled": not in_json,
             "disabled_hint": "ローカル検出モデルはJSONに存在しません"},
            {"key": "name", "label": "表示名", "value": self._profile_title(p), "disabled": not in_json,
             "disabled_hint": "ローカル検出モデルはJSONに存在しません"},
            {"key": "ctx", "label": "コンテキスト長",
             "value": f"{int(cfg.get('ctx') or 0):,} tokens (最大 {self._ctx_max_of(p):,})"},
            {"key": "vision", "label": "画像入力", "supported": supports_vision,
             "value": bool(cfg.get("vision")), "disabled": not supports_vision,
             "disabled_hint": "このモデルは画像入力に非対応です"},
        ]
        if p.get("configurable") == "qwen4":
            rows.append({
                "key": "loop", "label": "loop回数", "value": int(cfg.get("loop") or 3),
                "loops": list(p.get("loops") or []), "current_label": self._loop_label(p, cfg),
            })
        rows.extend([
            {"key": "favorite", "label": "お気に入り", "value": bool(p.get("favorite")),
             "disabled": not in_json, "disabled_hint": "ローカル検出モデルはJSONに存在しません"},
            {"key": "hf_url", "label": "HF URL", "value": p.get("hf_url") or "(未設定)",
             "disabled": not in_json, "disabled_hint": "ローカル検出モデルはJSONに存在しません"},
            {"key": "quant_header", "section": True, "label": "量子化（クリック / Enter で選択）"},
        ])
        if variants:
            for v in variants:
                q = str(v.get("quant", ""))
                rows.append({
                    "key": "quant", "quant": q, "selected": q == selected_quant,
                    "available": bool(v.get("available")),
                    "missing_gb": float(v.get("missing_gb") or 0),
                    "hint": str(v.get("hint") or ""),
                })
        else:
            rows.append({"key": "quant", "quant": "", "selected": False, "disabled": True,
                         "label": "量子化がありません（HFから再取得してください）"})
        if isinstance(self.download, dict) and self.download.get("status") == "downloading":
            rows.append({"key": "dl_info", "section": True,
                         "label": f"DL中: {float(self.download.get('pct') or 0):.1f}%  {self.download.get('current_file') or ''}"})
        rows.extend([
            {"key": "refresh_quant", "label": "Hugging Faceから量子化を再取得", "action": True,
             "disabled": (not in_json) or p.get("configurable") == "qwen4",
             "disabled_hint": "Qwen4の量子化はJSONのquantizationsで管理されています"},
            {"key": "download_quant", "label": "選択中の量子化をダウンロード", "action": True,
             "disabled": not in_json or selected_available},
            {"key": "delete_local", "label": "選択中の量子化のローカルファイルを削除（JSONは残す）",
             "action": True, "disabled": not selected_available},
            {"key": "delete_json", "label": "このモデルをJSONから削除（ローカルファイルは残す）",
             "action": True, "disabled": not in_json},
            {"key": "info", "section": True, "label": f"JSON: {self.json_path or 'models.json'}"},
        ])
        return rows

    def _settings_line(self, row: dict, idx: int, selected_idx: int, inner_w: int) -> Text:
        selected = idx == selected_idx
        mark = "▶ " if selected else "  "
        key = row.get("key")
        disabled = bool(row.get("disabled"))
        line = Text(no_wrap=True)
        if row.get("section"):
            style = "dim" if key == "info" else "bold #98A4B8"
            body = str(row.get("label") or "")
            line.append(("  " if key == "info" else mark) + body, style=style)
            return _fit_line(line, inner_w)
        if key == "quant":
            if not row.get("quant"):
                line.append(mark + "[ 量子化なし — HFから再取得 ]", style="red" if selected else "dim")
                return _fit_line(line, inner_w)
            q = str(row.get("quant"))
            radio = "● " if row.get("selected") else "○ "
            line.append(mark, style="bold #BCA9FF" if selected else "dim")
            line.append(radio + q, style="bold #BCA9FF" if row.get("selected") else "white")
            if row.get("available"):
                line.append("  [ローカル]", style="green")
            else:
                mgb = float(row.get("missing_gb") or 0)
                line.append(f"  [未導入 {mgb:.2f}GB]", style="red")
            hint = str(row.get("hint") or "")
            if hint:
                line.append("  " + hint, style="dim")
            return _fit_line(line, inner_w)
        if row.get("action"):
            label = str(row.get("label") or "")
            style = "dim" if disabled else ("bold white on #3A2E5C" if selected else "white")
            line.append(mark)
            line.append(f"[ {label} ]", style=style)
            return _fit_line(line, inner_w)
        if key in ("vision", "favorite"):
            label = str(row.get("label") or "")
            line.append(mark, style="bold #BCA9FF" if selected else "dim")
            line.append(f"{label}: ", style="dim")
            if disabled:
                line.append("非対応" if key == "vision" else "JSON外", style="dim")
            else:
                val = bool(row.get("value"))
                line.append("● ON  " if val else "○ ON  ", style="bold #BCA9FF" if val else "white")
                line.append("○ OFF" if val else "● OFF", style="bold #BCA9FF" if not val else "white")
            return _fit_line(line, inner_w)
        if key == "loop":
            line.append(mark, style="bold #BCA9FF" if selected else "dim")
            line.append("loop回数 [o]: ", style="dim")
            line.append(str(row.get("current_label") or row.get("value") or ""), style="bold white")
            line.append("  (Enterで切替)", style="dim")
            return _fit_line(line, inner_w)
        # text field (id / name / ctx / hf_url)
        label = str(row.get("label") or "")
        value = str(row.get("value") or "")
        line.append(mark, style="bold #BCA9FF" if selected else "dim")
        line.append(f"{label}: ", style="dim")
        line.append(value, style="dim" if disabled else "white")
        if not disabled:
            line.append("  ✎", style="bold #BCA9FF" if selected else "dim")
        return _fit_line(line, inner_w)

    def _render_settings_screen(self, w: int, h: int) -> Layout | Panel:
        header_h = 5
        compact_footer = h < 30
        notice_txt, keys_txt, footer_h = self._footer_parts(w, compact_footer)
        body_h = h - header_h - footer_h
        if body_h < 8:
            return self._too_small_panel(w, h)
        p = self._profile_by_name(self.settings_model_id) or self.current_profile()
        if p is None:
            self.view = "main"
            return self._render_main()
        self.settings_model_id = str(p.get("name") or "")
        rows = self._build_settings_rows(p)
        self.settings_rows = rows
        selectable = [i for i, r in enumerate(rows) if not r.get("section")]
        if not selectable:
            selectable = [0]
        if self.settings_index not in selectable:
            self.settings_index = selectable[0]
        inner_w = max(10, w - 4)
        inner_h = max(1, body_h - 2)
        if self.settings_index < self.settings_scroll:
            self.settings_scroll = self.settings_index
        if self.settings_index >= self.settings_scroll + inner_h:
            self.settings_scroll = self.settings_index - inner_h + 1
        self.settings_scroll = max(0, min(self.settings_scroll, max(0, len(rows) - inner_h)))
        lines: list[Text] = []
        line_rows: list[tuple[int, int]] = []
        for offset, row in enumerate(rows[self.settings_scroll:self.settings_scroll + inner_h]):
            idx = self.settings_scroll + offset
            lines.append(self._settings_line(row, idx, self.settings_index, inner_w))
            line_rows.append((idx, offset))
        content_y = header_h + 1
        rect_x, rect_w = 0, w
        footer_rect = (0, header_h + body_h, w, footer_h)
        self._rects = {
            "header": (0, 0, w, header_h),
            "settings": (0, header_h, w, body_h),
            "footer": footer_rect,
        }
        for idx, offset in line_rows:
            if rows[idx].get("section"):
                continue
            y = content_y + offset
            self._add_click(1, y, w - 2, y, "settings_row", idx)
        title = f"MODEL SETTINGS — {self._profile_title(p)} [{p.get('name')}]  ({self.settings_index + 1}/{len(rows)})  Escで戻る"
        body_panel = Panel(Text("\n").join(lines), title=title, border_style="magenta", padding=(0, 1))
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=header_h),
            Layout(name="body"),
            Layout(name="footer", size=footer_h),
        )
        layout["header"].update(self._header_panel())
        layout["body"].update(body_panel)
        layout["footer"].update(self._footer_panel(w, compact_footer, notice_txt, keys_txt))
        self._register_footer_clicks(
            footer_rect, compact_footer, notice_txt, keys_txt,
            self._footer_inner_width(w, compact_footer),
        )
        return layout

    def _render_api_screen(self, w: int, h: int) -> Layout | Panel:
        header_h = 5
        compact_footer = h < 30
        notice_txt, keys_txt, footer_h = self._footer_parts(w, compact_footer)
        body_h = h - header_h - footer_h
        if body_h < 8:
            return self._too_small_panel(w, h)
        inner_w = max(10, w - 4)
        inner_h = max(1, body_h - 2)
        api_url = self.settings.get("openai_url") or f"http://127.0.0.1:{OPENAI_PORT}/v1"
        api_running = bool(self.settings.get("openai_running"))
        api_err = str(self.settings.get("openai_error") or "")
        port = self.settings.get("openai_port")
        if port is None:
            m = re.search(r":(\d+)", api_url)
            port = m.group(1) if m else OPENAI_PORT
        gui_port = self.settings.get("gui_port") or GUI_PORT
        llama_port = self.settings.get("llama_port") or LLAMA_PORT
        lines: list[Text] = [
            Text("OpenAI互換API", style="bold #BCA9FF"),
            Text(f"  URL     : {api_url}"),
            Text("  状態    : " + ("● 稼働中" if api_running else "○ 停止中") + (f"  ({api_err})" if api_err else ""),
                 style="green" if api_running else "red"),
            Text(f"  ▶ ポート : {port}   [Enter / クリックで変更]", style="bold white on #3A2E5C"),
            Text(""),
            Text("サーバー / ストレージ", style="bold #BCA9FF"),
            Text(f"  サイドカーAPI : http://127.0.0.1:{gui_port}"),
            Text(f"  内部llama     : 127.0.0.1:{llama_port}"),
            Text(f"  ロード中      : {self._loaded_label()}"),
            Text(f"  models.json   : {self.json_path or 'models.json'}", style="dim"),
            Text(""),
            Text("OpenAI互換エンドポイント", style="bold #BCA9FF"),
            Text("  GET  /v1/models"),
            Text("  POST /v1/chat/completions  (system promptを自動注入)"),
            Text("  POST /v1/completions など /v1/*  (ロード中モデルへプロキシ)"),
            Text("  GET  /health"),
            Text(""),
            Text("モデル管理API", style="bold #BCA9FF"),
            Text("  GET  /api/profiles  /api/models  /api/models/json"),
            Text("  POST /api/models/json/add | update | delete"),
            Text("  POST /api/models/quantizations/refresh"),
            Text("  POST /api/models/download | delete"),
            Text("  POST /api/server/start | stop  /api/settings/openai_port"),
            Text("  POST /api/settings/system_prompt"),
        ]
        lines = [_fit_line(line, inner_w) for line in lines]
        total = len(lines)
        max_scroll = max(0, total - inner_h)
        self.api_scroll = max(0, min(int(self.api_scroll or 0), max_scroll))
        visible = lines[self.api_scroll:self.api_scroll + inner_h]
        footer_rect = (0, header_h + body_h, w, footer_h)
        self._rects = {
            "header": (0, 0, w, header_h),
            "api": (0, header_h, w, body_h),
            "footer": footer_rect,
        }
        port_line = 3
        if self.api_scroll <= port_line < self.api_scroll + len(visible):
            y = header_h + 1 + (port_line - self.api_scroll)
            self._add_click(1, y, w - 2, y, "edit_api_port")
        title = "API / SERVER"
        if total > inner_h:
            title += f" [{self.api_scroll + 1}-{self.api_scroll + len(visible)}/{total}行]"
        body_panel = Panel(Text("\n").join(visible), title=title, border_style="grey37", padding=(0, 1))
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=header_h),
            Layout(name="body"),
            Layout(name="footer", size=footer_h),
        )
        layout["header"].update(self._header_panel())
        layout["body"].update(body_panel)
        layout["footer"].update(self._footer_panel(w, compact_footer, notice_txt, keys_txt))
        self._register_footer_clicks(
            footer_rect, compact_footer, notice_txt, keys_txt,
            self._footer_inner_width(w, compact_footer),
        )
        return layout

    def render(self) -> Layout | Panel:
        self._clickables = []
        self._rects = {}
        w, h = self._console_size()
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            return self._too_small_panel(w, h)
        if self.modal is not None:
            return self._render_modal(w, h)
        return self._render_current_view(w, h)

    def _render_main(self) -> Layout | Panel:
        self._clickables = []
        self._rects = {}
        w, h = self._console_size()
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            return self._too_small_panel(w, h)
        header_h = 5
        compact_footer = h < 30
        notice_txt, keys_txt, footer_h = self._footer_parts(w, compact_footer)
        body_h = h - header_h - footer_h
        if body_h < 8:
            return self._too_small_panel(w, h)

        if w >= 100:
            left_w = max(38, int(w * 0.42))
        else:
            left_w = max(32, int(w * 0.42))
        left_w = min(left_w, w - 40)
        right_w = w - left_w
        right_inner_w = max(10, right_w - 4)

        editing = self.editing_prompt
        alloc = self._allocate_right(body_h, right_inner_w, editing)
        res_sz = alloc["res_sz"]
        cfg_sz = alloc["cfg_sz"]
        sys_sz = alloc["sys_sz"]
        if res_sz + cfg_sz + sys_sz != body_h:
            sys_sz = max(1, body_h - res_sz - cfg_sz)

        models_rect = (0, header_h, left_w, body_h)
        config_rect = (left_w, header_h, right_w, cfg_sz)
        resources_rect = (left_w, header_h + cfg_sz, right_w, res_sz)
        system_rect = (left_w, header_h + cfg_sz + res_sz, right_w, sys_sz)
        footer_rect = (0, header_h + body_h, w, footer_h)
        self._rects = {
            "header": (0, 0, w, header_h),
            "models": models_rect,
            "config": config_rect,
            "resources": resources_rect,
            "system": system_rect,
            "footer": footer_rect,
        }

        layout = Layout()
        layout.split_column(
            Layout(name="header", size=header_h),
            Layout(name="body"),
            Layout(name="footer", size=footer_h),
        )
        layout["body"].split_row(
            Layout(name="models", size=left_w),
            Layout(name="right"),
        )
        layout["right"].split_column(
            Layout(name="config", size=cfg_sz),
            Layout(name="resources", size=res_sz),
            Layout(name="system", size=sys_sz),
        )
        layout["header"].update(self._header_panel())
        layout["models"].update(self._models_panel(left_w, body_h))
        layout["config"].update(self._config_panel(right_w, cfg_sz, alloc["cfg_mode"]))
        layout["resources"].update(self._resources_panel(right_w, res_sz, alloc["res_compact"]))
        layout["system"].update(self._system_panel(right_w, sys_sz))
        layout["footer"].update(self._footer_panel(w, compact_footer, notice_txt, keys_txt))
        self._register_footer_clicks(
            footer_rect, compact_footer, notice_txt, keys_txt,
            self._footer_inner_width(w, compact_footer),
        )
        return layout

    # ---------- main loop ----------
    def poll(self) -> None:
        self.refresh(keep_notice=True)
        self.last_poll = time.time()

    def run(self) -> None:
        mouse_on = False
        with input_mode():
            with Live(
                self.render(), console=self.console, screen=True,
                auto_refresh=False, refresh_per_second=4, transient=False,
            ) as live:
                if os.name != "nt" and getattr(self.console, "is_terminal", False):
                    try:
                        sys.stdout.write("\x1b[?1000h\x1b[?1006h")
                        sys.stdout.flush()
                        mouse_on = True
                    except Exception:  # noqa: BLE001
                        mouse_on = False
                live.update(self.render(), refresh=True)
                self.last_poll = time.time()
                poller = SnapshotPoller(self.client)
                self.request_poll = poller.trigger
                poller.start()
                last_size = self._console_size()
                last_spin = 0.0
                dirty = False
                try:
                    while self.running:
                        key = read_key(timeout=0.05)
                        if key:
                            self.handle_key(key)
                            dirty = True
                        snap = poller.take()
                        if snap is not None:
                            if self.apply_snapshot(snap):
                                dirty = True
                        size = self._console_size()
                        if size != last_size:
                            last_size = size
                            dirty = True
                        server = self.status.get("server") or {}
                        spinning = bool(server.get("starting")) or self._tuning_running()
                        if spinning and time.time() - last_spin >= 0.25:
                            last_spin = time.time()
                            dirty = True
                        if dirty:
                            live.update(self.render(), refresh=True)
                            dirty = False
                finally:
                    if mouse_on:
                        try:
                            sys.stdout.write("\x1b[?1006l\x1b[?1000l")
                            sys.stdout.flush()
                        except Exception:  # noqa: BLE001
                            pass
                    self.request_poll = None
                    poller.stop()
                    poller.join(timeout=1.0)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HIKARI-K terminal UI (model load, resources, system prompt)")
    ap.add_argument("--gui-port", "--port", dest="gui_port", type=int, default=GUI_PORT,
                    help=f"sidecar control port (default {GUI_PORT})")
    ap.add_argument("--llama-port", type=int, default=LLAMA_PORT,
                    help=f"internal llama-server port (default {LLAMA_PORT})")
    ap.add_argument("--openai-port", type=int, default=None,
                    help="OpenAI-compatible API port (default: env/saved/8765)")
    ap.add_argument("--snapshot", action="store_true", help="render one screen and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    for label, value in (("--gui-port", args.gui_port), ("--llama-port", args.llama_port)):
        if not (1 <= value <= 65535):
            print(f"{label} must be 1..65535", file=sys.stderr)
            return 2
    if args.openai_port is not None and not (1 <= args.openai_port <= 65535):
        print("--openai-port must be 1..65535", file=sys.stderr)
        return 2
    client = SidecarClient(args.gui_port, args.llama_port, args.openai_port)
    if not client.ensure():
        print(
            f"HIKARI-K sidecar を起動できません: {getattr(client, 'ensure_error', 'unknown error')}\n"
            f"log: {ROOT / 'logs' / 'tui_sidecar.err.log'}",
            file=sys.stderr,
        )
        client.close()
        return 1
    console = Console()
    app = TuiApp(client, console)
    try:
        app.refresh(keep_notice=False)
        if args.snapshot:
            # Static one-frame mode is useful for smoke tests and documentation.
            console.print(app.render())
            return 0
        if client.attach_note:
            app.set_notice(client.attach_note, "info")
        elif app.connected:
            app.set_notice("TUI ready. クリック/ホイール対応 — Enter/ダブルクリックでロード", "info")
        app.run()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
