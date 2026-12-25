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
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests
from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import GUI_PORT, LLAMA_PORT, OPENAI_PORT, ROOT

PROFILE_TITLES = {
    "qwen35-4b": "Qwen3.5-4B",
    "ornith-15-9b": "Ornith 1.5 9B · 163k",
    "qwen4-35b-a3b": "Qwen4 35B-A3B",
    "gemma4-12b": "Gemma 4 12B QAT",
    "gemma4-26b-a4b": "Gemma 4 26B-A4B QAT",
    "deepseek-r1-8b": "DeepSeek-R1-8B",
    "phi4-mini": "Phi-4-mini",
    "qwen38-27b-q3": "Qwen3.8-27B Q3",
    "ornith-35b-a3b-q2": "Ornith 1.5 35B-A3B Q2",
    "ornith-35b-a3b-q3": "Ornith 1.5 35B-A3B Q3",
    "ornith-35b-a3b-q4": "Ornith 1.5 35B-A3B Q4",
    "bonsai-25-27b-q2": "Bonsai 2.5 27B Q2_0",
    "bonsai-25-27b-ptq": "Bonsai 2.5 27B PTQ1_0",
}

CONTEXT_PRESETS = (4096, 8192, 32768, 65536, 98304, 131072, 163840, 196608, 262144)


def pretty_name(name: str) -> str:
    return PROFILE_TITLES.get(name, name)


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

    def ensure(self, wait_s: float = 25.0) -> bool:
        if self.ping():
            if self.compatible():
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
        ]
        if self.openai_port is not None:
            cmd += ["--openai-port", str(self.openai_port)]
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONUTF8": "1",
            "HF_HOME": str(ROOT / "datasets" / "hf_cache"),
        }
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=self.log_out, stderr=self.log_err,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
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
                self.ensure_error = f"sidecar exited ({self.proc.returncode})"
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
                    self.post("/api/server/stop", {}, timeout=3.0)
            except Exception:  # noqa: BLE001
                pass
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
            except Exception:  # noqa: BLE001
                pass
        for f in (self.log_out, self.log_err):
            try:
                if f:
                    f.close()
            except Exception:  # noqa: BLE001
                pass
        self.proc = None


def _read_windows_key(timeout: float) -> str | None:
    import msvcrt

    deadline = time.time() + timeout
    while True:
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                second = msvcrt.getwch() if msvcrt.kbhit() else ""
                return {
                    "H": "<up>", "P": "<down>", "K": "<left>", "M": "<right>",
                    "S": "<delete>", "G": "<home>", "O": "<end>",
                }.get(second, "")
            if ch == "\r":
                return "<enter>"
            if ch == "\x1b":
                return "<esc>"
            if ch == "\x08":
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


def _read_posix_key(timeout: float) -> str | None:
    import select

    r, _, _ = select.select([sys.stdin], [], [], timeout)
    if not r:
        return None
    ch = sys.stdin.read(1)
    if ch == "\x1b":
        r2, _, _ = select.select([sys.stdin], [], [], 0.02)
        if not r2:
            return "<esc>"
        seq = sys.stdin.read(2)
        return {"[A": "<up>", "[B": "<down>", "[C": "<right>", "[D": "<left>"}.get(seq, "")
    if ch in ("\r", "\n"):
        return "<enter>"
    if ch in ("\x7f", "\b"):
        return "<backspace>"
    if ch == "\t":
        return "<tab>"
    if ch == "\x03":
        return "<ctrl-c>"
    if ch == "\x13":
        return "<ctrl-s>"
    return ch


def read_key(timeout: float = 0.1) -> str | None:
    if os.name == "nt":
        return _read_windows_key(timeout)
    return _read_posix_key(timeout)


@contextlib.contextmanager
def input_mode():
    if os.name != "nt":
        try:
            import termios
            import tty
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            try:
                yield
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:  # noqa: BLE001
            yield
    else:
        yield


def _bar(pct: float | None, width: int = 22) -> Text:
    p = max(0.0, min(100.0, float(pct or 0.0)))
    filled = int(round(p / 100.0 * width))
    color = "green" if p < 75 else ("yellow" if p < 90 else "red")
    t = Text()
    t.append("█" * filled, style=color)
    t.append("░" * (width - filled), style="grey30")
    return t


class TuiApp:
    def __init__(self, client: SidecarClient, console: Console) -> None:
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
        self.last_poll = 0.0

    # ---------- data / actions ----------
    def set_notice(self, message: str, kind: str = "info") -> None:
        self.notice = message
        self.notice_kind = kind

    def current_profile(self) -> dict | None:
        if not self.profiles:
            return None
        self.selected = max(0, min(self.selected, len(self.profiles) - 1))
        return self.profiles[self.selected]

    def _ensure_configs(self) -> None:
        names = {p.get("name", "") for p in self.profiles}
        for name in list(self.configs):
            if name not in names:
                self.configs.pop(name, None)
        for p in self.profiles:
            name = p.get("name", "")
            if not name or name in self.configs:
                continue
            if p.get("configurable") == "qwen4":
                variants = p.get("variants") or []
                default_quant = p.get("default_variant") or (variants[0].get("quant", "") if variants else "")
                dv = next((v for v in variants if v.get("quant") == default_quant), variants[0] if variants else {})
                loop = int(dv.get("default_loop") or p.get("default_loop") or 3)
                self.configs[name] = {
                    "quant": default_quant,
                    "vision": bool(p.get("default_vision", False)),
                    "loop": loop,
                    "ctx": int(p.get("ctx") or 163840),
                }
            else:
                self.configs[name] = {"ctx": int(p.get("ctx") or 8192)}

    def refresh(self, keep_notice: bool = True) -> bool:
        try:
            profiles = self.client.get("/api/profiles", timeout=5.0)
            status = self.client.get("/api/status", timeout=10.0)
            self.profiles = list(profiles.get("profiles") or [])
            self.status = status
            self.settings = {
                "system_prompt": status.get("system_prompt", ""),
                "default_system_prompt": status.get("default_system_prompt", ""),
                "openai_url": status.get("openai_url", ""),
                "openai_running": status.get("openai_running", False),
                "openai_error": status.get("openai_error", ""),
            }
            self._ensure_configs()
            if self.profiles:
                self.selected = max(0, min(self.selected, len(self.profiles) - 1))
            if not self.connected:
                self.set_notice("APIに再接続しました", "ok")
            self.connected = True
            return True
        except Exception as exc:  # noqa: BLE001
            self.connected = False
            self.set_notice(f"API接続エラー: {exc}", "error")
            return False

    def context_options(self, profile: dict) -> list[int]:
        max_ctx = int(profile.get("ctx") or 8192)
        opts = [c for c in CONTEXT_PRESETS if c <= max_ctx]
        if max_ctx not in opts:
            opts.append(max_ctx)
        return sorted(set(opts))

    def _variant(self, profile: dict, quant: str) -> dict | None:
        for v in profile.get("variants") or []:
            if v.get("quant") == quant:
                return v
        return None

    def cycle_quant(self) -> None:
        p = self.current_profile()
        if not p or p.get("configurable") != "qwen4":
            self.set_notice("量子化の切替は Qwen4 35B-A3B でのみ使えます", "info")
            return
        variants = p.get("variants") or []
        if not variants:
            return
        cfg = self.configs[p["name"]]
        idx = next((i for i, v in enumerate(variants) if v.get("quant") == cfg.get("quant")), 0)
        v = variants[(idx + 1) % len(variants)]
        cfg["quant"] = v.get("quant", "")
        if v.get("default_loop"):
            cfg["loop"] = int(v["default_loop"])
        self.set_notice(f"量子化: {cfg['quant']} · loop {cfg['loop']}（Enterでロード）", "info")

    def toggle_vision(self) -> None:
        p = self.current_profile()
        if not p or p.get("configurable") != "qwen4":
            self.set_notice("画像入力の切替は Qwen4 35B-A3B でのみ使えます", "info")
            return
        cfg = self.configs[p["name"]]
        cfg["vision"] = not bool(cfg.get("vision"))
        self.set_notice(f"画像入力: {'ON' if cfg['vision'] else 'OFF'}", "info")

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
        self.set_notice(f"loop回数: {cfg['loop']}（{ 'なし' if cfg['loop']==1 else '推奨' if cfg['loop']==2 else '最深' }）", "info")

    def cycle_context(self) -> None:
        p = self.current_profile()
        if not p:
            return
        cfg = self.configs[p["name"]]
        opts = self.context_options(p)
        idx = opts.index(cfg["ctx"]) if cfg.get("ctx") in opts else 0
        cfg["ctx"] = opts[(idx + 1) % len(opts)]
        self.set_notice(f"コンテキスト長: {cfg['ctx']:,} tokens", "info")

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
        return payload

    def load_selected(self) -> None:
        p = self.current_profile()
        if not p:
            self.set_notice("モデルがありません", "error")
            return
        cfg = self.configs[p["name"]]
        if p.get("configurable") == "qwen4":
            v = self._variant(p, cfg.get("quant", ""))
            if not v or not v.get("available"):
                self.set_notice(f"{cfg.get('quant')} は未導入です（GUI/CLIからダウンロードしてください）", "error")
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
            label = f"Qwen4 35B-A3B {cfg.get('quant')} (loop {cfg.get('loop')}, Vision {'ON' if cfg.get('vision') else 'OFF'})"
        else:
            label = pretty_name(p["name"])
        self.set_notice(f"ロード開始: {label} @ {cfg.get('ctx'):,} tokens … 完了までお待ちください", "ok")
        self.refresh(keep_notice=True)

    def eject(self) -> None:
        server = self.status.get("server") or {}
        if not server.get("running") and not server.get("starting"):
            self.set_notice("ロード中のモデルはありません", "info")
            return
        try:
            res = self.client.post("/api/server/stop", {})
            if res.get("ok"):
                self.set_notice("モデルを取り外しました", "ok")
            else:
                self.set_notice("取り外し失敗: " + str(res.get("error", "unknown error")), "error")
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"取り外し失敗: {exc}", "error")
        self.refresh(keep_notice=True)

    def start_prompt_edit(self) -> None:
        self.prompt_buffer = str(self.settings.get("system_prompt", ""))
        self.editing_prompt = True
        self.set_notice("システムプロンプトを編集中（Ctrl+S 保存 / Esc キャンセル）", "info")

    def save_prompt(self) -> None:
        try:
            res = self.client.post("/api/settings/system_prompt", {"prompt": self.prompt_buffer})
            if not res.get("ok"):
                self.set_notice("保存失敗: " + str(res.get("error", "unknown error")), "error")
                return
            self.settings["system_prompt"] = res.get("system_prompt", "")
            self.editing_prompt = False
            if self.prompt_buffer.strip():
                self.set_notice("システムプロンプトを保存しました（APIに自動反映）", "ok")
            else:
                self.set_notice("システムプロンプトを空にしました（APIへは注入しません）", "info")
        except Exception as exc:  # noqa: BLE001
            self.set_notice(f"保存失敗: {exc}", "error")

    def handle_prompt_key(self, key: str) -> None:
        if key == "<ctrl-s>":
            self.save_prompt()
        elif key in ("<esc>", "<ctrl-c>"):
            self.editing_prompt = False
            self.set_notice("編集をキャンセルしました", "info")
        elif key == "<enter>":
            self.prompt_buffer += "\n"
        elif key == "<backspace>":
            self.prompt_buffer = self.prompt_buffer[:-1]
        elif len(key) == 1 and ord(key) >= 32:
            self.prompt_buffer += key

    def handle_key(self, key: str) -> None:
        if self.editing_prompt:
            self.handle_prompt_key(key)
            return
        if key == "<up>" and self.profiles:
            self.selected = (self.selected - 1) % len(self.profiles)
            self.set_notice("", "info")
            return
        if key == "<down>" and self.profiles:
            self.selected = (self.selected + 1) % len(self.profiles)
            self.set_notice("", "info")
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
            self.cycle_context()
        elif low == "p":
            self.start_prompt_edit()
        elif low == "r":
            self.refresh(keep_notice=False)
            if self.connected:
                self.set_notice("更新しました", "ok")
        elif key == "<ctrl-c>":
            self.running = False

    # ---------- rendering ----------
    def _selected_label(self, p: dict, cfg: dict) -> str:
        if p.get("configurable") == "qwen4":
            return f"{pretty_name(p['name'])} · {cfg.get('quant', '—')} [{p['name']}]"
        return f"{pretty_name(p['name'])} [{p['name']}]"

    def _loaded_label(self) -> str:
        server = self.status.get("server") or {}
        prof = server.get("profile") or ""
        opts = server.get("options") or {}
        if server.get("starting"):
            if prof == "qwen4-35b-a3b" and opts.get("quant"):
                return f"ロード中: Qwen4 35B-A3B · {opts.get('quant')} [{prof}]"
            return f"ロード中: {pretty_name(prof) if prof else '—'} [{prof or '—'}]"
        if server.get("running"):
            tag = "外部サーバー" if server.get("external") else "ロード中"
            if prof == "qwen4-35b-a3b" and opts.get("quant"):
                loop = "loopなし" if int(opts.get("loop", 1)) == 1 else f"loop {opts.get('loop')}"
                vis = "Vision ON" if opts.get("vision") else "Vision OFF"
                return f"{tag}: Qwen4 35B-A3B · {opts.get('quant')} [{prof}]  ({loop}, {vis}, {int(server.get('ctx') or 0):,} ctx)"
            return f"{tag}: {pretty_name(prof) if prof else '—'} [{prof or '—'}]"
        return "ロード中: なし"

    def _header_panel(self) -> Panel:
        server = self.status.get("server") or {}
        running = bool(server.get("running"))
        starting = bool(server.get("starting"))
        if starting:
            status_text = Text("◐ Loading…", style="bold yellow")
        elif running:
            status_text = Text("● Loaded" + (" (external)" if server.get("external") else ""), style="bold green")
        else:
            status_text = Text("○ Not loaded", style="bold #98A4B8")
        if not self.connected:
            status_text = Text("✖ API disconnected", style="bold red")

        p = self.current_profile()
        selected_label = "—"
        if p:
            selected_label = self._selected_label(p, self.configs.get(p["name"], {}))
        top = Table.grid(expand=True)
        top.add_column(ratio=1)
        top.add_column(justify="right")
        title = Text()
        title.append("HIKARI-K", style="bold #BCA9FF")
        title.append("  TUI", style="bold white")
        title.append("  model console", style="dim")
        top.add_row(title, status_text)

        bottom = Table.grid(expand=True)
        bottom.add_column(ratio=1)
        bottom.add_column(justify="right")
        sel = Text("選択: ", style="dim")
        sel.append(selected_label, style="bold white")
        sel.append("\n" + self._loaded_label(), style="white")
        api_url = self.settings.get("openai_url") or f"http://127.0.0.1:{OPENAI_PORT}/v1"
        api_state = "openai ok" if self.settings.get("openai_running") else "openai unavailable"
        api = Text(f"OpenAI API: {api_url}\n{api_state}", style="dim")
        bottom.add_row(sel, api)
        return Panel(Group(top, bottom), border_style="bright_blue", padding=(0, 1))

    def _models_panel(self) -> Panel:
        if not self.profiles:
            body: Any = Text("モデルが見つかりません。r で更新してください。", style="dim")
            return Panel(body, title="MODELS", border_style="grey37")
        try:
            height = self.console.size.height or 30
        except Exception:  # noqa: BLE001
            height = 30
        visible = max(4, height - 16)
        start = max(0, min(self.selected - visible // 2, max(0, len(self.profiles) - visible)))
        end = min(len(self.profiles), start + visible)
        server = self.status.get("server") or {}
        table = Table(
            box=box.SIMPLE, show_header=True, header_style="bold #98A4B8",
            padding=(0, 1), expand=True,
        )
        table.add_column("", width=2)
        table.add_column("MODEL / ID", ratio=1)
        table.add_column("STATE", width=9)
        for idx in range(start, end):
            p = self.profiles[idx]
            name = p.get("name", "")
            title = pretty_name(name)
            selected = idx == self.selected
            mark = "▶" if selected else " "
            cell = Text()
            cell.append(title, style="bold white")
            cell.append("\n" + name, style="dim")
            loaded = server.get("profile") == name and (server.get("running") or server.get("starting"))
            if loaded:
                state = "loading" if server.get("starting") else "loaded"
                state_style = "yellow" if server.get("starting") else "bold green"
            elif p.get("available"):
                state = "local"
                state_style = "green"
            else:
                state = "missing"
                state_style = "red"
            row_style = "on #252D42" if selected else ""
            table.add_row(
                Text(mark, style="bold #BCA9FF" if selected else "dim"),
                cell,
                Text(state, style=state_style),
                style=row_style,
            )
        if start > 0:
            table.add_row(Text("…"), Text(f"上に {start} 件", style="dim"), "")
        if end < len(self.profiles):
            table.add_row(Text("…"), Text(f"下に {len(self.profiles) - end} 件", style="dim"), "")
        title_txt = f"MODELS  ({self.selected + 1}/{len(self.profiles)})  ↑/↓"
        return Panel(table, title=title_txt, border_style="grey37", padding=(0, 1))

    def _config_panel(self) -> Panel:
        p = self.current_profile()
        if not p:
            return Panel(Text("—", style="dim"), title="MODEL CONFIG", border_style="grey37")
        cfg = self.configs.get(p["name"], {})
        t = Text()
        t.append(pretty_name(p["name"]) + "\n", style="bold white")
        t.append("モデルID: ", style="dim")
        t.append(p.get("name", "") + "\n", style="cyan")
        if p.get("configurable") == "qwen4":
            variants = p.get("variants") or []
            t.append("量子化 [t]: ", style="dim")
            for v in variants:
                on = v.get("quant") == cfg.get("quant")
                avail = "" if v.get("available") else "(未導入)"
                t.append(("● " if on else "○ ") + str(v.get("quant", "")) + avail + "  ",
                         style="bold #BCA9FF" if on else "white")
            t.append("\n画像入力 [v]: ", style="dim")
            vis = bool(cfg.get("vision"))
            t.append("● ON  " if vis else "○ ON  ", style="bold #BCA9FF" if vis else "white")
            t.append("○ OFF" if vis else "● OFF", style="bold #BCA9FF" if not vis else "white")
            t.append("\nloop [o]: ", style="dim")
            for l in p.get("loops") or []:
                on = int(l.get("value", 0)) == int(cfg.get("loop") or 0)
                t.append(("● " if on else "○ ") + str(l.get("label", "")), style="bold #BCA9FF" if on else "white")
                t.append("  ")
            ctx = int(cfg.get("ctx") or p.get("ctx") or 0)
            t.append(f"\nコンテキスト [c]: {ctx:,} tokens", style="dim")
            mode = "テキスト専用"
            if vis:
                mode = "画像ロング（CPU mmproj）" if ctx >= 65536 else "画像ショート（GPU0 mmproj）"
            t.append(f"\n動作モード: {mode}", style="dim")
            if (cfg.get("quant") == "IQ2_XXS" and vis and ctx >= 65536 and int(cfg.get("loop") or 0) == 1):
                t.append("\n高速化: cache4608 / batch8192", style="green")
            v = self._variant(p, cfg.get("quant", ""))
            if v and not v.get("available"):
                t.append("\n状態: 未導入（この量子化はロードできません）", style="red")
            else:
                t.append(f"\n状態: ローカル · {float(v.get('size_gb', 0)) if v else 0:.2f} GB", style="green")
        else:
            ctx = int(cfg.get("ctx") or p.get("ctx") or 0)
            t.append(f"量子化: {p.get('quant', '—')}  ·  {float(p.get('size_gb', 0)):.2f} GB\n", style="white")
            t.append(f"コンテキスト [c]: {ctx:,} tokens\n", style="dim")
            t.append("画像入力: " + ("対応" if p.get("vision") else "未対応") + "\n", style="dim")
            t.append("状態: " + ("ローカル" if p.get("available") else "未導入") + "\n",
                     style="green" if p.get("available") else "red")
        t.append("\n" + self._loaded_label(), style="bold")
        return Panel(t, title="MODEL CONFIG", border_style="grey37", padding=(0, 1))

    def _resources_panel(self) -> Panel:
        sysinfo = self.status.get("system") or {}
        ram_total = float(sysinfo.get("ram_total_gb") or 0)
        ram_used = float(sysinfo.get("ram_used_gb") or 0)
        ram_pct = float(sysinfo.get("ram_pct") or 0)
        gpus = sysinfo.get("gpu") or []
        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(width=7)
        grid.add_column(width=24)
        grid.add_column(ratio=1)
        ram_line = Text(f"{ram_used:0.1f}/{ram_total:0.1f} GB ({ram_pct:0.0f}%)", style="white")
        grid.add_row(Text("RAM", style="bold #98A4B8"), _bar(ram_pct, 22), ram_line)
        if gpus:
            g = gpus[0]
            used = float(g.get("used_mib") or 0)
            total = float(g.get("total_mib") or 0)
            pct = used / total * 100.0 if total else 0.0
            vram_line = Text(
                f"{used/1024:0.2f}/{total/1024:0.2f} GB · GPU{g.get('index','0')} "
                f"{float(g.get('util_pct') or 0):0.0f}% {float(g.get('temp_c') or 0):0.0f}°C",
                style="white",
            )
            grid.add_row(Text("VRAM", style="bold #98A4B8"), _bar(pct, 22), vram_line)
            for g2 in gpus[1:3]:
                u2 = float(g2.get("used_mib") or 0)
                t2 = float(g2.get("total_mib") or 0)
                p2 = u2 / t2 * 100.0 if t2 else 0.0
                grid.add_row(
                    Text(f"GPU{g2.get('index','1')}", style="dim"),
                    _bar(p2, 22),
                    Text(f"{u2/1024:0.2f}/{t2/1024:0.2f} GB", style="dim"),
                )
        else:
            grid.add_row(Text("VRAM", style="bold #98A4B8"), _bar(0, 22), Text("—", style="dim"))
        rss = sysinfo.get("server_rss_mb")
        rss_text = f"RSS {float(rss):0.0f} MB" if rss else "RSS —"
        grid.add_row(
            Text("SERVER", style="bold #98A4B8"),
            Text(rss_text, style="white"),
            Text(f"CPU {float(sysinfo.get('cpu_pct') or 0):0.0f}%", style="dim"),
        )
        return Panel(grid, title="RESOURCES", border_style="grey37", padding=(0, 1))

    def _system_panel(self) -> Panel:
        if self.editing_prompt:
            body = Text(self.prompt_buffer + "▌", style="bold white")
            if not self.prompt_buffer:
                body = Text("▌", style="bold white")
            title = "SYSTEM PROMPT 編集中 — Ctrl+S 保存 / Esc キャンセル"
            return Panel(body, title=title, border_style="magenta", padding=(0, 1))
        prompt = str(self.settings.get("system_prompt", ""))
        body = Text(prompt if prompt else "(空 — APIには注入されません)", style="white" if prompt else "dim")
        return Panel(
            body,
            title="SYSTEM PROMPT  [p: 編集] — /v1/chat/completions に自動注入",
            border_style="grey37", padding=(0, 1),
        )

    def _footer_panel(self) -> Panel:
        kind_style = {"ok": "bold green", "error": "bold red", "info": "cyan"}.get(self.notice_kind, "cyan")
        notice = Text(self.notice or " ", style=kind_style)
        if self.editing_prompt:
            keys = "文字入力 / Enter 改行 / Backspace 削除 / Ctrl+S 保存 / Esc キャンセル"
        else:
            keys = (
                "↑↓ モデル  Enter ロード  u 取り外し  t 量子化  v 画像  o loop  "
                "c コンテキスト  p システムプロンプト  r 更新  q 終了"
            )
        return Panel(
            Group(notice, Text(keys, style="dim")),
            border_style="grey37", padding=(0, 1),
        )

    def render(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=5),
            Layout(name="body"),
            Layout(name="footer", size=5),
        )
        layout["body"].split_row(
            Layout(name="models", ratio=5),
            Layout(name="right", ratio=6),
        )
        layout["right"].split_column(
            Layout(name="config", ratio=1),
            Layout(name="resources", size=7),
            Layout(name="system", size=8),
        )
        layout["header"].update(self._header_panel())
        layout["models"].update(self._models_panel())
        layout["config"].update(self._config_panel())
        layout["resources"].update(self._resources_panel())
        layout["system"].update(self._system_panel())
        layout["footer"].update(self._footer_panel())
        return layout

    # ---------- main loop ----------
    def poll(self) -> None:
        self.refresh(keep_notice=True)
        self.last_poll = time.time()

    def run(self) -> None:
        with input_mode():
            with Live(
                self.render(), console=self.console, screen=True,
                auto_refresh=False, refresh_per_second=4, transient=False,
            ) as live:
                live.update(self.render(), refresh=True)
                self.last_poll = time.time()
                while self.running:
                    key = read_key(timeout=0.1)
                    if key:
                        self.handle_key(key)
                        live.update(self.render(), refresh=True)
                    if time.time() - self.last_poll >= 2.0:
                        self.poll()
                        live.update(self.render(), refresh=True)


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
        app.set_notice("TUI ready. Enterでロード / pでシステムプロンプト編集", "info")
        app.run()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
