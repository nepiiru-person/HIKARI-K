"""Minimal, dependency-light client for the llama.cpp OpenAI-compatible server."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import BASE_URL, MODEL_NAME


@dataclass
class ChatResult:
    content: str
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    raw: dict = field(default_factory=dict)

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.elapsed_s if self.elapsed_s else 0.0


class PermanentRequestError(ValueError):
    """A request error that must not be retried (bad request / malformed tool call)."""


class LlamaClient:
    def __init__(self, base_url: str = BASE_URL, model: str = MODEL_NAME, timeout: int = 3600):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()

    # ---- low level -----------------------------------------------------
    def _post(self, path: str, payload: dict, timeout: int | None = None) -> dict:
        url = f"{self.base_url}{path}"
        deadline = time.time() + (timeout or self.timeout)
        delay = 1.0
        last: Exception | None = None
        while time.time() < deadline:
            try:
                r = self.session.post(url, json=payload, timeout=min(600, max(5, deadline - time.time())))
                if r.status_code in (400, 404, 422):
                    # Permanent request errors (e.g. context overflow) must not be retried.
                    raise PermanentRequestError(f"HTTP {r.status_code}: {r.text[:500]}")
                if r.status_code == 500 and "Failed to parse tool call" in r.text:
                    raise PermanentRequestError(f"HTTP 500 malformed tool call: {r.text[:500]}")
                if r.status_code == 503:
                    raise RuntimeError("server busy/loading")
                r.raise_for_status()
                return r.json()
            except PermanentRequestError:
                raise
            except Exception as exc:  # noqa: BLE001 - retry transient server errors
                last = exc
                time.sleep(min(delay, 8.0))
                delay *= 1.5
        raise RuntimeError(f"request failed: {last}")

    def health(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def props(self) -> dict:
        return self.session.get(f"{self.base_url}/props", timeout=10).json()

    def tokenize(self, text: str) -> list[int]:
        data = self._post("/tokenize", {"content": text}, timeout=600)
        return data["tokens"]

    def detokenize(self, tokens: list[int]) -> str:
        data = self._post("/detokenize", {"tokens": tokens}, timeout=600)
        return data["content"]

    # ---- generation ----------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        enable_thinking: bool = False,
        stop: list[str] | None = None,
        timeout: int | None = None,
        seed: int | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if stop:
            payload["stop"] = stop
        if seed is not None:
            payload["seed"] = seed
        t0 = time.time()
        data = self._post("/v1/chat/completions", payload, timeout=timeout)
        elapsed = time.time() - t0
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        return ChatResult(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            tool_calls=msg.get("tool_calls") or [],
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            elapsed_s=elapsed,
            raw=data,
        )

    def complete(self, prompt: str, **kwargs) -> ChatResult:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    # ---- accounting ----------------------------------------------------
    def metrics(self) -> str:
        try:
            return self.session.get(f"{self.base_url}/metrics", timeout=5).text
        except Exception:
            return ""


def extract_json_tool_call(text: str) -> dict | None:
    """Best-effort parse of a JSON object containing a tool name."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict) and ("name" in obj or "tool" in obj):
                        return obj
                    break
        start = text.find("{", start + 1)
    return None
