import hikari.gui as gui


def test_default_system_prompt_is_generic_not_hikari_agent():
    assert gui.DEFAULT_SYSTEM_PROMPT
    assert "HIKARI-K" not in gui.DEFAULT_SYSTEM_PROMPT


def test_system_prompt_persistence_and_injection(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(gui, "SETTINGS_PATH", tmp_path / "gui_settings.json")

    assert gui.get_system_prompt() == gui.DEFAULT_SYSTEM_PROMPT
    res = gui.update_system_prompt("  Be concise and exact.  ")
    assert res["ok"] is True
    assert res["system_prompt"] == "Be concise and exact."
    assert gui.get_system_prompt() == "Be concise and exact."

    msgs = [{"role": "user", "content": "hi"}]
    injected = gui.inject_system_prompt(msgs, "Be concise and exact.")
    assert injected == [
        {"role": "system", "content": "Be concise and exact."},
        {"role": "user", "content": "hi"},
    ]

    # Existing client system prompts are preserved and merged into one leading system message.
    with_sys = [
        {"role": "system", "content": "Client rules."},
        {"role": "user", "content": "hi"},
    ]
    merged = gui.inject_system_prompt(with_sys, "Be concise and exact.")
    assert len([m for m in merged if m["role"] == "system"]) == 1
    assert "Be concise and exact." in merged[0]["content"]
    assert "Client rules." in merged[0]["content"]
    assert merged[1] == with_sys[1]

    # Exact duplicate configured prompt is not duplicated.
    same = gui.inject_system_prompt(
        [{"role": "system", "content": "Be concise and exact."}, {"role": "user", "content": "x"}],
        "Be concise and exact.",
    )
    assert same[0]["content"] == "Be concise and exact."

    # Empty configured prompt disables injection and leaves messages untouched.
    assert gui.inject_system_prompt(msgs, "") == msgs
    res = gui.update_system_prompt("")
    assert res["ok"] is True
    assert gui.get_system_prompt() == ""
    assert not gui.update_system_prompt(123)["ok"]
    assert not gui.update_system_prompt("x" * 70000)["ok"]


def test_chat_completions_payload_gets_configured_system_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(gui, "SETTINGS_PATH", tmp_path / "gui_settings.json")
    gui.update_system_prompt("You are a precise assistant.")

    payload = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]}
    assert gui.inject_system_prompt_payload(payload, "/v1/chat/completions") is True
    assert payload["messages"] == [
        {"role": "system", "content": "You are a precise assistant."},
        {"role": "user", "content": "hi"},
    ]

    other = {"messages": [{"role": "user", "content": "hi"}]}
    assert gui.inject_system_prompt_payload(other, "/v1/completions") is False
    assert other["messages"] == [{"role": "user", "content": "hi"}]

    gui.update_system_prompt("")
    empty = {"messages": [{"role": "user", "content": "hi"}]}
    assert gui.inject_system_prompt_payload(empty, "/v1/chat/completions") is False
    assert empty["messages"] == [{"role": "user", "content": "hi"}]
