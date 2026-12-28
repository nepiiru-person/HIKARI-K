import json
import time
from pathlib import Path

import huggingface_hub
import pytest

import hikari.gui as gui
import hikari.model_registry as mr
import hikari.model_store as ms
import hikari.profiles as prof


def test_models_json_is_the_source_of_truth():
    doc = mr.load_doc()
    assert isinstance(doc.get("models"), list) and doc["models"]
    ids = {m["id"] for m in doc["models"]}
    assert any(m.get("kind") == "qwen4" for m in doc["models"])
    # hf_url is the download source; models.json is the single source of truth
    assert all("hf_url" in m for m in doc["models"])
    assert all("quantizations" in m for m in doc["models"])
    # runtime profiles and the download catalog are generated from JSON
    profiles, catalog = mr.build_runtime(doc)
    assert set(profiles) == set(catalog)
    payload = gui.profiles_payload()
    assert {p["name"] for p in payload} >= ids
    q4 = next(p for p in payload if p.get("configurable") == "qwen4")
    assert q4["title"] == "Qwen4 35B-A3B"
    assert q4["variants"] and "profile" not in q4["variants"][0]


def test_registry_add_update_download_delete_roundtrip(tmp_path, monkeypatch):
    doc_src = mr.load_doc()
    models_json = tmp_path / "models.json"
    models_json.write_text(json.dumps(doc_src, ensure_ascii=False), encoding="utf-8")
    saved = (
        mr.MODELS_JSON, mr.MODELS_DIR, ms.MODELS_DIR, ms._models_dir_override, ms._JOB,
    )
    try:
        _registry_roundtrip(tmp_path, models_json, doc_src, monkeypatch)
    finally:
        monkeypatch.undo()
        (mr.MODELS_JSON, mr.MODELS_DIR, ms.MODELS_DIR, ms._models_dir_override, ms._JOB) = saved
        ms._JOB = None
        prof.reload()
        ms.reload_catalog()
        gui._reload_models()


def _registry_roundtrip(tmp_path, models_json, doc_src, monkeypatch):
    monkeypatch.setattr(mr, "MODELS_JSON", models_json)
    monkeypatch.setattr(mr, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(ms, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(ms, "_models_dir_override", tmp_path / "models")
    monkeypatch.setattr(ms, "_JOB", None)
    models_json.write_text(json.dumps(doc_src, ensure_ascii=False), encoding="utf-8")

    tree = [
        {"path": "Qwen-Demo-Q4_K_M.gguf", "size_bytes": 100},
        {"path": "Qwen-Demo-Q8_0.gguf", "size_bytes": 200},
        {"path": "mmproj-F16.gguf", "size_bytes": 30},
    ]
    monkeypatch.setattr(mr, "fetch_repo_files", lambda repo_id: list(tree))

    doc = mr.load_doc()
    res = mr.add_model_from_url(doc, "https://huggingface.co/acme/demo-GGUF",
                                model_id="demo", name="Demo")
    assert res["ok"], res
    model = mr.find_model(doc, "demo")
    assert {q["quant"] for q in model["quantizations"]} == {"Q4_K_M", "Q8_0"}
    assert model["supports_vision"] and model["mmproj"]["shared"]

    res = mr.update_model(doc, "demo", {
        "ctx": 32768, "favorite": True, "vision_enabled": True,
        "quant": "Q8_0", "new_id": "demo2", "name": "Demo 2",
    })
    assert res["ok"], res
    assert mr.find_model(doc, "demo") is None
    m2 = mr.find_model(doc, "demo2")
    assert m2["ctx"] == 32768 and m2["favorite"] and m2["vision_enabled"]
    assert m2["selected_quant"] == "Q8_0"
    assert not mr.update_model(doc, "demo2", {"ctx": 999999})["ok"]
    assert not mr.update_model(doc, "demo2", {"new_id": "bad id"})["ok"]
    assert not mr.update_model(doc, "demo2", {"vision_enabled": True, "quant": "NOPE"})["ok"]
    mr.save_doc(doc)

    prof.reload()
    ms.reload_catalog()
    pname = mr.auto_profile_name("demo2", "Q8_0")
    assert pname in prof.PROFILES
    p = prof.PROFILES[pname]
    assert p.quant == "Q8_0" and p.ctx == 131072
    assert p.mmproj is not None and p.mmproj.name == "mmproj-F16.gguf"
    assert p.gguf.name == "Qwen-Demo-Q8_0.gguf"
    assert pname in ms.CATALOG

    def fake_download(repo_id, filename, local_dir, **kwargs):
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x" * 10)
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert not ms.is_profile_available(pname)
    res = ms.start_download(pname, display_profile="demo2")
    assert res["ok"], res
    for _ in range(100):
        snap = ms.download_snapshot()
        if snap and snap["status"] != "downloading":
            break
        time.sleep(0.02)
    snap = ms.download_snapshot()
    assert snap and snap["status"] == "done", snap
    assert ms.is_profile_available(pname)

    # deleting local files keeps the JSON entry (and shared mmproj)
    deleted = ms.delete_model(pname)
    assert deleted["ok"], deleted
    assert not p.gguf.exists()
    assert p.mmproj.exists()
    assert mr.find_model(mr.load_doc(), "demo2") is not None

    # deleting the JSON entry leaves local files; unreferenced GGUF shows as local-only
    doc = mr.load_doc()
    stray = tmp_path / "models" / "stray"
    stray.mkdir(parents=True)
    (stray / "Stray-Q4_K_M.gguf").write_bytes(b"abc")
    assert mr.delete_model_entry(doc, "demo2")["ok"]
    mr.save_doc(doc)
    locals_ = mr.local_only_models(mr.load_doc(), models_dir=tmp_path / "models")
    assert any(m["id"] == "stray" for m in locals_)
    assert all(m["id"] != "demo2" for m in locals_)


def test_refresh_quantizations_merges_and_keeps_curated_entries(monkeypatch):
    doc = {"version": 1, "models": [{
        "id": "demo", "name": "Demo", "hf_url": "https://huggingface.co/acme/demo-GGUF",
        "favorite": False, "kind": "standard", "ctx": 8192, "ctx_max": 131072,
        "selected_quant": "Q4_K_M", "vision_enabled": False, "supports_vision": False,
        "quantizations": [{
            "quant": "Q4_K_M", "profile": "curated-profile", "hint": "curated",
            "gguf": "demo/Q4_K_M/demo.gguf",
            "files": [{"repo_file": "demo.gguf", "dest": "demo/Q4_K_M/demo.gguf", "size_bytes": 10}],
        }],
        "runtime": mr._new_model_runtime("https://huggingface.co/acme/demo-GGUF"),
    }], "extra_profiles": []}
    saved_json = mr.MODELS_JSON
    try:
        files = [
            {"path": "demo-Q4_K_M.gguf", "size_bytes": 10},
            {"path": "demo-Q8_0.gguf", "size_bytes": 20},
        ]
        monkeypatch.setattr(mr, "fetch_repo_files", lambda repo_id: files)
        res = mr.refresh_quantizations(doc, "demo")
        assert res["ok"], res
        quants = {q["quant"]: q for q in doc["models"][0]["quantizations"]}
        assert quants["Q4_K_M"]["profile"] == "curated-profile"
        assert quants["Q4_K_M"]["hint"] == "curated"
        assert "Q8_0" in quants
        assert quants["Q8_0"]["files"][0]["dest"].startswith("demo/")
    finally:
        monkeypatch.undo()
        mr.MODELS_JSON = saved_json
