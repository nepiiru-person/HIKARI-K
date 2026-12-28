"""JSON-backed model registry for HIKARI-K.

Model definitions live in ``models.json`` at the project root (override with
``HIKARI_MODELS_JSON``).  No model list is hard-coded in Python: the JSON is
the single source of truth for display metadata, Hugging Face download URLs,
quantizations, saved context / vision / favorite settings, and runtime profile
fields.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


def _models_json_path() -> Path:
    raw = os.environ.get("HIKARI_MODELS_JSON", "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else ROOT / p
    return ROOT / "models.json"


MODELS_JSON = _models_json_path()


@dataclass(frozen=True)
class ModelProfile:
    name: str
    gguf: Path
    ctx: int
    kv: str = "q8_0"
    batch: int = 1024
    ubatch: int = 256
    parallel: int = 1
    load_mode: str = "none"
    checkpoints: int = 0
    cache_ram: int = 0
    license: str = ""
    note: str = ""
    quant: str = ""
    weights_gb: float = 0.0
    url: str = ""
    mmproj: Path | None = None
    kv_layers: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    extra: tuple[str, ...] = ()
    ngl: str = "all"
    server: Path | None = None
    env: tuple[str, ...] = ()
    trim_above_mb: float = 0.0
    hidden: bool = False
    extra_long: tuple[str, ...] = ()
    long_ctx_threshold: int = 0


@dataclass(frozen=True)
class RemoteFile:
    repo_file: str
    dest: str  # relative to MODELS_DIR, POSIX separators
    size_bytes: int = 0
    shared: bool = False


@dataclass(frozen=True)
class CatalogEntry:
    repo_id: str
    files: tuple[RemoteFile, ...]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _root_text() -> str:
    return str(ROOT).replace("\\", "/")


def _resolve_project_path(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    s = str(value).replace("\\", "/")
    if "${ROOT}" in s:
        s = s.replace("${ROOT}", _root_text())
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def _resolve_models_dest(dest: str) -> Path:
    return MODELS_DIR / str(dest).replace("\\", "/")


def _resolve_token(value: Any) -> str:
    s = str(value)
    if "${ROOT}" in s:
        s = s.replace("${ROOT}/", str(ROOT) + os.sep).replace("${ROOT}", str(ROOT))
    return s.replace("/", os.sep)


def _rel_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:  # noqa: BLE001
        return str(path).replace("\\", "/")


def _slug(value: str, fallback: str = "model") -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "").strip()).strip("-._")
    return s or fallback


def auto_profile_name(model_id: str, quant: str) -> str:
    return f"{_slug(model_id)}--{_slug(quant, 'quant')}"


def _new_model_runtime(hf_url: str = "") -> dict:
    return {
        "ctx_max": 131072,
        "kv": "q4_0",
        "batch": 512,
        "ubatch": 128,
        "parallel": 1,
        "load_mode": "mmap",
        "checkpoints": 0,
        "cache_ram": 0,
        "license": "",
        "note": "",
        "quant": "",
        "weights_gb": 0.0,
        "url": hf_url,
        "kv_layers": 0,
        "kv_heads": 0,
        "head_dim": 0,
        "extra": [],
        "ngl": "auto",
        "server": None,
        "env": [],
        "trim_above_mb": 0.0,
        "hidden": False,
        "extra_long": [],
        "long_ctx_threshold": 0,
        "mmproj": None,
        "gguf": "",
    }


# ---------------------------------------------------------------------------
# JSON I/O
# ---------------------------------------------------------------------------
def load_doc() -> dict:
    path = MODELS_JSON
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"version": 1, "models": [], "extra_profiles": []}
    except Exception:  # noqa: BLE001
        return {"version": 1, "models": [], "extra_profiles": []}
    if not isinstance(data, dict):
        return {"version": 1, "models": [], "extra_profiles": []}
    data.setdefault("version", 1)
    data.setdefault("models", [])
    data.setdefault("extra_profiles", [])
    return data


def save_doc(doc: dict) -> None:
    path = MODELS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def find_model(doc: dict, model_id: str, *, include_local: bool = False) -> dict | None:
    for m in doc.get("models", []):
        if m.get("id") == model_id:
            return m
    if include_local:
        for m in local_only_models(doc):
            if m.get("id") == model_id:
                return m
    return None


def all_models(doc: dict) -> list[dict]:
    return list(doc.get("models", [])) + local_only_models(doc)


# ---------------------------------------------------------------------------
# runtime profile construction
# ---------------------------------------------------------------------------
def _profile_from_runtime(
    rt: dict,
    name: str,
    *,
    gguf_dest: str | None = None,
    mmproj_dest: str | None = None,
    quant_override: str | None = None,
) -> ModelProfile:
    if gguf_dest:
        gguf = _resolve_models_dest(gguf_dest)
    else:
        gguf = _resolve_project_path(rt.get("gguf")) or (MODELS_DIR / f"{name}.gguf")
    mmproj_path: Path | None = None
    if mmproj_dest:
        mmproj_path = _resolve_models_dest(mmproj_dest)
    elif rt.get("mmproj"):
        mmproj_path = _resolve_project_path(rt["mmproj"])
    try:
        ctx = int(rt.get("ctx_max") or rt.get("ctx") or 8192)
    except (TypeError, ValueError):
        ctx = 8192
    return ModelProfile(
        name=name,
        gguf=gguf,
        ctx=ctx,
        kv=str(rt.get("kv") or "q4_0"),
        batch=int(rt.get("batch") or 512),
        ubatch=int(rt.get("ubatch") or 128),
        parallel=int(rt.get("parallel") or 1),
        load_mode=str(rt.get("load_mode") or "none"),
        checkpoints=int(rt.get("checkpoints") or 0),
        cache_ram=int(rt.get("cache_ram") or 0),
        license=str(rt.get("license") or ""),
        note=str(rt.get("note") or ""),
        quant=str(rt.get("quant") or quant_override or ""),
        weights_gb=float(rt.get("weights_gb") or 0.0),
        url=str(rt.get("url") or ""),
        mmproj=mmproj_path,
        kv_layers=int(rt.get("kv_layers") or 0),
        kv_heads=int(rt.get("kv_heads") or 0),
        head_dim=int(rt.get("head_dim") or 0),
        extra=tuple(_resolve_token(x) for x in (rt.get("extra") or [])),
        ngl=str(rt.get("ngl") or "all"),
        server=_resolve_project_path(rt.get("server")),
        env=tuple(str(x) for x in (rt.get("env") or [])),
        trim_above_mb=float(rt.get("trim_above_mb") or 0.0),
        hidden=bool(rt.get("hidden", False)),
        extra_long=tuple(_resolve_token(x) for x in (rt.get("extra_long") or [])),
        long_ctx_threshold=int(rt.get("long_ctx_threshold") or 0),
    )


def _catalog_files(files: list[dict], extra_files: list[dict] | None = None) -> tuple[RemoteFile, ...]:
    seen: set[str] = set()
    out: list[RemoteFile] = []
    for item in list(files) + list(extra_files or []):
        dest = str(item.get("dest", "")).replace("\\", "/")
        if not dest or dest in seen:
            continue
        seen.add(dest)
        try:
            size = int(item.get("size_bytes") or 0)
        except (TypeError, ValueError):
            size = 0
        out.append(RemoteFile(
            str(item.get("repo_file") or Path(dest).name),
            dest,
            size,
            bool(item.get("shared", False)),
        ))
    return tuple(out)


def build_runtime(doc: dict) -> tuple[dict[str, ModelProfile], dict[str, CatalogEntry]]:
    profiles: dict[str, ModelProfile] = {}
    catalog: dict[str, CatalogEntry] = {}

    for ep in doc.get("extra_profiles", []) or []:
        name = str(ep.get("profile") or "")
        if not name:
            continue
        rt = ep.get("runtime") or {}
        profiles[name] = _profile_from_runtime(rt, name)
        catalog[name] = CatalogEntry(str(ep.get("repo_id") or ""), _catalog_files(ep.get("files") or []))

    for m in all_models(doc):
        if m.get("kind") == "qwen4" or m.get("virtual"):
            continue
        model_id = str(m.get("id") or "")
        if not model_id:
            continue
        base_rt = dict(m.get("runtime") or {})
        mm = m.get("mmproj") if isinstance(m.get("mmproj"), dict) else None
        supports_vision = bool(m.get("supports_vision") or mm)
        repo_id = repo_id_from_hf_url(str(m.get("hf_url") or "")) or ""
        extra_mm_files = [mm] if (mm and mm.get("dest")) else []
        quants = m.get("quantizations") or []
        for q in quants:
            qname = str(q.get("quant") or "default")
            pname = str(q.get("profile") or auto_profile_name(model_id, qname))
            rt = dict(base_rt)
            rt.update(q.get("runtime") or {})
            # Keep the kind's display quant label available to the profile.
            if not rt.get("quant"):
                rt["quant"] = qname
            files_list = list(q.get("files") or [])
            if m.get("local_only"):
                # local-only model: files are relative to models dir
                pass
            gguf_dest = q.get("gguf")
            if not gguf_dest and files_list:
                gguf_dest = files_list[0].get("dest")
            if not gguf_dest and rt.get("gguf"):
                # project-relative runtime gguf -> models relative if under models/
                rel = str(rt["gguf"]).replace("\\", "/")
                gguf_dest = rel[len("models/"):] if rel.startswith("models/") else rel
            mmproj_dest = None
            if supports_vision:
                if mm and mm.get("dest"):
                    mmproj_dest = str(mm["dest"])
                elif rt.get("mmproj"):
                    rel = str(rt["mmproj"]).replace("\\", "/")
                    if rel.startswith("models/"):
                        mmproj_dest = rel[len("models/"):]
            profiles[pname] = _profile_from_runtime(
                rt, pname, gguf_dest=gguf_dest, mmproj_dest=mmproj_dest, quant_override=qname,
            )
            files = _catalog_files(files_list, extra_mm_files if supports_vision else None)
            catalog[pname] = CatalogEntry(repo_id, files)

    return profiles, catalog


def resolve_model_variant(doc: dict, model_id: str, quant: str | None = None) -> tuple[dict | None, dict | None, str | None]:
    """Return (model entry, quantization entry, runtime profile name)."""
    model = find_model(doc, model_id, include_local=True)
    if model is None:
        return None, None, None
    quants = model.get("quantizations") or []
    if not quants:
        return model, None, None
    qname = quant or model.get("selected_quant")
    chosen = None
    for q in quants:
        if q.get("quant") == qname:
            chosen = q
            break
    if chosen is None:
        chosen = quants[0]
    pname = chosen.get("profile") or auto_profile_name(model.get("id", ""), chosen.get("quant", "default"))
    return model, chosen, str(pname)


def sync_model_selection(doc: dict, model_id: str, profile_name: str, quant: str | None) -> None:
    """Internal helper kept for callers; selection is stored in JSON directly."""
    model = find_model(doc, model_id)
    if model is not None and quant:
        model["selected_quant"] = quant


# ---------------------------------------------------------------------------
# local downloaded models not present in JSON
# ---------------------------------------------------------------------------
_SPLIT_RE = re.compile(r"(-\d{5}-of-\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ\d+(?:_[A-Z0-9]+)*|Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|FP16|FP8|MXFP4|TQ\d+(?:_[A-Z0-9]+)*))(?=$|[-_.])",
    re.IGNORECASE,
)


def derive_quant_label(filename: str) -> str:
    base = Path(str(filename).replace("\\", "/")).name
    base = _SPLIT_RE.sub("", base)
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    matches = list(_QUANT_RE.finditer(base))
    if matches:
        label = matches[-1].group(1)
        # Prefer canonical uppercase quant labels.
        return label.upper()
    return base or "default"


def _referenced_dests(doc: dict) -> set[str]:
    refs: set[str] = set()
    for m in doc.get("models", []) or []:
        for q in m.get("quantizations") or []:
            if q.get("gguf"):
                refs.add(str(q["gguf"]).replace("\\", "/").removeprefix("models/"))
            for f in q.get("files") or []:
                if f.get("dest"):
                    refs.add(str(f["dest"]).replace("\\", "/"))
        mm = m.get("mmproj")
        if isinstance(mm, dict) and mm.get("dest"):
            refs.add(str(mm["dest"]).replace("\\", "/"))
    for ep in doc.get("extra_profiles", []) or []:
        for f in ep.get("files") or []:
            if f.get("dest"):
                refs.add(str(f["dest"]).replace("\\", "/"))
    return refs


def local_only_models(doc: dict, models_dir: Path | None = None) -> list[dict]:
    """Discover downloaded GGUF models that are not listed in models.json."""
    mdir = models_dir or MODELS_DIR
    if not mdir.exists():
        return []
    refs = _referenced_dests(doc)
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in sorted(mdir.rglob("*.gguf")):
        try:
            rel = path.relative_to(mdir).as_posix()
        except ValueError:
            continue
        if rel.startswith("_downloads/"):
            continue
        low_rel = rel.lower()
        if "/mtp/" in f"/{low_rel}" or "/engram/" in f"/{low_rel}" or "/mmproj/" in f"/{low_rel}":
            continue
        if rel in refs:
            continue
        base = path.name
        if "mmproj" in base.lower() or "engram" in base.lower() or "dflash" in base.lower() or "mtp" in base.lower():
            continue
        base_no_split = _SPLIT_RE.sub("", base)
        dir_rel = path.parent.relative_to(mdir).as_posix()
        # shard suffix: group all shards in the same directory by base name
        if _SPLIT_RE.search(base):
            key = (dir_rel, base_no_split)
            groups.setdefault(key, []).append(path)
        else:
            key = (dir_rel, base_no_split)
            if key in groups and any(_SPLIT_RE.search(p.name) for p in groups[key]):
                groups[key].append(path)
            else:
                groups[(dir_rel, base)] = [path]
    out: list[dict] = []
    used_ids: set[str] = {str(m.get("id")) for m in doc.get("models", [])}
    for (dir_rel, base), paths in groups.items():
        paths = sorted(paths, key=lambda p: p.name)
        main = paths[0]
        stem = main.name[:-5] if main.name.lower().endswith(".gguf") else main.name
        quant = derive_quant_label(main.name)
        # short readable id: folder name when informative, else model stem
        folder = Path(dir_rel).name if dir_rel and dir_rel != "." else ""
        cand_id = _slug(folder or stem, "local")
        if cand_id in used_ids:
            cand_id = _slug(f"{cand_id}-{quant}", cand_id)
        base_id = cand_id
        n = 2
        while cand_id in used_ids:
            cand_id = f"{base_id}-{n}"
            n += 1
        used_ids.add(cand_id)
        files = []
        for p in paths:
            try:
                size = p.stat().st_size
                rel = p.relative_to(mdir).as_posix()
            except OSError:
                size = 0
                rel = p.name
            files.append({"repo_file": p.name, "dest": rel, "size_bytes": size})
        out.append({
            "id": cand_id,
            "name": stem,
            "hf_url": "",
            "favorite": False,
            "kind": "standard",
            "ctx": 131072,
            "ctx_max": 131072,
            "selected_quant": quant,
            "vision_enabled": False,
            "supports_vision": False,
            "source": "local",
            "local_only": True,
            "in_json": False,
            "quantizations": [{
                "quant": quant,
                "hint": "ローカル検出",
                "gguf": files[0]["dest"],
                "files": files,
            }],
            "runtime": _new_model_runtime(""),
        })
    return out


# ---------------------------------------------------------------------------
# Hugging Face URL / discovery
# ---------------------------------------------------------------------------
def parse_hf_url(url: str) -> str:
    """Extract ``owner/repo`` from a Hugging Face model URL."""
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("URLが空です")
    m = re.search(r"(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", raw)
    if not m:
        # also accept plain owner/repo
        m2 = re.fullmatch(r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?", raw)
        if not m2:
            raise ValueError("Hugging FaceのモデルURLを入力してください (例: https://huggingface.co/owner/repo)")
        owner, repo = m2.group(1), m2.group(2)
    else:
        owner, repo = m.group(1), m.group(2)
    if not owner or not repo:
        raise ValueError("Hugging FaceのモデルURLが不正です")
    return f"{owner}/{repo}"


def repo_id_from_hf_url(url: str) -> str:
    try:
        return parse_hf_url(url)
    except ValueError:
        return ""


def fetch_repo_files(repo_id: str) -> list[dict]:
    """List files of a Hugging Face repo: [{path, size_bytes}]."""
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        out = []
        for item in api.list_repo_tree(repo_id, recursive=True, expand=False):
            size = getattr(item, "size", None)
            path = getattr(item, "path", None)
            if path is None or size is None:
                continue
            out.append({"path": str(path), "size_bytes": int(size)})
        return out
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Hugging Faceの取得に失敗しました: {exc}") from exc


def _build_quantizations_from_files(files: list[dict], model_id: str, *, existing: list[dict] | None = None) -> tuple[list[dict], dict | None]:
    existing = existing or []
    existing_by_quant = {str(q.get("quant")): q for q in existing}
    ggufs = [f for f in files if str(f.get("path", "")).lower().endswith(".gguf")]
    mmprojs = [f for f in ggufs if "mmproj" in Path(str(f["path"])).name.lower()]
    mains = [f for f in ggufs if "mmproj" not in Path(str(f["path"])).name.lower()]

    groups: dict[tuple[str, str], list[dict]] = {}
    for f in mains:
        p = str(f["path"])
        name = Path(p).name
        base = _SPLIT_RE.sub("", name)
        if not base.lower().endswith(".gguf"):
            base += ".gguf"
        parent = str(Path(p).parent)
        groups.setdefault((parent, base), []).append(f)

    discovered: list[dict] = []
    seen_labels: dict[str, int] = {}
    for (parent, base), items in sorted(groups.items(), key=lambda kv: kv[0][1].lower()):
        items = sorted(items, key=lambda f: Path(str(f["path"])).name)
        label = derive_quant_label(base)
        # Disambiguate identical labels from different directories.
        if label in seen_labels:
            seen_labels[label] += 1
            dirname = Path(parent).name
            label = f"{label}-{dirname}" if dirname and dirname != "." else f"{label}-{seen_labels[label]}"
        else:
            seen_labels[label] = 1
        if label in existing_by_quant:
            # Preserve user's curated entry (profile, existing files, hint).
            continue
        qdir = _slug(label, "quant")
        dest_files = []
        for f in items:
            fname = Path(str(f["path"])).name
            dest_files.append({
                "repo_file": str(f["path"]),
                "dest": f"{_slug(model_id)}/{qdir}/{fname}",
                "size_bytes": int(f.get("size_bytes") or 0),
            })
        main_name = Path(str(items[0]["path"])).name
        q = {
            "quant": label,
            "hint": "",
            "gguf": dest_files[0]["dest"],
            "files": dest_files,
        }
        # Prefix the quant label with the subdirectory when files live in
        # non-root directories so labels stay informative.
        if parent and parent != ".":
            pass
        discovered.append(q)
    # Prefer common useful quantizations first.
    pref = {"Q4_K_M": 0, "Q4_K_XL": 1, "UD-Q4_K_XL": 1, "Q4_0": 2, "Q5_K_M": 3, "Q3_K_M": 4, "IQ2_XXS": 5, "IQ1_S": 6}
    discovered.sort(key=lambda q: (pref.get(q["quant"], 20), q["quant"]))
    merged = list(existing)
    existing_labels = {str(q.get("quant")) for q in merged}
    for q in discovered:
        if q["quant"] not in existing_labels:
            merged.append(q)
            existing_labels.add(q["quant"])
    mmproj_spec = None
    if mmprojs:
        # Prefer F16/BF16 mmproj when several are present.
        def mm_key(f: dict) -> tuple[int, str]:
            name = Path(str(f["path"])).name.lower()
            score = 0 if "f16" in name else (1 if "bf16" in name else 2)
            return (score, name)
        mm = sorted(mmprojs, key=mm_key)[0]
        base = Path(str(mm["path"])).name
        mmproj_spec = {
            "repo_file": str(mm["path"]),
            "dest": f"{_slug(model_id)}/mmproj/{base}",
            "size_bytes": int(mm.get("size_bytes") or 0),
            "shared": True,
        }
    return merged, mmproj_spec


def _unique_model_id(doc: dict, candidate: str) -> str:
    used = {str(m.get("id")) for m in doc.get("models", [])}
    base = _slug(candidate, "model")
    if base not in used:
        return base
    n = 2
    while f"{base}-{n}" in used:
        n += 1
    return f"{base}-{n}"


def add_model_from_url(doc: dict, url: str, model_id: str | None = None, name: str | None = None) -> dict:
    try:
        repo_id = parse_hf_url(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    hf_url = f"https://huggingface.co/{repo_id}"
    repo_name = repo_id.split("/", 1)[1]
    cand_id = _unique_model_id(doc, model_id or repo_name)
    if model_id:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", str(model_id)):
            return {"ok": False, "error": "モデルIDは英数字・._- のみ使用できます"}
        if any(m.get("id") == model_id for m in doc.get("models", [])):
            return {"ok": False, "error": f"モデルIDが既に存在します: {model_id}"}
        cand_id = str(model_id)
    warning = ""
    quants: list[dict] = []
    mmproj_spec = None
    try:
        files = fetch_repo_files(repo_id)
        quants, mmproj_spec = _build_quantizations_from_files(files, cand_id)
    except Exception as exc:  # noqa: BLE001
        warning = str(exc)
    entry = {
        "id": cand_id,
        "name": str(name or repo_name),
        "hf_url": hf_url,
        "favorite": False,
        "kind": "standard",
        "ctx": 131072,
        "ctx_max": 131072,
        "selected_quant": quants[0]["quant"] if quants else "",
        "vision_enabled": False,
        "supports_vision": bool(mmproj_spec),
        "source": "json",
        "quantizations": quants,
        "runtime": _new_model_runtime(hf_url),
    }
    if mmproj_spec:
        entry["mmproj"] = mmproj_spec
    if warning:
        entry["note"] = f"quantization discovery failed: {warning}"
    doc.setdefault("models", []).append(entry)
    out = {"ok": True, "model": entry}
    if warning:
        out["warning"] = warning
    return out


def refresh_quantizations(doc: dict, model_id: str) -> dict:
    model = find_model(doc, model_id)
    if model is None:
        return {"ok": False, "error": f"unknown model: {model_id}"}
    if model.get("kind") == "qwen4":
        return {"ok": False, "error": "Qwen4の量子化はJSONのquantizationsで定義されています"}
    repo_id = repo_id_from_hf_url(str(model.get("hf_url") or ""))
    if not repo_id:
        return {"ok": False, "error": "hf_url が未設定または不正です"}
    try:
        files = fetch_repo_files(repo_id)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    merged, mmproj_spec = _build_quantizations_from_files(
        files, str(model.get("id") or model_id), existing=list(model.get("quantizations") or []),
    )
    model["quantizations"] = merged
    if mmproj_spec:
        model["supports_vision"] = True
        if not model.get("mmproj"):
            model["mmproj"] = mmproj_spec
    if not model.get("selected_quant") or not any(q.get("quant") == model.get("selected_quant") for q in merged):
        model["selected_quant"] = merged[0]["quant"] if merged else ""
    return {"ok": True, "model": model}


def update_model(doc: dict, model_id: str, updates: dict) -> dict:
    model = find_model(doc, model_id)
    if model is None:
        return {"ok": False, "error": f"unknown model: {model_id}"}
    if model.get("local_only"):
        return {"ok": False, "error": "ローカル検出モデルはJSONに存在しません。JSONへ追加してから編集してください"}
    if "new_id" in updates and updates["new_id"] is not None:
        new_id = str(updates["new_id"]).strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]+", new_id):
            return {"ok": False, "error": "モデルIDは英数字・._- のみ使用できます"}
        if new_id != model_id and any(m.get("id") == new_id for m in doc.get("models", [])):
            return {"ok": False, "error": f"モデルIDが既に存在します: {new_id}"}
        model["id"] = new_id
    if "name" in updates and updates["name"] is not None:
        new_name = str(updates["name"]).strip()
        if new_name:
            model["name"] = new_name
    if "hf_url" in updates and updates["hf_url"] is not None:
        raw = str(updates["hf_url"]).strip()
        if raw:
            try:
                repo_id = parse_hf_url(raw)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            model["hf_url"] = f"https://huggingface.co/{repo_id}"
        else:
            model["hf_url"] = ""
    if "favorite" in updates and updates["favorite"] is not None:
        model["favorite"] = bool(updates["favorite"])
    if "vision_enabled" in updates and updates["vision_enabled"] is not None:
        if updates["vision_enabled"] and not model.get("supports_vision"):
            return {"ok": False, "error": "このモデルは画像入力に対応していません"}
        model["vision_enabled"] = bool(updates["vision_enabled"])
    if "quant" in updates and updates["quant"] is not None:
        quant = str(updates["quant"])
        quants = model.get("quantizations") or []
        if not any(q.get("quant") == quant for q in quants):
            return {"ok": False, "error": f"不明な量子化です: {quant}"}
        model["selected_quant"] = quant
    if "ctx" in updates and updates["ctx"] is not None:
        try:
            ctx = int(str(updates["ctx"]).strip())
        except (TypeError, ValueError):
            return {"ok": False, "error": "コンテキスト長は整数で入力してください"}
        try:
            ctx_max = int(model.get("ctx_max") or model.get("runtime", {}).get("ctx_max") or 131072)
        except (TypeError, ValueError):
            ctx_max = 131072
        ctx_min = 4096 if model.get("kind") == "qwen4" else 256
        if ctx < ctx_min or ctx > ctx_max:
            return {"ok": False, "error": f"コンテキスト長は {ctx_min:,}..{ctx_max:,} の範囲で入力してください"}
        model["ctx"] = ctx
    if "ctx_max" in updates and updates["ctx_max"] is not None:
        try:
            ctx_max = int(str(updates["ctx_max"]).strip())
        except (TypeError, ValueError):
            return {"ok": False, "error": "最大コンテキスト長は整数で入力してください"}
        if ctx_max < 256:
            return {"ok": False, "error": "最大コンテキスト長は256以上にしてください"}
        model["ctx_max"] = ctx_max
        rt = model.setdefault("runtime", {})
        rt["ctx_max"] = ctx_max
        if int(model.get("ctx") or 0) > ctx_max:
            model["ctx"] = ctx_max
    return {"ok": True, "model": model}


def delete_model_entry(doc: dict, model_id: str) -> dict:
    models = doc.get("models", [])
    for i, m in enumerate(models):
        if m.get("id") == model_id:
            if m.get("local_only"):
                return {"ok": False, "error": "ローカル検出モデルはJSONに存在しません"}
            removed = models.pop(i)
            return {"ok": True, "removed": removed}
    return {"ok": False, "error": f"unknown model: {model_id}"}


def model_is_local_in_json(doc: dict, model_id: str) -> bool:
    return any(m.get("id") == model_id for m in doc.get("models", []))
