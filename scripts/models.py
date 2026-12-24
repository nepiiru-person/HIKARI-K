"""List, download, and delete models from the HIKARI-K catalog.

Examples:
  python scripts/models.py list
  python scripts/models.py download qwen4-35b-a3b --quant IQ2_XXS
  python scripts/models.py delete qwen4-35b-a3b --quant IQ1_S --yes
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hikari.model_store import (  # noqa: E402
    CATALOG,
    delete_model,
    download_snapshot,
    is_profile_available,
    missing_bytes,
    profile_size_bytes,
    start_download,
)
from hikari.gui import (  # noqa: E402
    QWEN4_FAMILY_NAME,
    QWEN4_VARIANTS,
    qwen4_family_payload,
    resolve_storage_profile,
)
from hikari.profiles import PROFILES  # noqa: E402


def cmd_list(_args: argparse.Namespace) -> int:
    show_all = bool(getattr(_args, "all", False))
    hidden = [n for n, p in PROFILES.items() if getattr(p, "hidden", False)]
    print(f"{'MODEL ID':28} {'STATUS':9} {'SIZE':>8} {'MISSING':>8}  REPO")
    fam = qwen4_family_payload()
    variants = " / ".join(v["quant"] for v in fam["variants"])
    print(
        f"{fam['name']:28} {'local' if fam['available'] else 'missing':9} "
        f"{fam['size_gb']:7.2f}G {fam['missing_gb']:7.2f}G  {fam['repo'] or '(no catalog source)'}"
        f"  [{variants}]"
    )
    for name in sorted(PROFILES):
        p = PROFILES[name]
        if name.startswith(QWEN4_FAMILY_NAME + "-") and not show_all:
            continue
        if getattr(p, "hidden", False) and not show_all:
            continue
        avail = is_profile_available(name)
        entry = CATALOG.get(name)
        repo = entry.repo_id if entry else "(no catalog source)"
        print(
            f"{name:28} {'local' if avail else 'missing':9} "
            f"{profile_size_bytes(name) / 1e9:7.2f}G "
            f"{missing_bytes(name) / 1e9:7.2f}G  {repo}"
        )
    if not show_all:
        qwen4_internal = sum(1 for n in PROFILES if n.startswith(QWEN4_FAMILY_NAME + "-"))
        print(f"(Qwen4の内部バリアント{qwen4_internal}件とhidden {len(hidden)}件は非表示。`models.py list --all` で表示)")
    return 0


def _storage_profile(profile_name: str, quant: str) -> str | None:
    try:
        return resolve_storage_profile(profile_name, quant)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return None


def cmd_download(args: argparse.Namespace) -> int:
    storage = _storage_profile(args.profile, args.quant)
    if storage is None:
        return 1
    display = QWEN4_FAMILY_NAME if args.profile == QWEN4_FAMILY_NAME else None
    res = start_download(storage, display_profile=display)
    if not res.get("ok"):
        print("ERROR:", res.get("error", "download failed"), file=sys.stderr)
        return 1
    last = -1
    while True:
        snap = download_snapshot() or {}
        if snap.get("status") != "downloading":
            if snap.get("status") == "done":
                print(f"\nDone: {args.profile} ({snap.get('total_bytes', 0) / 1e9:.2f} GB)")
                return 0
            print("\nERROR:", snap.get("error", "download failed"), file=sys.stderr)
            return 1
        pct = int(snap.get("pct", 0))
        if pct != last or args.verbose:
            last = pct
            print(
                f"\r{pct:3d}%  {snap.get('bytes', 0) / 1e9:6.2f} / "
                f"{snap.get('total_bytes', 0) / 1e9:6.2f} GB  {snap.get('current_file', '')}",
                end="", flush=True,
            )
        time.sleep(1.0)


def cmd_delete(args: argparse.Namespace) -> int:
    if args.profile not in PROFILES and args.profile != QWEN4_FAMILY_NAME:
        print(f"ERROR: unknown profile {args.profile!r}", file=sys.stderr)
        return 1
    if not args.yes:
        try:
            answer = input(f"Delete {args.profile}? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Cancelled.")
            return 1
    storage = _storage_profile(args.profile, args.quant)
    if storage is None:
        return 1
    res = delete_model(storage)
    if not res.get("ok"):
        print("ERROR:", res.get("error", "delete failed"), file=sys.stderr)
        return 1
    print(f"Deleted {res['path']} (freed {res['freed_gb']:.2f} GB)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="HIKARI-K model manager")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="show profiles, local/missing status and sizes")
    p_list.add_argument("--all", action="store_true", help="include internal Qwen4 variants and hidden benchmark-only profiles")
    p_list.set_defaults(func=cmd_list)
    p_dl = sub.add_parser("download", help="download a profile from Hugging Face")
    p_dl.add_argument("profile")
    p_dl.add_argument("--quant", choices=[v["quant"] for v in QWEN4_VARIANTS],
                      default=QWEN4_VARIANTS[0]["quant"], help="quantization for qwen4-35b-a3b")
    p_dl.add_argument("-v", "--verbose", action="store_true")
    p_dl.set_defaults(func=cmd_download)
    p_del = sub.add_parser("delete", help="delete a local model's primary GGUF")
    p_del.add_argument("profile")
    p_del.add_argument("--quant", choices=[v["quant"] for v in QWEN4_VARIANTS],
                       default=QWEN4_VARIANTS[0]["quant"], help="quantization for qwen4-35b-a3b")
    p_del.add_argument("--yes", action="store_true")
    p_del.set_defaults(func=cmd_delete)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
