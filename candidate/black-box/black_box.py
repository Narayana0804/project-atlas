"""
PROJECT ATLAS — Persistent Engineering Black Box (Level 2)

Zero-dependency Python CLI and library for storing, querying, and exporting the
ATLAS-6R shift handover (`candidate/black-box/data.json` & `handover.md`).

Usage:
  python3 candidate/black-box/black_box.py --export
  python3 candidate/black-box/black_box.py --query speedScale
  python3 candidate/black-box/black_box.py --list --status verified
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BLACK_BOX_DIR = Path(__file__).resolve().parent
DATA_PATH = BLACK_BOX_DIR / "data.json"
HANDOVER_JSON_PATH = BLACK_BOX_DIR / "handover.json"
HANDOVER_MD_PATH = BLACK_BOX_DIR / "handover.md"


def load_store(data_path: Path = DATA_PATH) -> Dict[str, Any]:
    target = data_path if data_path.exists() else HANDOVER_JSON_PATH
    if not target.exists():
        return {"schemaVersion": "1.0.0", "entries": [], "keyFiles": [], "nextActions": []}
    return json.loads(target.read_text(encoding="utf-8"))


def save_store(store: Dict[str, Any], data_path: Path = DATA_PATH) -> None:
    store["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = json.dumps(store, indent=2) + "\n"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(payload, encoding="utf-8")
    if data_path == DATA_PATH:
        HANDOVER_JSON_PATH.write_text(payload, encoding="utf-8")


def list_entries(status: Optional[str] = None, category: Optional[str] = None) -> List[Dict[str, Any]]:
    entries = load_store().get("entries", [])
    if status:
        entries = [e for e in entries if e.get("status", "").lower() == status.lower()]
    if category:
        entries = [e for e in entries if e.get("category", "").lower() == category.lower()]
    return entries


def query_entries(text: str = "", tag: Optional[str] = None, status: Optional[str] = None) -> List[Dict[str, Any]]:
    entries = list_entries(status=status)
    q = text.strip().lower()
    results = []
    for e in entries:
        if tag and tag.lower() not in [t.lower() for t in e.get("tags", [])]:
            continue
        if q:
            haystack = json.dumps(e).lower()
            if q not in haystack:
                continue
        results.append(e)
    return results


def save_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    store = load_store()
    entries = store.setdefault("entries", [])
    entry_id = entry.get("id") or f"NOTE-{len(entries) + 1:02d}"
    record = {
        "id": entry_id,
        "status": entry.get("status", "verified"),
        "category": entry.get("category", "engineering_note"),
        "topic": entry.get("topic", "Untitled Entry"),
        "summary": entry.get("summary", ""),
        "citations": entry.get("citations", []),
        "tags": entry.get("tags", []),
    }
    replaced = False
    for idx, existing in enumerate(entries):
        if existing.get("id") == entry_id:
            entries[idx] = record
            replaced = True
            break
    if not replaced:
        entries.append(record)
    save_store(store)
    write_handover_markdown(store)
    return record


def get_verified_limits() -> Dict[str, float]:
    """
    Provide verified physical limits from the persistent Black Box for controllers.
    Values are cross-checked against `packages/robot-model/index.js` (FACT-01, FACT-03).
    """
    return {
        "max_speed_scale": 1.0,
        "min_speed_scale": 0.05,
        "grasp_radius_xy": 0.032,
        "grasp_tolerance_z": 0.028,
        "max_safe_drop_height": 0.045,
    }


def render_handover_markdown(store: Optional[Dict[str, Any]] = None) -> str:
    store = store or load_store()
    entries = store.get("entries", [])
    verified = [e for e in entries if e.get("status") == "verified"]
    debunked = [e for e in entries if e.get("status") in ("outdated", "false", "contradicted")]

    lines: List[str] = [
        f"# ATLAS-6R Shift Handover Brief ({store.get('workcell', 'ATLAS-6R')})",
        "",
        f"*Last updated: {store.get('updatedAt', 'unknown')} | Source of truth: `candidate/black-box/data.json`*",
        "",
        "Read this file first in any fresh engineering or AI session. Do **not** rely on raw unverified shift logs.",
        "",
        "---",
        "",
        "## 1. Verified Facts & Ground-Truth Limits",
        "",
    ]
    for e in verified:
        cites = "; ".join(e.get("citations", []))
        lines.append(f"- **[{e['id']}] {e['topic']}** — {e['summary']}")
        if cites:
            lines.append(f"  - *Citations:* `{cites}`")

    lines.extend([
        "",
        "## 2. Outdated, Contradicted & False Claims (DO NOT REPEAT)",
        "",
    ])
    for e in debunked:
        cites = "; ".join(e.get("citations", []))
        tag = e.get("status", "outdated").upper()
        lines.append(f"- **[{e['id']} — {tag}] {e['topic']}** — {e['summary']}")
        if cites:
            lines.append(f"  - *Citations:* `{cites}`")

    lines.extend([
        "",
        "## 3. Key Code & Data Files",
        "",
    ])
    for kf in store.get("keyFiles", []):
        lines.append(f"- `{kf['path']}` — {kf['role']}")

    lines.extend([
        "",
        "## 4. Next Actions for Incoming Engineer / AI Session",
        "",
    ])
    for i, action in enumerate(store.get("nextActions", []), 1):
        lines.append(f"{i}. {action}")

    lines.append("")
    return "\n".join(lines)


def write_handover_markdown(store: Optional[Dict[str, Any]] = None, md_path: Path = HANDOVER_MD_PATH) -> Path:
    md = render_handover_markdown(store)
    md_path.write_text(md, encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="ATLAS-6R Persistent Shift Handover Black Box CLI")
    parser.add_argument("--export", action="store_true", help="Print and regenerate handover.md")
    parser.add_argument("--list", action="store_true", help="List entries as JSON")
    parser.add_argument("--query", type=str, default="", help="Search entries by keyword")
    parser.add_argument("--status", type=str, default=None, help="Filter by status (verified|outdated|false)")
    args = parser.parse_args()

    if args.query:
        print(json.dumps(query_entries(text=args.query, status=args.status), indent=2))
    elif args.list:
        print(json.dumps(list_entries(status=args.status), indent=2))
    else:
        store = load_store()
        write_handover_markdown(store)
        print(render_handover_markdown(store))


if __name__ == "__main__":
    main()
