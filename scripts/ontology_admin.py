#!/usr/bin/env python
"""Controlled ontology validation, version snapshots and audit history."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from rdflib import Graph, RDFS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import ontology as ontology_module  # noqa: E402

ONTOLOGY_PATH = ontology_module.ONTOLOGY_PATH
VERSIONS_DIR = ROOT / "data" / "ontology_versions"
VERSION_INDEX_FILE = "index.json"
ONTOLOGY_AUDIT_PATH = ROOT / "data" / "ontology_audit.jsonl"


class OntologyValidationError(ValueError):
    """Raised when edited ontology text fails Turtle/semantic validation."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_ttl_text(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return ["Ontology text is empty."]
    try:
        graph = Graph().parse(data=text, format="turtle")
    except Exception as exc:  # rdflib raises multiple parser exception types
        return [f"Ontology Turtle parse error: {exc}"]
    problems: list[str] = []
    labelled = [
        subject
        for subject in set(graph.subjects(RDFS.label, None))
        if str(subject).startswith("http")
    ]
    if not labelled:
        problems.append("Ontology has no labelled http(s) resources.")
    for subject in labelled:
        uri = str(subject)
        if "#" in uri and not uri.rsplit("#", 1)[-1].strip():
            problems.append(f"Empty local name in URI: {uri}")
    return problems


def _resolve_paths(path, versions_dir, audit_path) -> tuple[Path, Path, Path]:
    return (
        Path(path) if path else ONTOLOGY_PATH,
        Path(versions_dir) if versions_dir else VERSIONS_DIR,
        Path(audit_path) if audit_path else ONTOLOGY_AUDIT_PATH,
    )


def _index_path(versions_dir: Path) -> Path:
    return versions_dir / VERSION_INDEX_FILE


def read_versions(versions_dir: str | Path | None = None) -> list[dict]:
    directory = Path(versions_dir) if versions_dir else VERSIONS_DIR
    index_path = _index_path(directory)
    if not index_path.is_file():
        return []
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    entries = data.get("versions", []) if isinstance(data, dict) else []
    return [entry for entry in entries if isinstance(entry, dict)]


def _write_versions(entries: list[dict], versions_dir: Path) -> None:
    versions_dir.mkdir(parents=True, exist_ok=True)
    index_path = _index_path(versions_dir)
    temporary = index_path.with_name(index_path.name + ".tmp")
    payload = {"schema_version": 1, "versions": entries}
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, index_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _store_version(
    text: str,
    sha256: str,
    *,
    actor: str,
    note: str,
    versions_dir: Path,
    created_at: str | None = None,
) -> dict:
    entries = read_versions(versions_dir)
    existing = next((item for item in entries if item.get("sha256") == sha256), None)
    if existing is not None:
        return existing
    timestamp = created_at or _utc_now()
    compact = timestamp.replace("-", "").replace(":", "").replace("+0000", "Z")
    version_id = f"{compact}-{sha256[:12]}"
    filename = f"{version_id}.ttl"
    versions_dir.mkdir(parents=True, exist_ok=True)
    target = versions_dir / filename
    target.write_text(text, encoding="utf-8", newline="\n")
    entry = {
        "version_id": version_id,
        "filename": filename,
        "sha256": sha256,
        "size": len(text.encode("utf-8")),
        "created_at": timestamp,
        "actor": actor,
        "note": note,
    }
    entries.append(entry)
    _write_versions(entries, versions_dir)
    return entry


def append_audit(
    action: str,
    actor: str,
    details: dict | None = None,
    *,
    audit_path: str | Path | None = None,
) -> dict:
    target = Path(audit_path) if audit_path else ONTOLOGY_AUDIT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": _utc_now(),
        "action": action,
        "actor": (actor or "system").strip(),
        "details": details or {},
    }
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_audit(
    limit: int = 200, *, audit_path: str | Path | None = None
) -> list[dict]:
    target = Path(audit_path) if audit_path else ONTOLOGY_AUDIT_PATH
    if not target.is_file():
        return []
    entries: list[dict] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            entries.append(item)
    return entries[-limit:]


def snapshot_current(
    actor: str,
    *,
    note: str = "Текущая версия онтологии",
    path: str | Path | None = None,
    versions_dir: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    ontology_path, versions, _audit = _resolve_paths(path, versions_dir, audit_path)
    if not ontology_path.is_file():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
    text = ontology_path.read_text(encoding="utf-8")
    problems = validate_ttl_text(text)
    if problems:
        raise OntologyValidationError("; ".join(problems))
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    entry = _store_version(
        text, sha, actor=actor, note=note, versions_dir=versions
    )
    append_audit(
        "snapshot",
        actor,
        {"version_id": entry["version_id"], "sha256": sha, "note": note},
        audit_path=_audit,
    )
    return entry


def save_ontology_text(
    text: str,
    actor: str,
    *,
    note: str = "",
    path: str | Path | None = None,
    versions_dir: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Validate, snapshot previous/new versions, and atomically replace TTL."""
    if not isinstance(actor, str) or not actor.strip():
        raise OntologyValidationError("Actor must not be empty.")
    problems = validate_ttl_text(text)
    if problems:
        raise OntologyValidationError("; ".join(problems))
    ontology_path, versions, audit_file = _resolve_paths(
        path, versions_dir, audit_path
    )
    before_sha = ""
    if ontology_path.is_file():
        previous_text = ontology_path.read_text(encoding="utf-8")
        before_sha = hashlib.sha256(previous_text.encode("utf-8")).hexdigest()
        previous_problems = validate_ttl_text(previous_text)
        if not previous_problems:
            _store_version(
                previous_text,
                before_sha,
                actor="system",
                note="Снимок перед редактированием",
                versions_dir=versions,
            )
    new_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    ontology_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = ontology_path.with_name(ontology_path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, ontology_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    ontology_module.clear_cache()
    entry = _store_version(
        text, new_sha, actor=actor.strip(), note=note, versions_dir=versions
    )
    append_audit(
        "updated",
        actor,
        {
            "before_sha256": before_sha,
            "after_sha256": new_sha,
            "version_id": entry["version_id"],
            "note": note,
            "changed": before_sha != new_sha,
        },
        audit_path=audit_file,
    )
    return {
        **entry,
        "before_sha256": before_sha,
        "after_sha256": new_sha,
        "changed": before_sha != new_sha,
    }


def restore_ontology_version(
    version_id: str,
    actor: str,
    *,
    note: str = "",
    path: str | Path | None = None,
    versions_dir: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    ontology_path, versions, audit_file = _resolve_paths(
        path, versions_dir, audit_path
    )
    entry = next(
        (item for item in read_versions(versions) if item.get("version_id") == version_id),
        None,
    )
    if entry is None:
        raise OntologyValidationError(f"Ontology version not found: {version_id}")
    version_path = versions / entry.get("filename", "")
    if not version_path.is_file():
        raise OntologyValidationError(
            f"Ontology version file is missing: {version_path}"
        )
    text = version_path.read_text(encoding="utf-8")
    result = save_ontology_text(
        text,
        actor,
        note=note or f"Восстановление версии {version_id}",
        path=ontology_path,
        versions_dir=versions,
        audit_path=audit_file,
    )
    append_audit(
        "restored",
        actor,
        {"restored_version_id": version_id, "after_sha256": result["after_sha256"]},
        audit_path=audit_file,
    )
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate", help="Validate the ontology file")
    subparsers.add_parser("history", help="List stored ontology versions")
    snapshot_parser = subparsers.add_parser("snapshot", help="Store current ontology version")
    snapshot_parser.add_argument("--by", default="admin")
    snapshot_parser.add_argument("--note", default="")
    save_parser = subparsers.add_parser("save", help="Validate and save ontology from file")
    save_parser.add_argument("file")
    save_parser.add_argument("--by", required=True)
    save_parser.add_argument("--note", default="")
    restore_parser = subparsers.add_parser("restore", help="Restore a stored version")
    restore_parser.add_argument("version_id")
    restore_parser.add_argument("--by", required=True)
    restore_parser.add_argument("--note", default="")
    audit_parser = subparsers.add_parser("audit", help="Show ontology audit records")
    audit_parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    if args.command == "validate":
        problems = ontology_module.validate_ontology_file()
        if problems:
            print("Ontology validation failed:")
            for problem in problems:
                print(f"- {problem}")
            raise SystemExit(1)
        metadata = ontology_module.ontology_metadata()
        print(
            f"Ontology validation passed: {metadata['entries']} labelled entries, "
            f"{metadata['triples']} triples, SHA-256 {metadata['sha256'][:12]}."
        )
        return
    if args.command == "history":
        versions = read_versions()
        if not versions:
            print("No stored ontology versions.")
            return
        for entry in versions:
            print(
                f"{entry.get('version_id')} {entry.get('sha256', '')[:12]} "
                f"{entry.get('created_at')} by {entry.get('actor')} — {entry.get('note')}"
            )
        return
    if args.command == "snapshot":
        entry = snapshot_current(args.by, note=args.note or "Текущая версия онтологии")
        print(f"Stored ontology version {entry['version_id']}.")
        return
    if args.command == "save":
        text = Path(args.file).read_text(encoding="utf-8")
        try:
            result = save_ontology_text(text, args.by, note=args.note)
        except OntologyValidationError as exc:
            print(f"Ontology save failed: {exc}")
            raise SystemExit(1) from exc
        print(
            f"Ontology saved: version {result['version_id']} "
            f"changed={result['changed']}."
        )
        return
    if args.command == "restore":
        try:
            result = restore_ontology_version(
                args.version_id, args.by, note=args.note
            )
        except OntologyValidationError as exc:
            print(f"Ontology restore failed: {exc}")
            raise SystemExit(1) from exc
        print(f"Restored version {args.version_id}; current {result['after_sha256'][:12]}.")
        return
    if args.command == "audit":
        for entry in read_audit(limit=args.limit):
            details = entry.get("details", {})
            print(
                f"{entry.get('timestamp')} {entry.get('action')} by "
                f"{entry.get('actor')} {details.get('note', '')}"
            )
        return


if __name__ == "__main__":
    main()
