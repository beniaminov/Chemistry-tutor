#!/usr/bin/env python
"""Admin commands and service helpers for the curated wiki/provenance layer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import local_rag as rag  # noqa: E402
from scripts import ontology as ontology_module  # noqa: E402
from scripts import wiki  # noqa: E402


def load_active_index() -> dict:
    """Load active Qdrant payloads and provenance context from local storage."""
    source_sha = rag.content_hash(rag.SOURCE_PDF)
    client = rag.QdrantClient(path=str(rag.QDRANT_PATH))
    try:
        collection_name = rag.resolve_active_collection(client)
        payloads = rag.load_validated_payloads(client, collection_name, source_sha)
    finally:
        client.close()
    ontology_sha = ontology_module.ontology_sha256()
    context = wiki.build_provenance_context(
        source_pdf_sha256=source_sha,
        ontology_sha256=ontology_sha,
        collection=collection_name,
        index_signature=payloads[0].get("index_signature", "") if payloads else "",
    )
    return {
        "payloads": payloads,
        "context": context,
        "collection": collection_name,
        "source_sha256": source_sha,
    }


def load_active_payloads() -> list[dict]:
    return load_active_index()["payloads"]


def validate_against_active_index() -> list[str]:
    cards = wiki.load_wiki_cards()
    return wiki.validate_cards_against_payloads(cards, load_active_payloads())


def validate_state(
    payloads: list[dict], context: dict, ontology=None, cards: list[dict] | None = None
) -> dict:
    if cards is None:
        cards = wiki.load_wiki_cards()
    return wiki.validate_and_report(cards, payloads, ontology, context)


def draft_from_active(
    term: str,
    *,
    card_id: str | None = None,
    aliases: list[str] | None = None,
    topic: str = "",
    actor: str = "admin",
    replace: bool = False,
) -> dict:
    active = load_active_index()
    return wiki.generate_draft_card(
        term,
        active["payloads"],
        ontology_module.load_ontology(),
        card_id=card_id,
        aliases=aliases,
        topic=topic,
        actor=actor,
        context=active["context"],
        replace=replace,
    )


def verify_against_active(card_id: str, actor: str) -> dict:
    active = load_active_index()
    return wiki.verify_card(
        card_id,
        actor,
        payloads=active["payloads"],
        ontology=ontology_module.load_ontology(),
        context=active["context"],
        actor=actor,
    )


def recheck_against_active(card_id: str, actor: str) -> dict:
    active = load_active_index()
    return wiki.recheck_card(
        card_id,
        actor,
        active["payloads"],
        ontology_module.load_ontology(),
        active["context"],
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List wiki cards")
    validate_parser = subparsers.add_parser(
        "validate", help="Validate cards against the RDF ontology and active index"
    )
    validate_parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when stale links are detected",
    )
    stale_parser = subparsers.add_parser(
        "stale", help="Report stale wiki links/provenance against active corpus/ontology"
    )
    stale_parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON"
    )
    draft_parser = subparsers.add_parser(
        "draft", help="Generate a sourced draft card from the active index"
    )
    draft_parser.add_argument("--term", required=True)
    draft_parser.add_argument("--id", dest="card_id")
    draft_parser.add_argument("--aliases", default="", help="Comma-separated aliases")
    draft_parser.add_argument("--topic", default="")
    draft_parser.add_argument("--by", default="admin")
    draft_parser.add_argument("--replace", action="store_true")
    verify_parser = subparsers.add_parser(
        "verify", help="Validate and publish (verify) a wiki card"
    )
    verify_parser.add_argument("card_id")
    verify_parser.add_argument("--by", required=True, help="Verifier name or role")
    unpublish_parser = subparsers.add_parser(
        "unpublish", help="Revert a verified card to draft"
    )
    unpublish_parser.add_argument("card_id")
    unpublish_parser.add_argument("--by", required=True)
    unpublish_parser.add_argument("--reason", default="")
    recheck_parser = subparsers.add_parser(
        "recheck", help="Revalidate a verified card and refresh its provenance snapshot"
    )
    recheck_parser.add_argument("card_id")
    recheck_parser.add_argument("--by", required=True)
    audit_parser = subparsers.add_parser("audit", help="Show recent wiki audit records")
    audit_parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    if args.command == "list":
        active = load_active_index()
        cards = wiki.load_wiki_cards()
        stale = wiki.stale_report(
            cards,
            active["payloads"],
            ontology_module.load_ontology(),
            active["context"],
        )
        for card in cards:
            marker = " STALE" if card["id"] in stale else ""
            print(
                f"{card['id']}: {card['title']} [{card['status']}] "
                f"pages={card['source_pages']} uris={len(card.get('ontology_uris', []))}"
                f"{marker}"
            )
        return
    if args.command == "validate":
        active = load_active_index()
        report = validate_state(active["payloads"], active["context"])
        problems = report["problems"]
        stale = report["stale"]
        if problems:
            print("Wiki validation failed:")
            for problem in problems:
                print(f"- {problem}")
        else:
            print("Wiki validation passed.")
        if stale:
            print("Stale wiki links:")
            for card_id, issues in stale.items():
                for issue in issues:
                    print(f"- {card_id}: {issue}")
        if problems or (args.strict and stale):
            raise SystemExit(1)
        return
    if args.command == "stale":
        active = load_active_index()
        cards = wiki.load_wiki_cards()
        report = wiki.stale_report(
            cards,
            active["payloads"],
            ontology_module.load_ontology(),
            active["context"],
        )
        if args.json:
            import json

            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif report:
            print("Stale wiki links:")
            for card_id, issues in report.items():
                for issue in issues:
                    print(f"- {card_id}: {issue}")
        else:
            print("No stale wiki links.")
        if report:
            raise SystemExit(1)
        return
    if args.command == "draft":
        aliases = [part.strip() for part in args.aliases.split(",") if part.strip()]
        card = draft_from_active(
            args.term,
            card_id=args.card_id,
            aliases=aliases or None,
            topic=args.topic,
            actor=args.by,
            replace=args.replace,
        )
        print(
            f"Draft {card['id']} created: pages={card['source_pages']} "
            f"uris={card['ontology_uris']}"
        )
        print(f"Quote: {card['quote']}")
        return
    if args.command == "verify":
        try:
            card = verify_against_active(args.card_id, args.by)
        except wiki.WikiValidationError as exc:
            print(f"Wiki verification failed: {exc}")
            raise SystemExit(1) from exc
        print(
            f"Verified {card['id']} by {card['verified_by']} "
            f"on {card['verified_at']}."
        )
        return
    if args.command == "unpublish":
        card = wiki.unpublish_card(args.card_id, args.by, args.reason)
        print(f"Unpublished {card['id']} (status={card['status']}).")
        return
    if args.command == "recheck":
        try:
            card = recheck_against_active(args.card_id, args.by)
        except wiki.WikiValidationError as exc:
            print(f"Wiki recheck failed: {exc}")
            raise SystemExit(1) from exc
        print(f"Rechecked {card['id']}; provenance refreshed.")
        return
    if args.command == "audit":
        for entry in wiki.read_audit(limit=args.limit):
            print(
                f"{entry.get('timestamp', '')} {entry.get('action', '')} "
                f"{entry.get('card_id', '')} by {entry.get('actor', '')}"
            )
        return


if __name__ == "__main__":
    main()
