"""Curated, provenance-aware wiki cards verified against the textbook index."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from scripts.ontology import load_ontology, ontology_metadata, ontology_sha256
from scripts.text_processing import normalize_term, normalize_yo, tokenize_ru

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WIKI_PATH = ROOT / "data" / "wiki_cards.json"
WIKI_PATH = DEFAULT_WIKI_PATH
WIKI_AUDIT_PATH = ROOT / "data" / "wiki_audit.jsonl"
REQUIRED_CARD_FIELDS = (
    "id",
    "title",
    "aliases",
    "definition",
    "source_pages",
    "quote",
    "ontology_uris",
    "status",
    "verified_by",
    "verified_at",
)
OPTIONAL_CARD_FIELDS = (
    "type",
    "topic",
    "examples",
    "relations",
    "ontology_links",
    "provenance",
    "notes",
)
CONTENT_FIELDS = (
    "title",
    "type",
    "aliases",
    "definition",
    "source_pages",
    "quote",
    "ontology_uris",
    "topic",
    "examples",
    "relations",
)
ALLOWED_STATUSES = {"draft", "verified"}
ALLOWED_CARD_TYPES = ("понятие", "вопрос", "ответ")
DEFAULT_CARD_TYPE = "понятие"
ALLOWED_TARGET_TYPES = {"ontology", "wiki"}
EXERCISE_VERB_RE = re.compile(
    r"\b(?:запишите|напишите|рассчитайте|определите|укажите|вычислите|"
    r"прочитайте|используя|составьте|найдите|сравните|объясните|"
    r"подготовьте|создайте|ответьте|назовите|перечислите|докажите|решите)\b",
    re.IGNORECASE,
)
_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


class WikiValidationError(ValueError):
    """Raised when a wiki card is malformed or not supported by the corpus."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_audit_path(
    cards_path: str | Path | None, audit_path: str | Path | None
) -> Path:
    if audit_path is not None:
        return Path(audit_path)
    if cards_path is not None:
        resolved = Path(cards_path).resolve()
        if resolved != DEFAULT_WIKI_PATH.resolve():
            return resolved.with_name("wiki_audit.jsonl")
    return WIKI_AUDIT_PATH


def append_audit(
    action: str,
    card_id: str,
    actor: str,
    details: dict | None = None,
    *,
    path: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Append one JSONL audit record for an editorial wiki action."""
    target = _resolve_audit_path(path, audit_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": _utc_now(),
        "action": action,
        "card_id": card_id,
        "actor": (actor or "system").strip(),
        "details": details or {},
    }
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_audit(
    path: str | Path | None = None,
    *,
    audit_path: str | Path | None = None,
    limit: int = 200,
) -> list[dict]:
    target = _resolve_audit_path(path, audit_path)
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


def collect_relation_names(
    cards: list[dict], extra: list[str] | None = None
) -> list[str]:
    """Return ordered unique relation names from saved list and card relations."""
    names: list[str] = []
    seen: set[str] = set()
    candidates: list[object] = list(extra or [])
    for card in cards:
        relations = card.get("relations", []) if isinstance(card, dict) else []
        if isinstance(relations, list):
            candidates.extend(
                relation.get("predicate")
                for relation in relations
                if isinstance(relation, dict)
            )
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        name = candidate.strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def load_relation_names(path: str | Path | None = None) -> list[str]:
    """Load the user-extensible list of wiki relation names."""
    cards_path = Path(path) if path else WIKI_PATH
    if not cards_path.is_file():
        return []
    try:
        data = json.loads(cards_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    raw_names = data.get("relation_names", [])
    names = raw_names if isinstance(raw_names, list) else []
    raw_cards = data.get("cards", [])
    cards = (
        [card for card in raw_cards if isinstance(card, dict)]
        if isinstance(raw_cards, list)
        else []
    )
    return collect_relation_names(cards, names)


def card_type(card: dict) -> str:
    """Return the card type; legacy cards without a type are concepts."""
    value = card.get("type")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return DEFAULT_CARD_TYPE


def filter_cards(cards: list[dict], query: str) -> list[dict]:
    """Filter wiki cards by a case-insensitive multi-word search query."""
    terms = normalize_yo(query or "").strip().lower().split()
    if not terms:
        return list(cards)
    matches: list[dict] = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        relations = card.get("relations", [])
        relation_predicates = [
            str(relation.get("predicate", ""))
            for relation in relations
            if isinstance(relation, dict)
        ] if isinstance(relations, list) else []
        parts = [
            str(card.get("id", "")),
            card_type(card),
            str(card.get("title", "")),
            str(card.get("topic", "")),
            str(card.get("definition", "")),
            str(card.get("quote", "")),
            str(card.get("notes", "")),
            " ".join(str(page) for page in card.get("source_pages", []) or []),
            " ".join(
                str(alias) for alias in card.get("aliases", []) or []
            ),
            " ".join(relation_predicates),
        ]
        haystack = normalize_yo(" ".join(parts)).lower()
        if all(term in haystack for term in terms):
            matches.append(card)
    return matches


def slugify_card_id(term: str) -> str:
    value = normalize_yo(term).strip().lower()
    transliterated = "".join(_TRANSLIT.get(char, char) for char in value)
    slug = re.sub(r"[^a-z0-9]+", "-", transliterated).strip("-")
    if not slug:
        slug = "card-" + hashlib.sha1(term.encode("utf-8")).hexdigest()[:8]
    return slug[:64]


def normalize_for_quote(text: str) -> str:
    return " ".join(normalize_yo(text).split()).strip().lower()


def _load_raw(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Wiki cards file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WikiValidationError(f"Could not read wiki cards {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("cards"), list):
        raise WikiValidationError("Wiki cards file must contain a 'cards' list.")
    return data


def load_wiki_cards(path: str | Path | None = None) -> list[dict]:
    cards_path = Path(path) if path else WIKI_PATH
    data = _load_raw(cards_path)
    cards = data["cards"]
    seen: set[str] = set()
    for card in cards:
        if not isinstance(card, dict):
            raise WikiValidationError("Each wiki card must be an object.")
        missing = [field for field in REQUIRED_CARD_FIELDS if field not in card]
        if missing:
            raise WikiValidationError(
                f"Wiki card {card.get('id', '?')} is missing fields: {missing}"
            )
        card_id = card["id"]
        if not isinstance(card_id, str) or not card_id.strip():
            raise WikiValidationError("Wiki card id must be a non-empty string.")
        if card_id in seen:
            raise WikiValidationError(f"Duplicate wiki card id: {card_id}")
        seen.add(card_id)
    return cards


def save_wiki_cards(
    cards: list[dict],
    path: str | Path | None = None,
    *,
    relation_names: list[str] | None = None,
) -> Path:
    cards_path = Path(path) if path else WIKI_PATH
    cards_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if cards_path.is_file():
        try:
            existing = json.loads(cards_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
    if not isinstance(existing, dict):
        existing = {}
    existing_names = relation_names
    if existing_names is None:
        raw_names = existing.get("relation_names", [])
        existing_names = raw_names if isinstance(raw_names, list) else []
    payload = {
        "schema_version": 1,
        "source_pdf": existing.get(
            "source_pdf",
            "учебники/5eb6e10c5b_himija_8_klass_o_s_gabrieljan_2025_g.pdf",
        ),
        "description": existing.get(
            "description",
            "Проверенные администратором карточки wiki с происхождением и цитатами из учебника.",
        ),
        "relation_names": collect_relation_names(cards, existing_names),
        "cards": cards,
    }
    temporary = cards_path.with_name(cards_path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, cards_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return cards_path


def validate_card(
    card: dict,
    ontology=None,
    *,
    known_card_ids: set[str] | None = None,
) -> list[str]:
    """Validate schema, optional fields, ontology URIs and provenance fields."""
    problems: list[str] = []
    card_id = card.get("id", "?")
    if ontology is None:
        ontology = load_ontology()
    for field in REQUIRED_CARD_FIELDS:
        if field not in card:
            problems.append(f"{card_id}: missing field {field}")
    if card.get("status") not in ALLOWED_STATUSES:
        problems.append(f"{card_id}: unsupported status {card.get('status')!r}")
    if "type" in card and card.get("type") not in ALLOWED_CARD_TYPES:
        problems.append(f"{card_id}: unsupported type {card.get('type')!r}")
    if not isinstance(card.get("title"), str) or not card.get("title", "").strip():
        problems.append(f"{card_id}: title must be a non-empty string")
    if not isinstance(card.get("definition"), str) or not card.get("definition", "").strip():
        problems.append(f"{card_id}: definition must be a non-empty string")
    if not isinstance(card.get("quote"), str) or not card.get("quote", "").strip():
        problems.append(f"{card_id}: quote must be a non-empty string")
    aliases = card.get("aliases")
    if not isinstance(aliases, list) or not all(
        isinstance(alias, str) and alias.strip() for alias in aliases
    ):
        problems.append(f"{card_id}: aliases must be a list of non-empty strings")
    pages = card.get("source_pages")
    if (
        not isinstance(pages, list)
        or not pages
        or any(not isinstance(page, int) or isinstance(page, bool) or page < 1 for page in pages)
    ):
        problems.append(f"{card_id}: source_pages must be positive integers")
    uris = card.get("ontology_uris")
    if not isinstance(uris, list) or not all(isinstance(uri, str) for uri in uris):
        problems.append(f"{card_id}: ontology_uris must be a list of strings")
        uris = []
    else:
        unknown = [uri for uri in uris if uri not in ontology.by_uri]
        if unknown:
            problems.append(f"{card_id}: ontology URIs absent from RDF graph: {unknown}")
    if "topic" in card and not isinstance(card["topic"], str):
        problems.append(f"{card_id}: topic must be a string")
    if "notes" in card and not isinstance(card["notes"], str):
        problems.append(f"{card_id}: notes must be a string")
    if "examples" in card:
        examples = card["examples"]
        if not isinstance(examples, list) or not all(
            isinstance(example, str) and example.strip() for example in examples
        ):
            problems.append(f"{card_id}: examples must be a list of non-empty strings")
    if "relations" in card:
        relations = card["relations"]
        if not isinstance(relations, list):
            problems.append(f"{card_id}: relations must be a list")
        else:
            for index, relation in enumerate(relations):
                prefix = f"{card_id}: relation {index}"
                if not isinstance(relation, dict):
                    problems.append(f"{prefix} must be an object")
                    continue
                if not isinstance(relation.get("predicate"), str) or not relation["predicate"].strip():
                    problems.append(f"{prefix} requires a non-empty predicate")
                target = relation.get("target")
                target_type = relation.get("target_type")
                if not isinstance(target, str) or not target.strip():
                    problems.append(f"{prefix} requires a non-empty target")
                if target_type not in ALLOWED_TARGET_TYPES:
                    problems.append(f"{prefix} has unsupported target_type {target_type!r}")
                elif target_type == "ontology" and isinstance(target, str):
                    if target not in ontology.by_uri:
                        problems.append(f"{prefix} target URI absent from RDF graph: {target}")
                elif (
                    target_type == "wiki"
                    and isinstance(target, str)
                    and known_card_ids is not None
                    and target not in known_card_ids
                ):
                    problems.append(f"{prefix} target wiki card not found: {target}")
                if "provenance" in relation and not isinstance(relation["provenance"], dict):
                    problems.append(f"{prefix} provenance must be an object")
    if "ontology_links" in card:
        links = card["ontology_links"]
        if not isinstance(links, list):
            problems.append(f"{card_id}: ontology_links must be a list")
        else:
            link_uris: list[str] = []
            for index, link in enumerate(links):
                prefix = f"{card_id}: ontology_links[{index}]"
                if not isinstance(link, dict):
                    problems.append(f"{prefix} must be an object")
                    continue
                uri = link.get("uri")
                if not isinstance(uri, str) or uri not in ontology.by_uri:
                    problems.append(f"{prefix} URI absent from RDF graph: {uri!r}")
                else:
                    link_uris.append(uri)
                for field in ("source", "ontology_file", "ontology_sha256", "linked_by", "linked_at"):
                    if not isinstance(link.get(field), str) or not link.get(field, "").strip():
                        problems.append(f"{prefix} requires non-empty {field}")
            if uris and sorted(set(link_uris)) != sorted(set(uris)):
                problems.append(
                    f"{card_id}: ontology_links URIs do not match ontology_uris"
                )
    if "provenance" in card:
        provenance = card["provenance"]
        if not isinstance(provenance, dict):
            problems.append(f"{card_id}: provenance must be an object")
        else:
            for field in (
                "source_pdf_sha256",
                "ontology_sha256",
                "collection",
                "index_signature",
                "quote_sha256",
            ):
                if field in provenance and not isinstance(provenance[field], str):
                    problems.append(f"{card_id}: provenance.{field} must be a string")
    if card.get("status") == "verified":
        if not isinstance(card.get("verified_by"), str) or not card.get("verified_by", "").strip():
            problems.append(f"{card_id}: verified card requires verified_by")
        if not isinstance(card.get("verified_at"), str) or not card.get("verified_at", "").strip():
            problems.append(f"{card_id}: verified card requires verified_at")
    return problems


def validate_cards_against_payloads(
    cards: list[dict],
    payloads: list[dict],
    ontology=None,
    *,
    known_card_ids: set[str] | None = None,
) -> list[str]:
    """Check every verified card quote against indexed chunks on its pages."""
    if ontology is None:
        ontology = load_ontology()
    problems: list[str] = []
    if known_card_ids is None:
        known_ids = {
            card.get("id") for card in cards if isinstance(card.get("id"), str)
        }
    else:
        known_ids = set(known_card_ids)
    for card in cards:
        problems.extend(validate_card(card, ontology, known_card_ids=known_ids))
        if card.get("status") != "verified":
            continue
        pages = set(card.get("source_pages", []))
        quote = normalize_for_quote(card.get("quote", ""))
        if not quote:
            continue
        matched_page = False
        for payload in payloads:
            if payload.get("page") not in pages:
                continue
            if quote in normalize_for_quote(payload.get("text", "")):
                matched_page = True
                break
        if not matched_page:
            problems.append(
                f"{card['id']}: quote is not a substring of indexed text on pages {sorted(pages)}"
            )
    return problems


def _lemma_tokens(text: str) -> tuple[str, ...]:
    return tuple(tokenize_ru(text, remove_stopwords=True))


def _question_targets_concept(question: str) -> bool:
    """Return True when the question asks about a concept/definition itself."""
    low = normalize_yo(question).lower()
    if re.search(r"\bчто\s+такое\b", low):
        return True
    if any(
        marker in low
        for marker in (
            "определен",
            "поняти",
            "термин",
            "uri",
            "онтолог",
            "называется",
            "называют",
        )
    ):
        return True
    tokens = tokenize_ru(question, remove_stopwords=True)
    return len(tokens) <= 2


def _card_is_current(card: dict, ontology_sha: str) -> bool:
    """Reject verified cards whose ontology snapshot or quote is stale."""
    provenance = card.get("provenance")
    if not isinstance(provenance, dict) or not provenance:
        # Legacy cards are surfaced by wiki_admin stale/validate; do not hide
        # them silently at query time until an administrator rechecks them.
        return True
    old_ontology = str(provenance.get("ontology_sha256") or "")
    if old_ontology and ontology_sha and old_ontology != ontology_sha:
        return False
    stored_quote = str(provenance.get("quote_sha256") or "")
    if stored_quote and stored_quote != quote_sha256(card.get("quote", "")):
        return False
    return True


def match_verified_cards(
    question: str,
    ontology=None,
    limit: int = 1,
    *,
    wiki_path: str | Path | None = None,
    ontology_path: str | Path | None = None,
) -> list[dict]:
    """Return verified cards whose aliases match the question's main concept."""
    if ontology is None:
        ontology = load_ontology(ontology_path)
    if not _question_targets_concept(question):
        return []
    cards = load_wiki_cards(wiki_path)
    current_ontology_sha = ontology_sha256(ontology_path)
    question_tokens = _lemma_tokens(question)
    if not question_tokens:
        return []
    question_norm = normalize_term(question)
    scored: list[tuple[int, str, dict]] = []
    for card in cards:
        if card.get("status") != "verified":
            continue
        if card_type(card) != DEFAULT_CARD_TYPE:
            continue
        if not _card_is_current(card, current_ontology_sha):
            continue
        candidates = [card["title"], *card.get("aliases", [])]
        best = 0
        for candidate in candidates:
            tokens = _lemma_tokens(candidate)
            if not tokens:
                continue
            width = len(tokens)
            found = False
            for index in range(0, len(question_tokens) - width + 1):
                if question_tokens[index : index + width] != tokens:
                    continue
                # A single generic word must not hijack a specific multi-word
                # concept: "кислота" should not match "серная кислота".
                if width == 1 and index > 0:
                    continue
                found = True
                break
            if found:
                best = max(best, width * 100 + len(normalize_term(candidate)))
        if best:
            scored.append((best, card["id"], card))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [card for _score, _id, card in scored[:limit]]


def _linked_answer_card(question_card: dict, cards: list[dict]) -> dict | None:
    """Return the verified answer card linked to a rubric question card."""
    by_id = {
        card.get("id"): card
        for card in cards
        if isinstance(card, dict) and isinstance(card.get("id"), str)
    }
    relations = question_card.get("relations", [])
    if isinstance(relations, list):
        for relation in relations:
            if not isinstance(relation, dict):
                continue
            if relation.get("predicate") != "ответ":
                continue
            if relation.get("target_type", "wiki") != "wiki":
                continue
            answer = by_id.get(relation.get("target"))
            if answer is not None and card_type(answer) == "ответ":
                return answer
    # Reverse lookup keeps cards usable if the question relation was omitted.
    for card in cards:
        if card_type(card) != "ответ":
            continue
        for relation in card.get("relations", []) or []:
            if not isinstance(relation, dict):
                continue
            if (
                relation.get("predicate") == "вопрос"
                and relation.get("target_type", "wiki") == "wiki"
                and relation.get("target") == question_card.get("id")
            ):
                return card
    return None


def _question_similarity(
    question_tokens: tuple[str, ...], title_tokens: tuple[str, ...]
) -> tuple[float, float, int]:
    """Return (F1, question coverage, overlap) on lemma tokens."""
    if len(question_tokens) < 2 or len(title_tokens) < 2:
        return 0.0, 0.0, 0
    question_counts = Counter(question_tokens)
    title_counts = Counter(title_tokens)
    overlap = sum((question_counts & title_counts).values())
    if overlap < 2:
        return 0.0, 0.0, overlap
    question_total = sum(question_counts.values())
    title_total = sum(title_counts.values())
    coverage = overlap / question_total
    f1 = 2 * overlap / (question_total + title_total)
    if coverage < 0.8 or f1 < 0.3:
        return f1, coverage, overlap
    return f1, coverage, overlap


def match_verified_question_answers(
    question: str,
    ontology=None,
    limit: int = 1,
    *,
    wiki_path: str | Path | None = None,
    ontology_path: str | Path | None = None,
) -> list[dict]:
    """Match a user question to verified textbook rubric question-answer pairs."""
    if ontology is None:
        ontology = load_ontology(ontology_path)
    question_tokens = _lemma_tokens(question)
    if len(question_tokens) < 2:
        return []
    cards = load_wiki_cards(wiki_path)
    current_ontology_sha = ontology_sha256(ontology_path)
    scored: list[tuple[float, float, str, dict, dict]] = []
    for card in cards:
        if card.get("status") != "verified":
            continue
        if card_type(card) != "вопрос":
            continue
        if not _card_is_current(card, current_ontology_sha):
            continue
        title_tokens = _lemma_tokens(str(card.get("title", "")))
        f1, coverage, overlap = _question_similarity(
            question_tokens, title_tokens
        )
        if overlap < 2 or coverage < 0.8 or f1 < 0.3:
            continue
        answer = _linked_answer_card(card, cards)
        if answer is None or answer.get("status") != "verified":
            continue
        if not _card_is_current(answer, current_ontology_sha):
            continue
        scored.append((f1, coverage, str(card.get("id", "")), card, answer))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [
        {"question": question_card, "answer": answer_card}
        for _f1, _coverage, _card_id, question_card, answer_card in scored[:limit]
    ]


def _answer_card_body(definition: str) -> str:
    value = (definition or "").strip()
    if "»:" in value:
        body = value.split("»:", 1)[1].strip()
        if body:
            return body
    return value


def question_answer_to_context_item(question_card: dict, answer_card: dict) -> dict:
    """Convert a verified question-answer pair to one wiki context chunk."""
    answer_pages = sorted(int(page) for page in answer_card["source_pages"])
    question_pages = sorted(
        int(page) for page in question_card.get("source_pages", [])
    )
    pages = sorted(set(answer_pages) | set(question_pages))
    quote_page = answer_pages[0] if answer_pages else pages[0]
    answer_text = _answer_card_body(answer_card["definition"])
    return {
        "page": pages[0],
        "source_pages": pages,
        "chunk_id": f"wiki:{answer_card['id']}",
        "heading": question_card["title"],
        "text": answer_text,
        "source_type": "wiki",
        "ontology_uris": list(
            dict.fromkeys(
                [
                    *question_card.get("ontology_uris", []),
                    *answer_card.get("ontology_uris", []),
                ]
            )
        ),
        "dense_score": 0.0,
        "quotes": [
            {"text": answer_card["quote"].strip(), "page": quote_page},
        ],
        "provenance": {
            "source": "учебник",
            "pages": pages,
            "verified_by": answer_card.get("verified_by", ""),
            "verified_at": answer_card.get("verified_at", ""),
        },
        "wiki_card_id": answer_card["id"],
        "wiki_card_type": "ответ",
        "wiki_question_card_id": question_card["id"],
        "wiki_answer": answer_text,
    }


def card_to_context_item(card: dict) -> dict:
    """Convert a verified wiki card to a context chunk with provenance."""
    pages = sorted(int(page) for page in card["source_pages"])
    return {
        "page": pages[0],
        "source_pages": pages,
        "chunk_id": f"wiki:{card['id']}",
        "heading": card["title"],
        "text": card["definition"].strip(),
        "source_type": "wiki",
        "ontology_uris": list(card.get("ontology_uris", [])),
        "dense_score": 0.0,
        "quotes": [
            {"text": card["quote"].strip(), "page": pages[0]},
        ],
        "provenance": {
            "source": "учебник",
            "pages": pages,
            "verified_by": card.get("verified_by", ""),
            "verified_at": card.get("verified_at", ""),
        },
    }


def build_provenance_context(
    *,
    source_pdf_sha256: str = "",
    ontology_sha256: str = "",
    collection: str = "",
    index_signature: str = "",
) -> dict:
    return {
        "source_pdf_sha256": source_pdf_sha256,
        "ontology_sha256": ontology_sha256,
        "collection": collection,
        "index_signature": index_signature,
    }


def quote_sha256(quote: str) -> str:
    return hashlib.sha256(normalize_for_quote(quote).encode("utf-8")).hexdigest()


def build_ontology_links(
    uris: list[str],
    ontology,
    *,
    actor: str,
    at: str,
    ontology_file: str = "учебники/химия2.ttl",
    ontology_sha: str = "",
    rechecked_by: str = "",
    rechecked_at: str = "",
) -> list[dict]:
    links: list[dict] = []
    for uri in sorted(set(uris)):
        entry = ontology.by_uri.get(uri)
        if entry is None:
            continue
        link = {
            "uri": uri,
            "label": entry.labels[0] if entry.labels else entry.local_name,
            "source": "ontology",
            "ontology_file": ontology_file,
            "ontology_sha256": ontology_sha,
            "linked_by": actor,
            "linked_at": at,
            "provenance": {
                "relation": "wiki_concept_link",
                "ontology_uri": uri,
                "ontology_file": ontology_file,
                "ontology_sha256": ontology_sha,
                "linked_by": actor,
                "linked_at": at,
            },
        }
        if rechecked_by:
            link["rechecked_by"] = rechecked_by
            link["rechecked_at"] = rechecked_at
        links.append(link)
    return links


def build_card_provenance(
    card: dict,
    *,
    context: dict,
    actor: str,
    at: str,
) -> dict:
    provenance = {
        "source_pdf_sha256": context.get("source_pdf_sha256", ""),
        "ontology_sha256": context.get("ontology_sha256", ""),
        "collection": context.get("collection", ""),
        "index_signature": context.get("index_signature", ""),
        "quote_sha256": quote_sha256(card.get("quote", "")),
        "captured_by": actor,
        "captured_at": at,
    }
    return provenance


def _ontology_file_label(ontology_path: str | Path | None = None) -> str:
    if ontology_path is None:
        return "учебники/химия2.ttl"
    path = Path(ontology_path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _split_sentences(text: str) -> list[str]:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return []
    parts = re.split(r"(?<=[.!?…])\s+", normalized)
    return [part.strip() for part in parts if len(part.strip()) >= 20]


def _draft_sentence_score(sentence: str, term: str, payload: dict) -> int:
    low = normalize_yo(sentence).lower()
    term_low = normalize_yo(term).lower()
    score = 0
    if term_low in low:
        score += 4
    else:
        term_tokens = tokenize_ru(term, remove_stopwords=True)
        sentence_tokens = set(tokenize_ru(sentence, remove_stopwords=True))
        if term_tokens and all(token in sentence_tokens for token in term_tokens):
            score += 2
        else:
            return -1
    if re.search(r"[—–-]\s*это\b", low) or " это " in low:
        score += 3
    if "называют" in low or "называется" in low:
        score += 2
    if payload.get("chunk_type") == "definition":
        score += 2
    if 40 <= len(sentence) <= 400:
        score += 1
    if EXERCISE_VERB_RE.search(sentence):
        score -= 5
    return score


def generate_draft_card(
    term: str,
    payloads: list[dict],
    ontology=None,
    *,
    card_id: str | None = None,
    aliases: list[str] | None = None,
    topic: str = "",
    actor: str = "system",
    context: dict | None = None,
    ontology_path: str | Path | None = None,
    path: str | Path | None = None,
    audit_path: str | Path | None = None,
    replace: bool = False,
) -> dict:
    """Create a wiki draft strictly from an indexed textbook sentence.

    The quote is selected deterministically from active payloads and verified
    as a substring before the draft is saved.  Drafts never enter RAG context
    until an administrator verifies/publishes them.
    """
    term = (term or "").strip()
    if not term:
        raise WikiValidationError("Term must not be empty.")
    if ontology is None:
        ontology = load_ontology(ontology_path)
    context = dict(context or {})
    if not context.get("ontology_sha256"):
        context["ontology_sha256"] = ontology_sha256(ontology_path)
    at = _utc_now()
    candidates: list[tuple[int, int, str, dict]] = []
    for payload in payloads:
        text = payload.get("text", "")
        page = payload.get("page")
        if not isinstance(page, int):
            continue
        for sentence in _split_sentences(text):
            score = _draft_sentence_score(sentence, term, payload)
            if score < 0:
                continue
            if normalize_for_quote(sentence) not in normalize_for_quote(text):
                continue
            candidates.append((score, page, sentence, payload))
    if not candidates:
        raise WikiValidationError(
            f"No source sentence with term {term!r} found in active index."
        )
    candidates.sort(key=lambda item: (-item[0], item[1], len(item[2])))
    _score, page, quote, payload = candidates[0]
    uris: list[str] = []
    matched_uri = ontology.uri_for_label(term)
    if matched_uri:
        uris.append(matched_uri)
    for uri in ontology.link_text(quote, max_uris=3):
        if uri not in uris:
            uris.append(uri)
    uris = uris[:3]
    clean_aliases = [alias.strip() for alias in (aliases or [term]) if alias.strip()]
    if term not in clean_aliases:
        clean_aliases.insert(0, term)
    clean_aliases = list(dict.fromkeys(clean_aliases))
    new_id = (card_id or slugify_card_id(term)).strip()
    if not new_id:
        raise WikiValidationError("Card id must not be empty.")
    card = {
        "id": new_id,
        "title": term[0].upper() + term[1:] if term else term,
        "aliases": clean_aliases,
        "definition": quote,
        "source_pages": [page],
        "quote": quote,
        "ontology_uris": sorted(set(uris)),
        "status": "draft",
        "verified_by": "",
        "verified_at": "",
        "topic": topic.strip(),
        "notes": "Черновик сгенерирован из активного индекса; требуется проверка администратором.",
        "ontology_links": build_ontology_links(
            sorted(set(uris)),
            ontology,
            actor=actor,
            at=at,
            ontology_file=_ontology_file_label(ontology_path),
            ontology_sha=context["ontology_sha256"],
        ),
    }
    card["provenance"] = build_card_provenance(
        card, context=context, actor=actor, at=at
    )
    card["provenance"]["source_page"] = page
    problems = validate_card(card, ontology, known_card_ids={new_id})
    if problems:
        raise WikiValidationError("; ".join(problems))
    cards = load_wiki_cards(path) if Path(path or WIKI_PATH).is_file() else []
    existing = next((item for item in cards if item["id"] == new_id), None)
    if existing is not None:
        if existing.get("status") == "verified" and not replace:
            raise WikiValidationError(
                f"Wiki card {new_id!r} is verified; unpublish it or choose another id."
            )
        cards = [item for item in cards if item["id"] != new_id]
    cards.append(card)
    save_wiki_cards(cards, path)
    append_audit(
        "draft_generated",
        new_id,
        actor,
        {
            "term": term,
            "source_pages": [page],
            "quote_sha256": quote_sha256(quote),
            "ontology_uris": card["ontology_uris"],
            "replaced_verified": bool(existing and existing.get("status") == "verified"),
        },
        path=path,
        audit_path=audit_path,
    )
    return card


def _content_field_value(card: dict, field: str):
    """Treat absent optional fields as empty values from edit forms."""
    value = card.get(field)
    if field == "type":
        return card_type(card)
    if field == "topic":
        return value if isinstance(value, str) else ""
    if field in {"examples", "relations"}:
        return value if isinstance(value, list) else []
    return value


def update_card(
    card_id: str,
    updates: dict,
    actor: str,
    *,
    ontology=None,
    ontology_path: str | Path | None = None,
    path: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Edit a card; content edits to a verified card revert it to draft."""
    cards = load_wiki_cards(path)
    ontology = ontology or load_ontology(ontology_path)
    target = next((card for card in cards if card["id"] == card_id), None)
    if target is None:
        raise WikiValidationError(f"Wiki card not found: {card_id}")
    allowed = set(REQUIRED_CARD_FIELDS) | set(OPTIONAL_CARD_FIELDS)
    immutable = {"id", "verified_by", "verified_at"}
    candidate = copy.deepcopy(target)
    for field, value in updates.items():
        if field in immutable:
            continue
        if field not in allowed:
            raise WikiValidationError(f"Unsupported card field: {field}")
        candidate[field] = value
    if not isinstance(candidate.get("ontology_uris"), list):
        candidate["ontology_uris"] = []
    uris = [uri for uri in candidate["ontology_uris"] if isinstance(uri, str)]
    if "topic" in candidate and candidate.get("topic") == "" and "topic" not in target:
        candidate.pop("topic", None)
    if (
        "type" not in target
        and candidate.get("type") == DEFAULT_CARD_TYPE
    ):
        candidate.pop("type", None)
    for field in ("examples", "relations"):
        if field in candidate and candidate.get(field) == [] and field not in target:
            candidate.pop(field, None)
    target_uris = [
        uri for uri in target.get("ontology_uris", []) if isinstance(uri, str)
    ]
    at = _utc_now()
    # Keep ontology link provenance synchronized with the edited URI list.
    if "ontology_links" in candidate and uris != target_uris:
        candidate["ontology_links"] = build_ontology_links(
            uris,
            ontology,
            actor=actor,
            at=at,
            ontology_file=_ontology_file_label(ontology_path),
            ontology_sha=ontology_sha256(ontology_path),
        )
    changed_fields = [
        field
        for field in CONTENT_FIELDS
        if field in allowed
        and _content_field_value(candidate, field)
        != _content_field_value(target, field)
    ]
    if changed_fields and target.get("status") == "verified":
        candidate["status"] = "draft"
        candidate["verified_by"] = ""
        candidate["verified_at"] = ""
        candidate.pop("provenance", None)
        candidate["ontology_links"] = build_ontology_links(
            uris,
            ontology,
            actor=actor,
            at=at,
            ontology_file=_ontology_file_label(ontology_path),
            ontology_sha=ontology_sha256(ontology_path),
        )
        changed_fields.append("status_reverted_to_draft")
    known_ids = {card["id"] for card in cards}
    problems = validate_card(candidate, ontology, known_card_ids=known_ids)
    if problems:
        raise WikiValidationError("; ".join(problems))
    cards = [candidate if card["id"] == card_id else card for card in cards]
    save_wiki_cards(cards, path)
    append_audit(
        "updated",
        card_id,
        actor,
        {
            "changed_fields": changed_fields,
            "previous": copy.deepcopy(target),
            "current_status": candidate.get("status"),
        },
        path=path,
        audit_path=audit_path,
    )
    return candidate


def _derive_context_from_payloads(
    payloads: list[dict] | None, ontology_sha: str
) -> dict:
    context = build_provenance_context(ontology_sha256=ontology_sha)
    if payloads:
        context["source_pdf_sha256"] = payloads[0].get("source_sha256", "")
        context["index_signature"] = payloads[0].get("index_signature", "")
    return context


def verify_card(
    card_id: str,
    verified_by: str,
    path: str | Path | None = None,
    *,
    payloads: list[dict] | None = None,
    ontology=None,
    ontology_path: str | Path | None = None,
    context: dict | None = None,
    actor: str | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Validate and publish (verify) a wiki card with provenance snapshot."""
    if not isinstance(verified_by, str) or not verified_by.strip():
        raise WikiValidationError("verified_by must not be empty.")
    cards = load_wiki_cards(path)
    ontology = ontology or load_ontology(ontology_path)
    target = next((card for card in cards if card["id"] == card_id), None)
    if target is None:
        raise WikiValidationError(f"Wiki card not found: {card_id}")
    actor_name = (actor or verified_by).strip()
    at = date.today().isoformat()
    ontology_sha = ontology_sha256(ontology_path)
    effective_context = dict(
        context or _derive_context_from_payloads(payloads, ontology_sha)
    )
    if not effective_context.get("ontology_sha256"):
        effective_context["ontology_sha256"] = ontology_sha
    candidate = copy.deepcopy(target)
    candidate["status"] = "verified"
    candidate["verified_by"] = verified_by.strip()
    candidate["verified_at"] = at
    candidate["provenance"] = build_card_provenance(
        candidate, context=effective_context, actor=actor_name, at=at
    )
    candidate["ontology_links"] = build_ontology_links(
        list(candidate.get("ontology_uris", [])),
        ontology,
        actor=actor_name,
        at=at,
        ontology_file=_ontology_file_label(ontology_path),
        ontology_sha=effective_context.get("ontology_sha256", ontology_sha),
    )
    known_ids = {card["id"] for card in cards}
    problems = validate_card(candidate, ontology, known_card_ids=known_ids)
    if problems:
        raise WikiValidationError("; ".join(problems))
    if payloads is not None:
        payload_problems = validate_cards_against_payloads(
            [candidate],
            payloads,
            ontology,
            known_card_ids=known_ids,
        )
        if payload_problems:
            raise WikiValidationError("; ".join(payload_problems))
    cards = [candidate if card["id"] == card_id else card for card in cards]
    save_wiki_cards(cards, path)
    append_audit(
        "verified",
        card_id,
        actor_name,
        {
            "verified_by": candidate["verified_by"],
            "verified_at": at,
            "provenance": candidate["provenance"],
            "ontology_uris": candidate.get("ontology_uris", []),
            "previous_status": target.get("status"),
        },
        path=path,
        audit_path=audit_path,
    )
    return candidate


def unpublish_card(
    card_id: str,
    actor: str,
    reason: str = "",
    *,
    path: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    cards = load_wiki_cards(path)
    target = next((card for card in cards if card["id"] == card_id), None)
    if target is None:
        raise WikiValidationError(f"Wiki card not found: {card_id}")
    previous = copy.deepcopy(target)
    target["status"] = "draft"
    target["verified_by"] = ""
    target["verified_at"] = ""
    target.pop("provenance", None)
    save_wiki_cards(cards, path)
    append_audit(
        "unpublished",
        card_id,
        actor,
        {"reason": reason.strip(), "previous": previous},
        path=path,
        audit_path=audit_path,
    )
    return target


def stale_issues(
    card: dict,
    payloads: list[dict],
    ontology,
    context: dict,
) -> list[str]:
    """Return human-readable stale-link issues for one verified card."""
    if card.get("status") != "verified":
        return []
    issues: list[str] = []
    provenance = card.get("provenance")
    if not isinstance(provenance, dict) or not provenance:
        issues.append("provenance snapshot missing (legacy card; run recheck)")
        provenance = {}
    else:
        checks = (
            ("source_pdf_sha256", "source_pdf_sha256", "source PDF changed since verification"),
            ("ontology_sha256", "ontology_sha256", "ontology changed since verification"),
            ("index_signature", "index_signature", "active index signature changed since verification"),
            ("collection", "collection", "active Qdrant collection changed since verification"),
        )
        for field, context_key, message in checks:
            old = provenance.get(field, "")
            new = context.get(context_key, "")
            if old and new and old != new:
                issues.append(message)
            elif not old:
                issues.append(f"provenance snapshot missing {field}")
    uris = card.get("ontology_uris", [])
    unknown = [uri for uri in uris if uri not in ontology.by_uri]
    if unknown:
        issues.append(f"ontology URI absent from RDF graph: {unknown}")
    if uris and not card.get("ontology_links"):
        issues.append("ontology link provenance missing")
    for relation in card.get("relations", []) or []:
        if (
            isinstance(relation, dict)
            and relation.get("target_type") == "ontology"
            and relation.get("target") not in ontology.by_uri
        ):
            issues.append(
                f"relation target URI absent from RDF graph: {relation.get('target')}"
            )
    pages = set(card.get("source_pages", []))
    quote = normalize_for_quote(card.get("quote", ""))
    if quote:
        found = False
        for payload in payloads:
            if payload.get("page") not in pages:
                continue
            if quote in normalize_for_quote(payload.get("text", "")):
                found = True
                break
        if not found:
            issues.append(
                f"quote is not found in active index on pages {sorted(pages)}"
            )
    expected_quote_hash = quote_sha256(card.get("quote", ""))
    stored_hash = provenance.get("quote_sha256")
    if stored_hash and stored_hash != expected_quote_hash:
        issues.append("quote hash differs from provenance snapshot")
    return issues


def stale_report(
    cards: list[dict],
    payloads: list[dict],
    ontology,
    context: dict,
) -> dict[str, list[str]]:
    report: dict[str, list[str]] = {}
    for card in cards:
        issues = stale_issues(card, payloads, ontology, context)
        if issues:
            report[card["id"]] = issues
    return report


def recheck_card(
    card_id: str,
    actor: str,
    payloads: list[dict],
    ontology,
    context: dict,
    *,
    ontology_path: str | Path | None = None,
    path: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Refresh provenance snapshot after confirming quote/URI integrity."""
    cards = load_wiki_cards(path)
    ontology = ontology or load_ontology(ontology_path)
    target = next((card for card in cards if card["id"] == card_id), None)
    if target is None:
        raise WikiValidationError(f"Wiki card not found: {card_id}")
    if target.get("status") != "verified":
        raise WikiValidationError("Only verified cards can be rechecked.")
    known_ids = {card["id"] for card in cards}
    problems = validate_card(target, ontology, known_card_ids=known_ids)
    if problems:
        raise WikiValidationError("; ".join(problems))
    payload_problems = validate_cards_against_payloads(
        [target],
        payloads,
        ontology,
        known_card_ids=known_ids,
    )
    if payload_problems:
        raise WikiValidationError("; ".join(payload_problems))
    # Ensure every ontology URI exists (validate_cards already checks URIs).
    at = _utc_now()
    ontology_sha = context.get("ontology_sha256") or ontology_sha256(ontology_path)
    effective_context = dict(context)
    effective_context["ontology_sha256"] = ontology_sha
    candidate = copy.deepcopy(target)
    previous = copy.deepcopy(target)
    candidate["provenance"] = build_card_provenance(
        candidate, context=effective_context, actor=actor, at=at
    )
    candidate["provenance"]["verified_by"] = target.get("verified_by", "")
    candidate["provenance"]["verified_at"] = target.get("verified_at", "")
    candidate["ontology_links"] = build_ontology_links(
        list(candidate.get("ontology_uris", [])),
        ontology,
        actor=target.get("verified_by", "") or actor,
        at=target.get("verified_at", "") or at[:10],
        ontology_file=_ontology_file_label(ontology_path),
        ontology_sha=ontology_sha,
        rechecked_by=actor,
        rechecked_at=at,
    )
    problems = validate_card(candidate, ontology, known_card_ids=known_ids)
    if problems:
        raise WikiValidationError("; ".join(problems))
    cards = [candidate if card["id"] == card_id else card for card in cards]
    save_wiki_cards(cards, path)
    append_audit(
        "rechecked",
        card_id,
        actor,
        {
            "previous": previous,
            "provenance": candidate["provenance"],
        },
        path=path,
        audit_path=audit_path,
    )
    return candidate


def validate_and_report(
    cards: list[dict],
    payloads: list[dict],
    ontology=None,
    context: dict | None = None,
) -> dict:
    problems = validate_cards_against_payloads(cards, payloads, ontology)
    if context is not None:
        stale = stale_report(cards, payloads, ontology or load_ontology(), context)
    else:
        stale = {}
    return {"problems": problems, "stale": stale}
