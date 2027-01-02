"""Deterministic fast-path router for exact chemistry questions.

The router handles a narrow, high-confidence set of queries before embeddings,
Qdrant, reranking or any LLM are loaded:

* balancing a reaction when a verified wiki card carries the matching textbook
  equation;
* exact matches against verified textbook question-answer wiki cards;
* exact definitions from verified concept wiki cards;
* a small set of exact ontology facts for named individuals (classification,
  elemental composition, element properties, formula and name).

Anything uncertain returns ``None`` so the normal RAG pipeline can answer it.
"""

from __future__ import annotations

import re
from collections import deque
from decimal import Decimal
from math import gcd
from typing import Any, Callable

from rdflib import OWL, RDF, RDFS, URIRef

from scripts import chemical_reasoning as chemistry
from scripts import wiki as wiki_module
from scripts.derivation import (
    build_derivation,
    computation_source,
    derivation_source,
    make_step,
    ontology_source,
    rule_source,
    textbook_source,
    zommer_source,
)
from scripts.ontology import (
    CHEM,
    _alias_variants,
    _load_graph,
    load_ontology,
    ontology_sha256,
)
from scripts.text_processing import lemmatize_token, normalize_yo

_DEFINITION_INTENT_RE = re.compile(
    r"(?:"
    r"\bчто\s+такое\b|"
    r"\bчто\s+называ(?:ют|ется)\b|"
    r"\bчто\s+понима(?:ют|ется)\s+под\b|"
    r"\bдайте\s+определение\b|"
    r"\bдайте\s+определение\s+понят|"
    r"\bопределение\s+(?:понятия|термина)\b|"
    r"\bчто\s+означает\b"
    r")",
    re.IGNORECASE,
)

_BALANCE_MARKERS = (
    "уравня",
    "сбалансир",
    "баланс",
    "расстав",
    "проверь",
)

_COMPOSITION_RE = re.compile(
    r"(?:"
    r"из\s+каких\s+(?:химических\s+)?элемент\w*\s+состоит|"
    r"какие\s+(?:химические\s+)?элемент\w*\s+(?:входят|содержатся|есть)|"
    r"элементн\w*\s+состав|"
    r"из\s+чего\s+состоит"
    r")",
    re.IGNORECASE,
)

_CLASSIFY_OPEN_RE = re.compile(
    r"(?:"
    r"к\s+какому\s+(?:классу|типу|группе)(?:\s+веществ)?\s+(?:относится|принадлежит)|"
    r"какой\s+(?:это\s+)?класс|"
    r"каков\s+класс|"
    r"что\s+за\s+класс|"
    r"к\s+какому\s+классу\s+веществ"
    r")",
    re.IGNORECASE,
)

_CLASSIFY_YESNO_MARKERS = (
    "является ли",
    "относится ли",
    "принадлежит ли",
    "считается ли",
    "верно ли",
    "можно ли отнести",
)

_FORMULA_RE = re.compile(r"\bформул(?:а|ы|у|е|ой|ою)?\b", re.IGNORECASE)
_NAME_RE = re.compile(
    r"(?:как\s+называется|каково\s+название|название\s+(?:вещества|соединения)|"
    r"назовите\s+(?:вещество|соединение))",
    re.IGNORECASE,
)
_FORMULA_OR_NAME_BLOCK_RE = re.compile(
    r"(?:"
    r"\bполучени\w*|\bполучают\b|\bполучить\b|\bсинтез\w*|"
    r"\bреакц\w*|\bвзаимодейств\w*|\bреагир\w*|\bуравнен\w*|"
    r"\bсуществу(?:ет|ют)\b|\bесть\s+ли\b|\bсодержащ\w*|"
    r"\bсодержит\b|\bсодержат\b|\bкласс\w*|"
    r"\bкакие\b|\bкаких\b|\bсколько\b|\bперечисли\w*"
    r")",
    re.IGNORECASE,
)
_FORMULA_PLURAL_RE = re.compile(r"\bформул(?:ы|ах|ами)\b", re.IGNORECASE)
_FORMULA_SINGULAR_QUESTION_RE = re.compile(
    r"\b(?:какая|какую|какова|чему\s+равна)\s+формула\b", re.IGNORECASE
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_pages(raw: Any) -> list[int]:
    if not isinstance(raw, list):
        return []
    return sorted(
        {
            page
            for page in raw
            if _is_int(page) and page >= 1
        }
    )


def _local_name(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    return uri.rstrip("/").rsplit("/", 1)[-1]


def _label_for(uri: str, graph, ontology) -> str:
    entry = ontology.by_uri.get(uri)
    if entry is not None and entry.labels:
        return entry.labels[0]
    label = next(iter(graph.objects(URIRef(uri), RDFS.label)), None)
    if label is not None and str(label).strip():
        return str(label)
    return _local_name(uri)


def _individual_uris(graph) -> set[str]:
    return {
        str(subject)
        for subject in graph.subjects(RDF.type, OWL.NamedIndividual)
        if isinstance(subject, URIRef)
    }


def _class_uris(graph) -> set[str]:
    return {
        str(subject)
        for subject in graph.subjects(RDF.type, OWL.Class)
        if isinstance(subject, URIRef)
    }


def _types_of(graph, uri: str) -> list[str]:
    subject = URIRef(uri)
    return sorted(
        {
            str(obj)
            for obj in graph.objects(subject, RDF.type)
            if isinstance(obj, URIRef) and obj != OWL.NamedIndividual
        }
    )


def _superclasses(graph, class_uri: str) -> list[str]:
    """Return all transitive non-blank superclasses in breadth-first order."""
    start = URIRef(class_uri)
    queue: deque[str] = deque()
    seen: set[str] = {class_uri}
    result: list[str] = []
    for parent in graph.objects(start, RDFS.subClassOf):
        if isinstance(parent, URIRef) and str(parent) not in seen:
            seen.add(str(parent))
            queue.append(str(parent))
    while queue:
        current = queue.popleft()
        result.append(current)
        for parent in graph.objects(URIRef(current), RDFS.subClassOf):
            if isinstance(parent, URIRef) and str(parent) not in seen:
                seen.add(str(parent))
                queue.append(str(parent))
    return result


def _ancestor_chain(graph, class_uri: str) -> list[str]:
    chain = [class_uri]
    seen = {class_uri}
    current = class_uri
    while True:
        parents = [
            str(parent)
            for parent in graph.objects(URIRef(current), RDFS.subClassOf)
            if isinstance(parent, URIRef) and str(parent) not in seen
        ]
        if not parents:
            break
        parents.sort(
            key=lambda uri: (
                0 if next(iter(graph.objects(URIRef(uri), RDFS.label)), None) is not None else 1,
                uri,
            )
        )
        current = parents[0]
        seen.add(current)
        chain.append(current)
    return chain


def _subclass_path(graph, start: str, target: str) -> list[str] | None:
    if start == target:
        return [start]
    queue: deque[list[str]] = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        current = path[-1]
        for parent in graph.objects(URIRef(current), RDFS.subClassOf):
            if not isinstance(parent, URIRef):
                continue
            parent_uri = str(parent)
            if parent_uri in seen:
                continue
            next_path = [*path, parent_uri]
            if parent_uri == target:
                return next_path
            seen.add(parent_uri)
            queue.append(next_path)
    return None


def _ranked_alias_matches(
    question: str,
    ontology,
    allowed_uris: set[str],
    *,
    predicate: Callable[[str], bool] | None = None,
):
    matches = ontology.match_text(question, max_matches=50)
    filtered = [
        match
        for match in matches
        if match.uri in allowed_uris
        and (predicate is None or predicate(match.uri))
    ]
    if not filtered:
        return []
    max_alias_length = max(len(str(match.matched_alias).strip()) for match in filtered)
    best = [
        match
        for match in filtered
        if len(str(match.matched_alias).strip()) == max_alias_length
    ]
    unique: dict[str, Any] = {}
    for match in best:
        unique.setdefault(match.uri, match)
    # Different individuals with equally specific aliases are ambiguous; leave
    # the question to the normal RAG pipeline instead of guessing.
    if len(unique) != 1:
        return []
    return list(unique.values())


def _local_formula_matches(
    question: str,
    ontology,
    individuals: set[str],
    *,
    predicate: Callable[[str], bool] | None = None,
) -> list[str]:
    """Find exact formula local names such as CaO/NaCl that have no digits.

    ``OntologyIndex`` deliberately adds only digit-bearing or short uppercase
    local names as aliases.  For the fast path an exact standalone formula is
    still a safe, high-confidence match.
    """
    candidates = sorted(individuals)
    if predicate is not None:
        candidates = [uri for uri in candidates if predicate(uri)]
    compact_question = re.sub(r"[()]", "", question)
    found: list[str] = []
    for text in (question, compact_question):
        spans: list[tuple[int, int, str]] = []
        for uri in candidates:
            entry = ontology.by_uri.get(uri)
            local = entry.local_name if entry is not None else _local_name(uri)
            names = [local]
            if entry is not None and not entry.is_rule:
                formula = _ontology_entry_formula(entry)
                if formula is not None and formula != local:
                    names.append(formula)
            for name in names:
                if len(name) < 2 or not re.fullmatch(
                    r"[A-Z][A-Za-z0-9_()]*", name
                ):
                    continue
                pattern = re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])"
                )
                for match in pattern.finditer(text):
                    spans.append((match.start(), match.end(), uri))
        for start, end, uri in spans:
            contained = any(
                other_uri != uri
                and other_start <= start
                and end <= other_end
                and (other_end - other_start) > (end - start)
                for other_start, other_end, other_uri in spans
            )
            if not contained and uri not in found:
                found.append(uri)
    return found


def _best_individual(
    question: str,
    ontology,
    individuals: set[str],
    *,
    predicate: Callable[[str], bool] | None = None,
) -> str | None:
    local_matches = _local_formula_matches(
        question, ontology, individuals, predicate=predicate
    )
    if len(local_matches) == 1:
        return local_matches[0]
    if len(local_matches) > 1:
        return None
    matches = _ranked_alias_matches(
        question, ontology, individuals, predicate=predicate
    )
    if matches:
        return matches[0].uri
    return _best_stemic_individual(
        question, ontology, individuals, predicate=predicate
    )


_CLASS_TOKEN_RE = re.compile(r"[a-zа-я0-9]+")
_CLASS_STEM_ENDINGS_RE = re.compile(
    r"(?:иями|ями|ами|ого|его|ому|ему|ыми|ими|ых|их|ый|ий|ой|ая|яя|"
    r"ое|ее|ые|ие|ую|юю|ом|ем|ам|ям|ах|ях|а|я|ы|и|у|ю|е|о|ь)$"
)


def _class_token_stem(token: str) -> str:
    lemma = lemmatize_token(normalize_yo(token).lower())
    stem = _CLASS_STEM_ENDINGS_RE.sub("", lemma)
    return stem or lemma


def _class_tokens(text: str) -> list[str]:
    return [
        _class_token_stem(token)
        for token in _CLASS_TOKEN_RE.findall(normalize_yo(text).lower())
    ]


def _best_class(question: str, graph, ontology, classes: set[str]) -> str | None:
    """Match a class label even when the question uses an inflected form."""
    question_tokens = _class_tokens(question)
    if not question_tokens:
        return None
    candidates: list[tuple[int, int, str]] = []
    for uri in classes:
        entry = ontology.by_uri.get(uri)
        labels: list[str] = []
        if entry is not None:
            labels.extend(entry.labels)
            labels.extend(entry.alt_labels)
        label = next(iter(graph.objects(URIRef(uri), RDFS.label)), None)
        if label is not None:
            labels.append(str(label))
        for label_text in dict.fromkeys(labels):
            for variant in _alias_variants(label_text):
                label_tokens = _class_tokens(variant)
                width = len(label_tokens)
                if not width or width > len(question_tokens):
                    continue
                found = any(
                    question_tokens[index : index + width] == label_tokens
                    for index in range(len(question_tokens) - width + 1)
                )
                if found:
                    candidates.append((width, len(variant), uri))
                    break
    if not candidates:
        return None
    best_width = max(item[0] for item in candidates)
    best_by_uri = {
        uri: max(chars for width, chars, candidate_uri in candidates
                 if width == best_width and candidate_uri == uri)
        for width, _chars, uri in candidates
        if width == best_width
    }
    max_chars = max(best_by_uri.values())
    winners = [
        uri for uri, chars in best_by_uri.items() if chars == max_chars
    ]
    if len(winners) != 1:
        return None
    return winners[0]


def _valid_ontology_uris(raw: Any, ontology) -> list[str]:
    if not isinstance(raw, list):
        return []
    result: list[str] = []
    for uri in raw:
        if isinstance(uri, str) and uri in ontology.by_uri and uri not in result:
            result.append(uri)
    return result


def _entry_source_fields(uri: str, ontology) -> dict | None:
    """Return available annotated page/quote pairs for an ontology resource."""
    entry = ontology.by_uri.get(uri)
    if entry is None:
        return None
    fields: dict[str, object] = {}
    if entry.textbook_page and entry.textbook_quote:
        fields["textbook_page"] = entry.textbook_page
        fields["textbook_quote"] = entry.textbook_quote
    if entry.zommer_page and entry.zommer_quote:
        fields["zommer_page"] = entry.zommer_page
        fields["zommer_quote"] = entry.zommer_quote
    return fields or None


def _entry_annotation_kwargs(uri: str, ontology) -> dict:
    fields = _entry_source_fields(uri, ontology)
    return fields or {}


def _citation_steps(uri: str, ontology, *, context: str = "") -> list[dict]:
    entry = ontology.by_uri.get(uri)
    fields = _entry_source_fields(uri, ontology)
    if entry is None or fields is None:
        return []
    label = entry.labels[0] if entry.labels else entry.local_name
    prefix = f" ({context})" if context else ""
    local = entry.local_name
    steps: list[dict] = []
    if fields.get("textbook_page"):
        steps.append(
            make_step(
                "quote",
                (
                    f"Учебник 8 класса, с. {fields['textbook_page']}"
                    f"{prefix} ({label}): «{fields['textbook_quote']}»."
                ),
                textbook_source(
                    fields["textbook_page"],
                    fields["textbook_quote"],
                    chunk_id=f"ontology:{local}:textbook",
                ),
            )
        )
    if fields.get("zommer_page"):
        steps.append(
            make_step(
                "quote",
                (
                    f"Книга Зоммера, с. {fields['zommer_page']}"
                    f"{prefix} ({label}): «{fields['zommer_quote']}»."
                ),
                zommer_source(
                    fields["zommer_page"],
                    fields["zommer_quote"],
                    chunk_id=f"ontology:{local}:zommer",
                ),
            )
        )
    return steps


def _rule_evidence_steps(rule_uri: str, ontology) -> list[dict]:
    """Return available-book quote steps and the explicit ontology rule step."""
    entry = ontology.by_uri.get(rule_uri)
    fields = _entry_source_fields(rule_uri, ontology)
    if entry is None or fields is None:
        return []
    label = entry.labels[0] if entry.labels else entry.local_name
    steps = _citation_steps(rule_uri, ontology, context="правило вывода")
    steps.append(
        make_step(
            "rule",
            (
                f"Применяется правило вывода онтологии «{label}»: "
                f"{entry.rule_premise} → {entry.rule_conclusion}"
            ),
            rule_source(
                entry.local_name,
                textbook_page=fields.get("textbook_page"),
                textbook_quote=str(fields.get("textbook_quote", "")),
                zommer_page=fields.get("zommer_page"),
                zommer_quote=str(fields.get("zommer_quote", "")),
                chunk_id=f"ontology:{entry.local_name}",
            ),
        )
    )
    return steps


def _rule_uri(local_name: str) -> str:
    return str(CHEM[local_name])


def _first_annotated_uri(uris: list[str], ontology) -> str | None:
    for uri in uris:
        if _entry_source_fields(uri, ontology) is not None:
            return uri
    return None


def _append_evidence_steps(
    steps: list[dict], uri: str | None, ontology, *, context: str = ""
) -> bool:
    if uri is None:
        return False
    citation_steps = _citation_steps(uri, ontology, context=context)
    if not citation_steps:
        return False
    steps.extend(citation_steps)
    return True


def _derivation_zommer_quotes(derivation: dict) -> list[dict]:
    quotes: list[dict] = []
    seen: set[tuple[int, str]] = set()
    for step in derivation.get("steps", []) if isinstance(derivation, dict) else []:
        if not isinstance(step, dict):
            continue
        source = step.get("source")
        if not isinstance(source, dict):
            continue
        page = None
        text = ""
        if source.get("type") == "zommer":
            page = source.get("page")
            text = str(source.get("quote") or "")
        elif source.get("type") in ("ontology", "rule"):
            page = source.get("zommer_page")
            text = str(source.get("zommer_quote") or "")
        if isinstance(page, int) and not isinstance(page, bool) and text.strip():
            key = (page, text)
            if key not in seen:
                seen.add(key)
                quotes.append(
                    {
                        "page": page,
                        "text": text,
                        "source_type": "zommer",
                    }
                )
    return quotes


def _answer_basis_label(derivation: dict) -> str:
    steps = (
        derivation.get("steps", [])
        if isinstance(derivation, dict)
        else []
    )
    kinds = {
        step.get("kind")
        for step in steps
        if isinstance(step, dict)
    }
    quote_types = {
        str((step.get("source") or {}).get("type"))
        for step in steps
        if isinstance(step, dict)
        and step.get("kind") == "quote"
        and isinstance(step.get("source"), dict)
    }
    if kinds & {"rule", "computation"} and "quote" in kinds:
        return "вывод по правилу и указанным источникам"
    if kinds & {"rule", "computation"}:
        return "вывод по правилу"
    if quote_types == {"zommer"}:
        return "цитата Зоммера"
    if "textbook" in quote_types:
        return "цитата учебника"
    return "вывод из онтологии"


def _finalize_fast(
    question: str,
    *,
    definition: str,
    answer: str,
    explanation: str,
    quotes: list[dict],
    ontology_uris: list[str],
    derivation: dict,
    extra: dict | None = None,
) -> dict:
    """Build a result compatible with ``local_rag.generate_answer``."""
    from scripts import local_rag as rag

    book_quote_types: dict[tuple[int, str], str] = {}
    for step in derivation.get("steps", []) if isinstance(derivation, dict) else []:
        if not isinstance(step, dict):
            continue
        source = step.get("source")
        if not isinstance(source, dict):
            continue
        source_type = source.get("type")
        if source_type == "textbook":
            page = source.get("page")
            text = str(source.get("quote") or "")
            if _is_int(page) and text.strip():
                book_quote_types[(int(page), text)] = "textbook"
        elif source_type == "zommer":
            page = source.get("page")
            text = str(source.get("quote") or "")
            if _is_int(page) and text.strip():
                book_quote_types[(int(page), text)] = "zommer"
    clean_quotes: list[dict] = []
    seen_quotes: set[tuple[str, int, str]] = set()
    for quote in quotes:
        if (
            not isinstance(quote, dict)
            or not _is_int(quote.get("page"))
            or not str(quote.get("text", "")).strip()
        ):
            continue
        page = int(quote["page"])
        text = str(quote["text"])
        source_type = str(
            quote.get("source_type")
            or book_quote_types.get((page, text))
            or "textbook"
        )
        source_type = "zommer" if source_type == "zommer" else "textbook"
        key = (source_type, page, text)
        if key in seen_quotes:
            continue
        seen_quotes.add(key)
        normalized = dict(quote)
        normalized["page"] = page
        normalized["source_type"] = source_type
        clean_quotes.append(normalized)
    pages = sorted(
        {
            int(quote["page"])
            for quote in clean_quotes
            if quote["source_type"] == "textbook"
        }
    )
    zommer_quotes = _derivation_zommer_quotes(derivation)
    result = {
        "status": "answered",
        "definition": definition,
        "answer": answer,
        "explanation": explanation,
        "pages": pages,
        "quotes": clean_quotes,
        "related_quotes": [],
        "zommer_quotes": zommer_quotes,
        "zommer_pages": sorted({item["page"] for item in zommer_quotes}),
        "ontology_uris": list(dict.fromkeys(ontology_uris)),
        "backend": "fast_path",
        "llm_backend": "none",
        "fallback": False,
        "answer_basis": _answer_basis_label(derivation),
        "derivation": derivation,
    }
    if extra:
        result.update(extra)
    short_source = str(answer or definition).strip()
    result["short_answer"] = rag._short_answer(short_source)
    result["formatted"] = rag.format_answer(result, question)
    return result


def _find_verified_equation_quote(
    target_equation, verified_cards: list[dict]
) -> dict | None:
    cards = sorted(
        verified_cards,
        key=lambda card: (
            0 if wiki_module.card_type(card) == "ответ" else 1,
            str(card.get("id", "")),
        ),
    )
    for card in cards:
        quote_text = str(card.get("quote") or "").strip()
        pages = _valid_pages(card.get("source_pages"))
        if not quote_text or not pages:
            continue
        if not any(
            source_equation.species_signature == target_equation.species_signature
            for source_equation in chemistry.extract_equations(quote_text)
        ):
            continue
        card_id = str(card.get("id") or "")
        return {
            "text": quote_text,
            "page": pages[0],
            "chunk_id": f"wiki:{card_id}",
            "card_id": card_id,
        }
    return None


def _fast_equation(question: str, verified_cards: list[dict]) -> dict | None:
    low = normalize_yo(question).lower()
    if not any(marker in low for marker in _BALANCE_MARKERS):
        return None
    equations = chemistry.extract_equations(question)
    if len(equations) != 1:
        return None
    source_quote = _find_verified_equation_quote(equations[0], verified_cards)
    if source_quote is None:
        return None
    answer = chemistry.answer_grounded_equation(question, [source_quote], [])
    if not answer or answer.get("status") != "answered":
        return None
    derivation = answer.get("derivation")
    if not isinstance(derivation, dict):
        return None
    return _finalize_fast(
        question,
        definition="",
        answer=str(answer.get("answer", "")),
        explanation=str(answer.get("explanation", "")),
        quotes=list(answer.get("quotes", [])),
        ontology_uris=[],
        derivation=derivation,
        extra={"reasoning": answer.get("reasoning", {})},
    )


def _fast_verified_qa(
    question: str,
    ontology,
    *,
    wiki_path=None,
    ontology_path=None,
) -> dict | None:
    matches = wiki_module.match_verified_question_answers(
        question,
        ontology,
        limit=1,
        wiki_path=wiki_path,
        ontology_path=ontology_path,
    )
    if not matches:
        return None
    pair = matches[0]
    question_card = pair["question"]
    answer_card = pair["answer"]
    if answer_card.get("status") != "verified":
        return None
    answer_text = wiki_module._answer_card_body(
        str(answer_card.get("definition") or "")
    ).strip()
    quote_text = str(answer_card.get("quote") or "").strip()
    pages = _valid_pages(answer_card.get("source_pages"))
    if not answer_text or not quote_text or not pages:
        return None
    page = pages[0]
    card_id = str(answer_card.get("id") or "")
    title = str(answer_card.get("title") or card_id)
    quote = {
        "text": quote_text,
        "page": page,
        "chunk_id": f"wiki:{card_id}",
        "card_id": card_id,
    }
    ontology_uris = _valid_ontology_uris(
        [
            *(question_card.get("ontology_uris") or []),
            *(answer_card.get("ontology_uris") or []),
        ],
        ontology,
    )
    evidence_steps: list[dict] = []
    if (
        "=" in answer_text
        or "10-02" in card_id
        or "уравнен" in normalize_yo(question).lower()
        or "коэффициент" in question.lower()
    ):
        evidence_steps = _rule_evidence_steps(
            _rule_uri("RuleMassConservation"), ontology
        )
    if not evidence_steps:
        concept_uri = _first_annotated_uri(ontology_uris, ontology)
        if concept_uri is None:
            matches = ontology.match_text(
                f"{question} {answer_text}", max_matches=12
            )
            concept_uri = _first_annotated_uri(
                [match.uri for match in matches], ontology
            )
        if concept_uri is not None:
            evidence_steps = _citation_steps(concept_uri, ontology)
    if not evidence_steps:
        return None
    steps = [
        make_step(
            "quote",
            (
                f"Проверенная карточка Wiki «{title}» содержит ответ "
                "на вопрос учебника, подтверждённый цитатой."
            ),
            textbook_source(
                page,
                quote_text,
                chunk_id=f"wiki:{card_id}",
                card_id=card_id,
            ),
        ),
        *evidence_steps,
    ]
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer_text,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "wiki_question_answer_fast_path",
        steps,
        reason="Точное совпадение с проверенной парой «вопрос — ответ» Wiki.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer_text,
        explanation="",
        quotes=[quote],
        ontology_uris=ontology_uris,
        derivation=derivation,
    )


def _fast_definition(
    question: str,
    ontology,
    verified_cards: list[dict],
    *,
    wiki_path=None,
    ontology_path=None,
) -> dict | None:
    low = normalize_yo(question).lower()
    if not _DEFINITION_INTENT_RE.search(low):
        return None
    matches = wiki_module.match_verified_cards(
        question,
        ontology,
        limit=1,
        wiki_path=wiki_path,
        ontology_path=ontology_path,
    )
    if not matches:
        return None
    card = matches[0]
    if (
        card.get("status") != "verified"
        or wiki_module.card_type(card) != wiki_module.DEFAULT_CARD_TYPE
    ):
        return None
    definition = str(card.get("definition") or "").strip()
    quote_text = str(card.get("quote") or "").strip()
    pages = _valid_pages(card.get("source_pages"))
    if not definition or not quote_text or not pages:
        return None
    current_sha = ontology_sha256(ontology_path)
    if not wiki_module._card_is_current(card, current_sha):
        return None
    page = pages[0]
    card_id = str(card.get("id") or "")
    title = str(card.get("title") or card_id)
    quote = {
        "text": quote_text,
        "page": page,
        "chunk_id": f"wiki:{card_id}",
        "card_id": card_id,
    }
    ontology_uris = _valid_ontology_uris(card.get("ontology_uris"), ontology)
    citation_uri = _first_annotated_uri(ontology_uris, ontology)
    if citation_uri is None:
        return None
    steps = [
        make_step(
            "quote",
            (
                f"В проверенной карточке Wiki «{title}» приведена цитата "
                f"учебника: «{quote_text}»."
            ),
            textbook_source(
                page,
                quote_text,
                chunk_id=f"wiki:{card_id}",
                card_id=card_id,
            ),
        )
    ]
    for uri in ontology_uris[:3]:
        label = _label_for(uri, _load_graph(ontology_path), ontology)
        steps.append(
            make_step(
                "ontology",
                (
                    f"Карточка Wiki связывает понятие «{title}» с сущностью "
                    f"онтологии «{label}»."
                ),
                ontology_source(
                    uri,
                    label=label,
                    **_entry_annotation_kwargs(uri, ontology),
                ),
            )
        )
    if not _append_evidence_steps(steps, citation_uri, ontology):
        return None
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            definition,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "wiki_definition_fast_path",
        steps,
        reason="Точное совпадение с проверенной карточкой понятия Wiki.",
    )
    return _finalize_fast(
        question,
        definition=definition,
        answer=definition,
        explanation="",
        quotes=[quote],
        ontology_uris=ontology_uris,
        derivation=derivation,
    )


def _detect_property(low: str) -> str | None:
    if "валентност" in low:
        # Valence in a specific compound is not the element's ontology value.
        if re.search(
            r"\bв\s+(?:воде|соединении|веществе|молекуле|оксиде|кислоте|соли)\b",
            low,
        ):
            return None
        return "valence"
    if re.search(r"атомн\w*\s+номер|порядков\w*\s+номер", low):
        return "atomicNumber"
    if "электроотрицательност" in low:
        return "electronegativity"
    if re.search(r"относительн\w*\s+атомн\w*\s+масс|атомн\w*\s+масс", low):
        return "relativeAtomicMass"
    if re.search(r"\bпериод(?:е|а|у|ом)?\b", low):
        return "period"
    if re.search(r"\b(?:под)?групп(?:е|а|у|ы|ой)?\b", low):
        return "group"
    return None


def _format_literal(value: Any) -> str:
    text = str(value).strip()
    if re.fullmatch(r"-?\d+\.\d+", text):
        return text.replace(".", ",")
    return text


def _fast_element_property(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    prop_key = _detect_property(low)
    if prop_key is None:
        return None
    if prop_key == "valence" and _formula_tokens(question):
        # Valence inside a concrete compound must be derived from its formula.
        return None

    def is_element(uri: str) -> bool:
        return str(CHEM.ChemicalElement) in _types_of(graph, uri)

    individual_uri = _best_individual(
        question, ontology, individuals, predicate=is_element
    )
    if individual_uri is None:
        return None
    ind_label = _label_for(individual_uri, graph, ontology)
    ind_local = _local_name(individual_uri)
    subject = URIRef(individual_uri)
    object_uris: list[str] = []

    if prop_key == "group":
        if "побочн" in low:
            predicates = ("belongsToSideSubgroup", "belongsToMainSubgroup")
        else:
            predicates = ("belongsToMainSubgroup", "belongsToSideSubgroup")
        predicate_name = None
        value = None
        for candidate in predicates:
            value = graph.value(subject, CHEM[candidate])
            if value is not None:
                predicate_name = candidate
                break
        if value is None or predicate_name is None:
            return None
        object_uri = str(value)
        object_uris.append(object_uri)
        local_object = _local_name(object_uri)
        match = re.search(r"Group([IVX]+)$", local_object)
        roman = match.group(1) if match else local_object
        if predicate_name == "belongsToMainSubgroup":
            phrase = f"в главной подгруппе {roman} группы"
        else:
            phrase = f"в побочной подгруппе {roman} группы"
        answer = f"{ind_label} ({ind_local}) находится {phrase}."
        statement = (
            f"В онтологии указано свойство {predicate_name}: "
            f"{ind_label} ({ind_local}) — {phrase}."
        )
        source = ontology_source(
            individual_uri,
            label=ind_label,
            object_uri=object_uri,
            predicate=predicate_name,
        )
    elif prop_key == "period":
        value = graph.value(subject, CHEM.belongsToPeriod)
        if value is None:
            return None
        object_uri = str(value)
        object_uris.append(object_uri)
        local_object = _local_name(object_uri)
        match = re.search(r"Period(\d+)$", local_object)
        period = match.group(1) if match else local_object
        answer = f"{ind_label} ({ind_local}) находится в {period}-м периоде."
        statement = (
            "В онтологии указано свойство belongsToPeriod: "
            f"{ind_label} ({ind_local}) находится в {period}-м периоде."
        )
        source = ontology_source(
            individual_uri,
            label=ind_label,
            object_uri=object_uri,
            predicate="belongsToPeriod",
        )
    else:
        values = sorted(
            {str(item) for item in graph.objects(subject, CHEM[prop_key])}
        )
        if not values:
            return None
        display = _format_literal(values[0])
        titles = {
            "valence": "Валентность",
            "atomicNumber": "Атомный номер",
            "electronegativity": "Электроотрицательность",
            "relativeAtomicMass": "Относительная атомная масса",
        }
        title = titles[prop_key]
        if prop_key == "valence":
            answer = f"Валентность элемента {ind_label} ({ind_local}) равна {display}."
        elif prop_key == "electronegativity":
            answer = (
                f"Электроотрицательность элемента {ind_label} ({ind_local}) "
                f"равна {display}."
            )
        elif prop_key == "relativeAtomicMass":
            answer = (
                f"Относительная атомная масса элемента {ind_label} ({ind_local}) "
                f"равна {display}."
            )
        else:
            answer = f"{title} элемента {ind_label} ({ind_local}) равен {display}."
        statement = (
            f"В онтологии указано свойство {prop_key}: "
            f"{title.lower()} элемента {ind_label} ({ind_local}) — {display}."
        )
        source = ontology_source(
            individual_uri,
            label=ind_label,
            predicate=prop_key,
            value=display,
        )

    if prop_key == "group":
        predicate_uri = str(CHEM[predicate_name])
    elif prop_key == "period":
        predicate_uri = str(CHEM.belongsToPeriod)
    else:
        predicate_uri = str(CHEM[prop_key])
    citation_uri = _first_annotated_uri(
        [predicate_uri, individual_uri], ontology
    )
    if citation_uri is None:
        return None
    source.update(_entry_annotation_kwargs(citation_uri, ontology))
    citation_steps = _citation_steps(citation_uri, ontology)
    if not citation_steps:
        return None
    fact_steps = [make_step("ontology", statement, source), *citation_steps]
    premises = list(range(1, len(fact_steps) + 1))
    fact_steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "ontology_fast_path",
        fact_steps,
        reason="Точный факт о химическом элементе из онтологии.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation="",
        quotes=[],
        ontology_uris=[individual_uri, *object_uris],
        derivation=derivation,
    )


def _fast_composition(
    question: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    def has_elements(uri: str) -> bool:
        return any(graph.objects(URIRef(uri), CHEM.hasConstituentElement))

    individual_uri = _best_individual(
        question, ontology, individuals, predicate=has_elements
    )
    if individual_uri is None:
        return None
    ind_label = _label_for(individual_uri, graph, ontology)
    ind_local = _local_name(individual_uri)
    element_uris = sorted(
        {
            str(obj)
            for obj in graph.objects(
                URIRef(individual_uri), CHEM.hasConstituentElement
            )
            if isinstance(obj, URIRef)
        },
        key=lambda uri: (_label_for(uri, graph, ontology).lower(), uri),
    )
    if not element_uris:
        return None

    steps: list[dict] = []
    element_labels: list[str] = []
    for index, element_uri in enumerate(element_uris, start=1):
        element_label = _label_for(element_uri, graph, ontology)
        element_local = _local_name(element_uri)
        element_labels.append(f"{element_label} ({element_local})")
        steps.append(
            make_step(
                "ontology",
                (
                    f"В онтологии указано: {ind_label} ({ind_local}) содержит "
                    f"химический элемент «{element_label}» ({element_local})."
                ),
                ontology_source(
                    individual_uri,
                    label=ind_label,
                    object_uri=element_uri,
                    predicate="hasConstituentElement",
                ),
            )
        )
    answer = (
        f"{ind_label} ({ind_local}) состоит из химических элементов: "
        + ", ".join(element_labels)
        + "."
    )
    citation_uri = _first_annotated_uri(
        [individual_uri, str(CHEM.hasConstituentElement)], ontology
    )
    if citation_uri is None:
        return None
    kwargs = _entry_annotation_kwargs(citation_uri, ontology)
    for step in steps:
        step["source"].update(kwargs)
    if not _append_evidence_steps(steps, citation_uri, ontology):
        return None
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "ontology_fast_path",
        steps,
        reason="Состав вещества установлен по связям hasConstituentElement.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation="",
        quotes=[],
        ontology_uris=[individual_uri, *element_uris],
        derivation=derivation,
    )


def _fast_classification(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
    classes: set[str],
) -> dict | None:
    open_classification = bool(_CLASSIFY_OPEN_RE.search(low))
    yes_no = False
    if not open_classification:
        if any(marker in low for marker in _CLASSIFY_YESNO_MARKERS):
            yes_no = True
        elif "?" in question and re.search(r"(?:^|\s)[-—–]\s*(?:это\s+)?", low):
            yes_no = True
    if not open_classification and not yes_no:
        return None

    individual_uri = _best_individual(question, ontology, individuals)
    if individual_uri is None:
        return None
    ind_label = _label_for(individual_uri, graph, ontology)
    ind_local = _local_name(individual_uri)
    direct_types = [
        uri
        for uri in _types_of(graph, individual_uri)
        if uri in classes and uri != individual_uri
    ]
    if not direct_types:
        return None

    if yes_no:
        target_class = _best_class(question, graph, ontology, classes)
        if target_class is None:
            # Without a class mentioned in the question, do not guess.
            return None
        path = None
        for direct in direct_types:
            candidate = _subclass_path(graph, direct, target_class)
            if candidate:
                path = candidate
                break
        if path is None:
            return None
        target_label = _label_for(target_class, graph, ontology)
        path_labels = [_label_for(uri, graph, ontology) for uri in path]
        steps = [
            make_step(
                "ontology",
                (
                    f"В онтологии {ind_label} ({ind_local}) имеет тип "
                    f"«{path_labels[0]}»."
                ),
                ontology_source(
                    individual_uri,
                    label=ind_label,
                    object_uri=path[0],
                    predicate="rdf:type",
                ),
            )
        ]
        for prev_uri, next_uri in zip(path, path[1:]):
            prev_label = _label_for(prev_uri, graph, ontology)
            next_label = _label_for(next_uri, graph, ontology)
            steps.append(
                make_step(
                    "ontology",
                    (
                        f"Класс «{prev_label}» является подклассом класса "
                        f"«{next_label}» (rdfs:subClassOf)."
                    ),
                    ontology_source(
                        prev_uri,
                        label=prev_label,
                        object_uri=next_uri,
                        predicate="rdfs:subClassOf",
                    ),
                )
            )
        via = ""
        if len(path_labels) > 1:
            via = " (цепочка классов: " + " → ".join(path_labels) + ")"
        answer = (
            f"Да, {ind_label} ({ind_local}) относится к классу "
            f"«{target_label}»{via}."
        )
        citation_uri = _first_annotated_uri(
            [individual_uri, *path], ontology
        )
        if citation_uri is None:
            return None
        if not _append_evidence_steps(steps, citation_uri, ontology):
            return None
        premises = list(range(1, len(steps) + 1))
        steps.append(
            make_step(
                "conclusion",
                answer,
                derivation_source(premises),
                premises=premises,
            )
        )
        derivation = build_derivation(
            "ontology_fast_path",
            steps,
            reason="Вывод по типу индивида и замыканию rdfs:subClassOf.",
        )
        return _finalize_fast(
            question,
            definition="",
            answer=answer,
            explanation="",
            quotes=[],
            ontology_uris=[individual_uri, *path],
            derivation=derivation,
        )

    # Open classification: keep the most specific direct types, then show the
    # ontology class chain for each of them.
    most_specific = []
    for type_uri in direct_types:
        ancestors = set(_superclasses(graph, type_uri))
        if any(
            type_uri in set(_superclasses(graph, other))
            for other in direct_types
            if other != type_uri
        ):
            continue
        most_specific.append(type_uri)
    if not most_specific:
        most_specific = direct_types

    steps: list[dict] = []
    chain_uris: list[str] = []
    sentences: list[str] = []
    for direct_uri in sorted(
        most_specific, key=lambda uri: _label_for(uri, graph, ontology).lower()
    ):
        direct_label = _label_for(direct_uri, graph, ontology)
        steps.append(
            make_step(
                "ontology",
                (
                    f"В онтологии {ind_label} ({ind_local}) имеет тип "
                    f"«{direct_label}»."
                ),
                ontology_source(
                    individual_uri,
                    label=ind_label,
                    object_uri=direct_uri,
                    predicate="rdf:type",
                ),
            )
        )
        chain = _ancestor_chain(graph, direct_uri)
        for prev_uri, next_uri in zip(chain, chain[1:]):
            prev_label = _label_for(prev_uri, graph, ontology)
            next_label = _label_for(next_uri, graph, ontology)
            steps.append(
                make_step(
                    "ontology",
                    (
                        f"Класс «{prev_label}» является подклассом класса "
                        f"«{next_label}» (rdfs:subClassOf)."
                    ),
                    ontology_source(
                        prev_uri,
                        label=prev_label,
                        object_uri=next_uri,
                        predicate="rdfs:subClassOf",
                    ),
                )
            )
        for uri in chain:
            if uri not in chain_uris:
                chain_uris.append(uri)
        chain_labels = [_label_for(uri, graph, ontology) for uri in chain]
        sentences.append(
            f"{ind_label} ({ind_local}) относится к классу «{direct_label}». "
            "Цепочка классов онтологии: " + " → ".join(chain_labels) + "."
        )
    answer = " ".join(sentences)
    citation_uri = _first_annotated_uri(
        [individual_uri, *chain_uris], ontology
    )
    if citation_uri is None:
        return None
    if not _append_evidence_steps(steps, citation_uri, ontology):
        return None
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "ontology_fast_path",
        steps,
        reason="Класс определён по типу индивида и иерархии rdfs:subClassOf.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation="",
        quotes=[],
        ontology_uris=[individual_uri, *chain_uris],
        derivation=derivation,
    )


def _fast_formula_or_name(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    wants_formula = bool(_FORMULA_RE.search(low))
    wants_name = bool(_NAME_RE.search(low))
    if not wants_formula and not wants_name:
        return None
    # A formula/name question must be about one substance, not a multi-part
    # request about preparation, classes or a list of formulas.
    if len(re.findall(r"[.!?]", low.strip())) > 1:
        return None
    if _FORMULA_OR_NAME_BLOCK_RE.search(low):
        return None
    if (
        wants_formula
        and _FORMULA_PLURAL_RE.search(low)
        and not _FORMULA_SINGULAR_QUESTION_RE.search(low)
    ):
        return None
    individual_uri = _best_individual(question, ontology, individuals)
    if individual_uri is None:
        return None
    ind_label = _label_for(individual_uri, graph, ontology)
    ind_local = _local_name(individual_uri)
    entry = ontology.by_uri.get(individual_uri)
    ind_formula = (
        _ontology_entry_formula(entry) if entry is not None else None
    ) or ind_local

    if wants_formula:
        answer = (
            f"Химическая формула вещества «{ind_label}» — {ind_formula}."
        )
        if ind_formula == ind_local:
            statement = (
                f"В онтологии вещество «{ind_label}» представлено локальным "
                f"именем (формулой) {ind_formula}."
            )
            reason = "Формула взята из локального имени индивида онтологии."
        else:
            statement = (
                f"В онтологии вещество «{ind_label}» представлено локальным "
                f"именем {ind_local}; его химическая формула — {ind_formula}."
            )
            reason = (
                "Формула приведена к каноническому виду по подписи и "
                "локальному имени индивида онтологии."
            )
        source = ontology_source(
            individual_uri,
            label=ind_label,
            predicate="rdfs:label",
            value=ind_formula,
        )
    else:
        answer = f"Вещество {ind_formula} называется «{ind_label}»."
        if ind_formula == ind_local:
            statement = (
                f"В онтологии индивид {ind_local} имеет подпись «{ind_label}» "
                "(rdfs:label)."
            )
        else:
            statement = (
                f"В онтологии индивид {ind_local} (формула {ind_formula}) "
                f"имеет подпись «{ind_label}» (rdfs:label)."
            )
        source = ontology_source(
            individual_uri,
            label=ind_label,
            predicate="rdfs:label",
            value=ind_label,
        )
        reason = "Название взято из подписи индивида онтологии."
    if _entry_source_fields(individual_uri, ontology) is None:
        return None
    source.update(_entry_annotation_kwargs(individual_uri, ontology))
    citation_steps = _citation_steps(individual_uri, ontology)
    fact_steps = [make_step("ontology", statement, source), *citation_steps]
    premises = list(range(1, len(fact_steps) + 1))
    fact_steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "ontology_fast_path",
        fact_steps,
        reason=reason,
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation="",
        quotes=[],
        ontology_uris=[individual_uri],
        derivation=derivation,
    )


_FORMULA_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:[A-Z][a-z]?\d*){2,}(?:\([^()]+\)\d*)*)(?![A-Za-z0-9_])"
)
_ROMAN_VALUES = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
}


def _format_decimal(value) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _formula_tokens(question: str) -> list[tuple[str, dict[str, int]]]:
    result: list[tuple[str, dict[str, int]]] = []
    for match in _FORMULA_TOKEN_RE.finditer(question):
        token = match.group(1)
        try:
            counts = chemistry.parse_formula(token)
        except chemistry.ChemicalReasoningError:
            continue
        if len(counts) >= 2:
            result.append((token, counts))
    return result


def _compound_has_elements(graph, uri: str) -> bool:
    return any(
        isinstance(obj, URIRef)
        for obj in graph.objects(URIRef(uri), CHEM.hasConstituentElement)
    )


def _resolve_formula(
    question: str,
    ontology,
    graph,
    individuals: set[str],
    *,
    target_symbol: str = "",
) -> tuple[str, str | None, dict[str, int]] | None:
    tokens = _formula_tokens(question)
    if tokens:
        if target_symbol:
            for token, counts in tokens:
                if target_symbol in counts:
                    return token, None, counts
        if len(tokens) == 1:
            token, counts = tokens[0]
            return token, None, counts
        return None
    compound_uri = _best_individual(
        question,
        ontology,
        individuals,
        predicate=lambda uri: _compound_has_elements(graph, uri),
    )
    if compound_uri is None:
        return None
    local = _local_name(compound_uri)
    try:
        counts = chemistry.parse_formula(local)
    except chemistry.ChemicalReasoningError:
        return None
    if len(counts) < 2:
        return None
    return local, compound_uri, counts


def _element_uris_in_question(
    question: str, ontology, graph, element_uris: set[str]
) -> list[str]:
    found: list[str] = []
    matches = ontology.match_text(question, max_matches=50)
    for match in matches:
        if match.uri not in element_uris:
            continue
        if match.uri not in found:
            found.append(match.uri)
    # Standalone element symbols such as "S" are not always index aliases.
    for symbol_uri in _local_formula_matches(
        question, ontology, element_uris
    ):
        if symbol_uri not in found:
            found.append(symbol_uri)
    # Ion notation such as Na+ or Cl- also identifies the element.
    for match in re.finditer(r"(?<![A-Za-z0-9_])([A-Z][a-z]?)\s*\d*[+-]", question):
        candidate = str(CHEM[match.group(1)])
        if candidate in element_uris and candidate not in found:
            found.append(candidate)
    return found


def _target_element_in_question(
    question: str, ontology, graph, element_uris: set[str]
) -> str | None:
    uris = _element_uris_in_question(question, ontology, graph, element_uris)
    unique = list(dict.fromkeys(uris))
    if len(unique) == 1:
        return unique[0]
    return None


def _element_local_from_uri(uri: str) -> str:
    return _local_name(uri)


def _types_include(graph, uri: str, class_local: str) -> bool:
    return class_local in {
        _local_name(item) for item in _types_of(graph, uri)
    }


def _graph_int_property(graph, uri: str, property_name: str) -> int | None:
    values = []
    for value in graph.objects(URIRef(uri), CHEM[property_name]):
        try:
            values.append(int(value))
        except (TypeError, ValueError):
            continue
    unique = sorted(set(values))
    return unique[0] if len(unique) == 1 else None


def _main_group_number(graph, uri: str) -> int | None:
    value = graph.value(URIRef(uri), CHEM.belongsToMainSubgroup)
    if value is None:
        return None
    match = re.search(r"Group([IVX]+)$", _local_name(str(value)))
    if not match:
        return None
    return _ROMAN_VALUES.get(match.group(1))


def _fixed_oxidation_state(graph, symbol: str) -> int | None:
    if symbol == "H":
        return 1
    if symbol == "O":
        return -2
    uri = str(CHEM[symbol])
    if not _types_include(graph, uri, "Metal"):
        return None
    valence = _graph_int_property(graph, uri, "valence")
    if valence is not None:
        return valence
    group = _main_group_number(graph, uri)
    if group in (1, 2, 3):
        return group
    return None


def _fixed_valence(graph, symbol: str) -> int | None:
    if symbol == "H":
        return 1
    if symbol == "O":
        return 2
    uri = str(CHEM[symbol])
    return _graph_int_property(graph, uri, "valence")


def _element_label(symbol: str, graph, ontology) -> str:
    return _label_for(str(CHEM[symbol]), graph, ontology)


def _rule_and_citation_steps(rule_local: str, ontology) -> list[dict]:
    return _rule_evidence_steps(_rule_uri(rule_local), ontology)


def _fast_bond_type(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    if "связ" not in low:
        return None
    if not re.search(
        r"(?:тип|вид|характер)\w*\s+(?:химическ\w*\s+)?связ|"
        r"(?:кака\w*|определ\w*|установ\w*)\s+(?:химическ\w*\s+)?связ|"
        r"связ\w*\s+(?:в|для|между)\b",
        low,
    ):
        return None
    compound_uri = _best_individual(
        question,
        ontology,
        individuals,
        predicate=lambda uri: _compound_has_elements(graph, uri),
    )
    if compound_uri is None:
        return None
    compound_local = _local_name(compound_uri)
    try:
        counts = chemistry.parse_formula(compound_local)
    except chemistry.ChemicalReasoningError:
        return None
    symbols = list(counts)
    if len(symbols) != 2:
        return None
    values: dict[str, Decimal] = {}
    for symbol in symbols:
        element_uri = str(CHEM[symbol])
        raw = graph.value(URIRef(element_uri), CHEM.electronegativity)
        if raw is None:
            return None
        try:
            values[symbol] = Decimal(str(raw))
        except Exception:  # noqa: BLE001
            return None
    left, right = symbols
    delta = abs(values[left] - values[right])
    if delta == Decimal("1.7"):
        return None
    if delta < Decimal("1.7"):
        bond_local = "AtomicBond"
        comparison = "меньше 1,7"
        short = "преимущественно атомная (ковалентная)"
    else:
        bond_local = "IonicBond"
        comparison = "больше 1,7"
        short = "преимущественно ионная"
    bond_label = _label_for(str(CHEM[bond_local]), graph, ontology)
    delta_text = _format_decimal(delta)
    left_label = _element_label(left, graph, ontology)
    right_label = _element_label(right, graph, ontology)
    answer = (
        f"В соединении {compound_local} разность электроотрицательностей "
        f"Δχ = |χ({left}) − χ({right})| = "
        f"|{_format_decimal(values[left])} − {_format_decimal(values[right])}| "
        f"= {delta_text}. Это {comparison}, поэтому тип химической связи — "
        f"«{bond_label}»."
    )
    steps: list[dict] = []
    for symbol in symbols:
        element_uri = str(CHEM[symbol])
        value_text = _format_decimal(values[symbol])
        source = ontology_source(
            element_uri,
            label=_element_label(symbol, graph, ontology),
            predicate="electronegativity",
            value=value_text,
        )
        steps.append(
            make_step(
                "ontology",
                (
                    f"Электроотрицательность элемента {_element_label(symbol, graph, ontology)} "
                    f"({symbol}) равна {value_text}."
                ),
                source,
            )
        )
    rule_steps = _rule_and_citation_steps(
        "RuleElectronegativityBondType", ontology
    )
    if not rule_steps:
        return None
    steps.extend(rule_steps)
    computation = (
        f"Δχ = |{_format_decimal(values[left])} − "
        f"{_format_decimal(values[right])}| = {delta_text}; "
        f"{delta_text} {comparison}."
    )
    steps.append(make_step("computation", computation, computation_source(computation)))
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "rule_fast_path",
        steps,
        reason="Тип связи выведен по правилу разности электроотрицательностей.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=(
            f"{compound_local}: χ({left_label}) = {_format_decimal(values[left])}, "
            f"χ({right_label}) = {_format_decimal(values[right])}, Δχ = {delta_text}."
        ),
        quotes=[],
        ontology_uris=[
            compound_uri,
            str(CHEM[bond_local]),
            _rule_uri("RuleElectronegativityBondType"),
        ],
        derivation=derivation,
    )


def _fast_oxidation_state(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    if not re.search(r"степен\w*\s+окислен|окислительн\w*\s+числ", low):
        return None
    element_uris = {
        uri for uri in individuals if _types_include(graph, uri, "ChemicalElement")
    }
    target_uri = _target_element_in_question(
        question, ontology, graph, element_uris
    )
    target_symbol = _local_name(target_uri) if target_uri else ""
    resolved = _resolve_formula(
        question, ontology, graph, individuals, target_symbol=target_symbol
    )
    if resolved is None:
        return None
    formula, compound_uri, counts = resolved
    if not target_uri:
        unknown = [
            symbol
            for symbol in counts
            if _fixed_oxidation_state(graph, symbol) is None
        ]
        if len(unknown) != 1:
            return None
        target_symbol = unknown[0]
        target_uri = str(CHEM[target_symbol])
    elif target_symbol not in counts:
        return None
    fixed_parts: list[tuple[str, int, int]] = []
    for symbol, count in counts.items():
        if symbol == target_symbol:
            continue
        value = _fixed_oxidation_state(graph, symbol)
        if value is None:
            return None
        fixed_parts.append((symbol, count, value))
    target_count = counts[target_symbol]
    if target_count < 1:
        return None
    total_other = sum(count * value for _symbol, count, value in fixed_parts)
    numerator = -total_other
    if numerator % target_count:
        return None
    oxidation = numerator // target_count
    sign = f"{oxidation:+d}" if oxidation else "0"
    target_label = _element_label(target_symbol, graph, ontology)
    compound_display = (
        _label_for(compound_uri, graph, ontology) if compound_uri else formula
    )
    if compound_uri:
        compound_display = f"{compound_display} ({formula})"
    answer = (
        f"Степень окисления элемента {target_label.lower()} ({target_symbol}) "
        f"в {compound_display} равна {sign}."
    )
    equation_terms = []
    for symbol, count, value in fixed_parts:
        value_sign = f"{value:+d}" if value else "0"
        equation_terms.append(f"{count}·({value_sign})")
    variable = f"{target_count}·x" if target_count != 1 else "x"
    equation_terms.append(variable)
    computation = (
        " + ".join(equation_terms)
        + f" = 0; x = {sign}."
    )
    rule_steps = _rule_and_citation_steps("RuleOxidationStateSum", ontology)
    if not rule_steps:
        return None
    steps: list[dict] = list(rule_steps)
    steps.append(make_step("computation", computation, computation_source(computation)))
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "rule_fast_path",
        steps,
        reason="Степень окисления выведена из условия нулевой суммы степеней окисления.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=computation,
        quotes=[],
        ontology_uris=[
            *([compound_uri] if compound_uri else []),
            target_uri,
            _rule_uri("RuleOxidationStateSum"),
        ],
        derivation=derivation,
    )


def _fast_valence_from_formula(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    if "валентност" not in low:
        return None
    element_uris = {
        uri for uri in individuals if _types_include(graph, uri, "ChemicalElement")
    }
    target_uri = _target_element_in_question(
        question, ontology, graph, element_uris
    )
    target_symbol = _local_name(target_uri) if target_uri else ""
    resolved = _resolve_formula(
        question, ontology, graph, individuals, target_symbol=target_symbol
    )
    if resolved is None:
        return None
    formula, compound_uri, counts = resolved
    symbols = list(counts)
    if len(symbols) != 2:
        return None
    if not target_uri:
        for symbol in symbols:
            if _fixed_valence(graph, symbol) is None:
                target_symbol = symbol
                break
        if not target_symbol:
            return None
        target_uri = str(CHEM[target_symbol])
    if target_symbol not in counts:
        return None
    other_symbols = [symbol for symbol in symbols if symbol != target_symbol]
    if len(other_symbols) != 1:
        return None
    other_symbol = other_symbols[0]
    other_valence = _fixed_valence(graph, other_symbol)
    if other_valence is None:
        return None
    other_count = counts[other_symbol]
    target_count = counts[target_symbol]
    total = other_count * other_valence
    if total % target_count or target_count < 1:
        return None
    valence = total // target_count
    if valence < 1:
        return None
    target_label = _element_label(target_symbol, graph, ontology)
    other_label = _element_label(other_symbol, graph, ontology)
    compound_display = formula
    if compound_uri:
        compound_display = f"{_label_for(compound_uri, graph, ontology)} ({formula})"
    roman = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII"}.get(valence, str(valence))
    answer = (
        f"Валентность элемента {target_label.lower()} ({target_symbol}) "
        f"в {compound_display} равна {valence} ({roman})."
    )
    computation = (
        f"{other_count}·{other_valence} = {target_count}·v({target_symbol}); "
        f"v({target_symbol}) = {valence}."
    )
    rule_steps = _rule_and_citation_steps("RuleValenceFromFormula", ontology)
    if not rule_steps:
        return None
    steps: list[dict] = list(rule_steps)
    steps.append(make_step("computation", computation, computation_source(computation)))
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "rule_fast_path",
        steps,
        reason="Валентность выведена из формулы бинарного соединения и валентности второго элемента.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=computation,
        quotes=[],
        ontology_uris=[
            *([compound_uri] if compound_uri else []),
            target_uri,
            str(CHEM[other_symbol]),
            _rule_uri("RuleValenceFromFormula"),
        ],
        derivation=derivation,
    )


def _fast_ion_charge(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    if "ион" not in low or "заряд" not in low:
        return None
    if "сульфат" in low or "нитрат" in low or "карбонат" in low or "аммон" in low:
        return None
    element_uris = {
        uri for uri in individuals if _types_include(graph, uri, "ChemicalElement")
    }
    element_uri = _target_element_in_question(
        question, ontology, graph, element_uris
    )
    if element_uri is None:
        return None
    symbol = _local_name(element_uri)
    if element_uri not in ontology.by_uri:
        return None
    is_metal = _types_include(graph, element_uri, "Metal")
    is_nonmetal = _types_include(graph, element_uri, "Nonmetal") or _types_include(
        graph, element_uri, "Metalloid"
    )
    if not (is_metal or is_nonmetal or symbol == "H"):
        return None
    valence = _graph_int_property(graph, element_uri, "valence")
    group = _main_group_number(graph, element_uri)
    if valence is None:
        if symbol == "H":
            valence = 1
        elif is_metal and group in (1, 2, 3):
            valence = group
        elif is_nonmetal and group in (5, 6, 7):
            valence = 8 - group
    if valence is None or valence < 1:
        return None
    if is_metal or symbol == "H":
        charge = valence
    else:
        charge = -valence
    sign_char = "+" if charge > 0 else "−"
    charge_text = f"{sign_char}{abs(charge)}"
    label = _label_for(element_uri, graph, ontology)
    ion_formula = f"{symbol}{'' if abs(charge) == 1 else abs(charge)}{sign_char}"
    answer = (
        f"Заряд простого иона элемента {label.lower()} ({symbol}) равен "
        f"{charge_text} ({ion_formula})."
    )
    steps: list[dict] = []
    if valence_prop := _graph_int_property(graph, element_uri, "valence"):
        source = ontology_source(
            element_uri,
            label=label,
            predicate="valence",
            value=str(valence_prop),
        )
        steps.append(
            make_step(
                "ontology",
                f"Валентность элемента {label} ({symbol}) равна {valence_prop}.",
                source,
            )
        )
    elif group is not None:
        subgroup = graph.value(URIRef(element_uri), CHEM.belongsToMainSubgroup)
        source = ontology_source(
            element_uri,
            label=label,
            predicate="belongsToMainSubgroup",
            object_uri=str(subgroup) if subgroup is not None else "",
        )
        steps.append(
            make_step(
                "ontology",
                f"Элемент {label} ({symbol}) находится в главной подгруппе {group}-й группы.",
                source,
            )
        )
    rule_steps = _rule_and_citation_steps("RuleIonChargeEqualsValence", ontology)
    if not rule_steps:
        return None
    steps.extend(rule_steps)
    computation = (
        f"Модуль заряда простого иона равен валентности {valence}; "
        f"знак заряда: {'+' if charge > 0 else '−'}{abs(charge)}."
    )
    steps.append(make_step("computation", computation, computation_source(computation)))
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "rule_fast_path",
        steps,
        reason="Заряд простого иона выведен из валентности и положения элемента в периодической системе.",
    )
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=computation,
        quotes=[],
        ontology_uris=[
            element_uri,
            str(CHEM.SimpleIon),
            _rule_uri("RuleIonChargeEqualsValence"),
        ],
        derivation=derivation,
    )


_FORMULA_DIGITS_TRANSLATION = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉",
    "01234567890123456789",
)


def _normalize_formula_digits(text: str) -> str:
    """Convert Unicode sub/superscript digits to ASCII formula indices."""
    return text.translate(_FORMULA_DIGITS_TRANSLATION)


_FORMULA_EXTRACT_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:[A-Z][a-z]?\d*)+(?:\([^()]+\)\d*)+"
    r"|(?:[A-Z][a-z]?\d*){2,}|[A-Z][a-z]?\d+)(?![A-Za-z0-9_])"
)

_COMMON_NAME_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bсерн(?:ая|ой|ую|ое|ые|ых)\s+кислот\w*\b", "H2SO4"),
    (r"\bсернист\w*\s+кислот\w*\b", "H2SO3"),
    (r"\bсероводородн\w*\s+кислот\w*\b", "H2S"),
    (r"\bсолян\w*\s+кислот\w*\b", "HCl"),
    (r"\bазотн(?:ая|ой|ую|ое|ые|ых)\s+кислот\w*\b", "HNO3"),
    (r"\bазотист\w*\s+кислот\w*\b", "HNO2"),
    (r"\bугольн\w*\s+кислот\w*\b", "H2CO3"),
    (r"\bфосфорн\w*\s+кислот\w*\b", "H3PO4"),
    (r"\bкремниев\w*\s+кислот\w*\b", "H2SiO3"),
    (r"\bплавиков\w*\s+кислот\w*\b", "HF"),
    (r"\bедк\w*\s+натр\w*\b", "NaOH"),
    (r"\bгидроксид\w*\s+натри\w*\b", "NaOH"),
    (r"\bедк\w*\s+кали\w*\b", "KOH"),
    (r"\bгидроксид\w*\s+кали\w*\b", "KOH"),
    (r"\bгидроксид\w*\s+лити\w*\b", "LiOH"),
    (r"\bгидроксид\w*\s+кальци\w*\b", "Ca(OH)2"),
    (r"\bгашен\w*\s+извест\w*\b", "Ca(OH)2"),
    (r"\bгидроксид\w*\s+мед\w*\s*(?:\(\s*i\s*\)|\bi\b)", "CuOH"),
    (r"\bгидроксид\w*\s+мед\w*\s*(?:\(\s*ii\s*\)|\bii\b)", "Cu(OH)2"),
    (r"\bгидроксид\w*\s+мед\w*\b", "Cu(OH)2"),
    (r"\bоксид\w*\s+серы\s*(?:\(\s*vi\s*\)|\bvi\b)", "SO3"),
    (r"\bвысш\w*\s+оксид\w*\s+серы\b", "SO3"),
    (r"\bоксид\w*\s+серы\s*(?:\(\s*iv\s*\)|\biv\b)", "SO2"),
    (r"\bоксид\w*\s+углерод\w*\s*(?:\(\s*iv\s*\)|\biv\b)", "CO2"),
    (r"\bдиоксид\w*\s+углерод\w*\b", "CO2"),
    (r"\bуглекисл\w*\s+газ\w*\b", "CO2"),
    (r"\bугарн\w*\s+газ\w*\b", "CO"),
    (r"\bоксид\w*\s+углерод\w*\s*(?:\(\s*ii\s*\)|\bii\b)", "CO"),
    (r"\bоксид\w*\s+кальци\w*\b", "CaO"),
    (r"\bнегашен\w*\s+извест\w*\b", "CaO"),
    (r"\bоксид\w*\s+натри\w*\b", "Na2O"),
    (r"\bоксид\w*\s+кали\w*\b", "K2O"),
    (r"\bоксид\w*\s+мед\w*\s*(?:\(\s*ii\s*\)|\bii\b)", "CuO"),
    (r"\bоксид\w*\s+мед\w*\b", "CuO"),
    (r"\bоксид\w*\s+алюмини\w*\b", "Al2O3"),
    (r"\bоксид\w*\s+цинк\w*\b", "ZnO"),
    (r"\bоксид\w*\s+желез\w*\s*(?:\(\s*iii\s*\)|\biii\b)", "Fe2O3"),
    (r"\bоксид\w*\s+желез\w*\s*(?:\(\s*ii\s*\)|\bii\b)", "FeO"),
    (r"\bоксид\w*\s+фосфор\w*\s*(?:\(\s*v\s*\)|\bv\b)", "P2O5"),
    (r"\bсульфат\w*\s+мед\w*\b", "CuSO4"),
    (r"\bкарбонат\w*\s+кальци\w*\b", "CaCO3"),
    (r"\bхлорид\w*\s+натри\w*\b", "NaCl"),
    (r"\bповаренн\w*\s+соль\w*\b", "NaCl"),
    (r"\bсульфат\w*\s+натри\w*\b", "Na2SO4"),
    (r"\bвод(?:а|ы|е|у|ой|ою)\b", "H2O"),
)

_FORMULA_KIND_LABELS = {
    "acidic_oxide": "кислотный оксид",
    "basic_oxide": "основной оксид",
    "amphoteric_oxide": "амфотерный оксид",
    "non_salt_oxide": "несолеобразующий оксид",
    "acid": "кислота",
    "base": "основание",
    "salt": "соль",
}
_FORMULA_CLASS_LOCALS = {
    "acidic_oxide": "AcidicOxide",
    "basic_oxide": "BasicOxide",
    "amphoteric_oxide": "AmphotericOxide",
    "non_salt_oxide": "NonSaltFormingOxide",
    "acid": "Acid",
    "base": "Base",
    "salt": "Salt",
}
_FORMULA_RULE_LOCALS = {
    "acidic_oxide": "RuleOxideFormulaClassification",
    "basic_oxide": "RuleOxideFormulaClassification",
    "amphoteric_oxide": "RuleOxideFormulaClassification",
    "non_salt_oxide": "RuleOxideFormulaClassification",
    "acid": "RuleAcidFormulaClassification",
    "base": "RuleBaseFormulaClassification",
    "salt": "RuleSaltFormulaClassification",
}

_OXIDE_ACIDS = {
    "SO3": "H2SO4",
    "SO2": "H2SO3",
    "CO2": "H2CO3",
    "P2O5": "H3PO4",
    "N2O5": "HNO3",
    "N2O3": "HNO2",
    "Cl2O7": "HClO4",
    "P2O3": "H3PO3",
    "CrO3": "H2CrO4",
    "Mn2O7": "HMnO4",
}
_OXIDE_ACIDS_INVERSE = {acid: oxide for oxide, acid in _OXIDE_ACIDS.items()}
RULE_IMPLEMENTATIONS: dict[str, str] = {
    "RuleMassConservation": "_fast_equation",
    "RuleElectronegativityBondType": "_fast_bond_type",
    "RuleOxidationStateSum": "_fast_oxidation_state",
    "RuleValenceFromFormula": "_fast_valence_from_formula",
    "RuleIonChargeEqualsValence": "_fast_ion_charge",
    "RuleOxideFormulaClassification": "_fast_formula_classification",
    "RuleAcidFormulaClassification": "_fast_formula_classification",
    "RuleBaseFormulaClassification": "_fast_formula_classification",
    "RuleSaltFormulaClassification": "_fast_formula_classification",
    "RuleOxideWaterReaction": "_fast_reaction_prediction, _fast_synthesis",
    "RuleNeutralizationReaction": "_fast_reaction_prediction",
    "RuleAcidBasicOxideReaction": "_fast_reaction_prediction",
    "RuleSaltAlkaliReaction": "_fast_reaction_prediction",
    "RuleMolarMassAndAmountRelations": "_fast_calculations",
    "RuleGasVolumeAndReactionStoichiometry": "_fast_calculations",
}
_OXIDE_RESIDUES = {
    "SO3": ("SO4", 2),
    "SO2": ("SO3", 2),
    "CO2": ("CO3", 2),
    "P2O5": ("PO4", 3),
    "N2O5": ("NO3", 1),
    "N2O3": ("NO2", 1),
    "SiO2": ("SiO3", 2),
    "Cl2O7": ("ClO4", 1),
    "CrO3": ("CrO4", 2),
    "Mn2O7": ("MnO4", 1),
    "P2O3": ("PO3", 3),
}
_ACID_RESIDUE_CHARGES = {
    "Cl": 1,
    "Br": 1,
    "I": 1,
    "F": 1,
    "NO3": 1,
    "NO2": 1,
    "ClO4": 1,
    "MnO4": 1,
    "HCO3": 1,
    "HSO4": 1,
    "SO4": 2,
    "SO3": 2,
    "CO3": 2,
    "SiO3": 2,
    "S": 2,
    "CrO4": 2,
    "Cr2O7": 2,
    "PO4": 3,
    "PO3": 3,
    "AsO4": 3,
    "N": 3,
    "P": 3,
}
_GAS_FORMULAS = {
    "H2",
    "O2",
    "N2",
    "Cl2",
    "F2",
    "O3",
    "CO2",
    "CO",
    "SO2",
    "SO3",
    "NO",
    "NO2",
    "N2O",
    "N2O3",
    "N2O5",
    "H2S",
    "HCl",
    "HF",
    "HBr",
    "HI",
    "NH3",
    "CH4",
    "C2H4",
    "C2H2",
    "Cl2O7",
}
_ACTIVE_BASIC_OXIDE_METALS = {"Li", "Na", "K", "Ca"}
_ALKALI_METALS = {"Li", "Na", "K", "Ca"}
_SALT_ALKALI_METALS = {"Li", "Na", "K"}
_INSOLUBLE_HYDROXIDE_METALS = {
    "Mg",
    "Al",
    "Zn",
    "Fe",
    "Cu",
    "Mn",
    "Pb",
    "Cr",
    "Be",
    "Ag",
}

_MOLAR_MASS_RE = re.compile(
    r"(?:молярн\w*\s+масс|молекулярн\w*\s+масс|"
    r"относительн\w*\s+молекулярн\w*\s+масс)"
)
_QUANTITY_RE = re.compile(
    r"(?<![A-Za-zА-Яа-я0-9.,])"
    r"(?P<value>\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>кг|грамм(?:а|ов)?|гр|г|молей|моля|моль|литров|литра|литр|л)"
    r"(?![A-Za-zА-Яа-я])",
    re.IGNORECASE,
)
_WANTS_MASS_RE = re.compile(
    r"(?:\bкаков\w*\s+масс|\bкакая\s+масс|\bнайд\w*\s+масс|"
    r"\bкакую\s+масс|\bчему\s+рав\w*\s+масс|"
    r"\bрассчита\w*\s+масс|\bопредели\w*\s+масс|"
    r"\bсколько\s+(?:грамм\w*|г)\b)",
    re.IGNORECASE,
)
_WANTS_AMOUNT_RE = re.compile(
    r"(?:\bкаков\w*\s+количеств|\bкакое\s+количеств\w*\s+веществ|"
    r"\bколичеств\w*\s+вещества\b|\bсколько\s+моль\b|"
    r"\bсколько\s+вещества\b|\bнайд\w*\s+количеств|"
    r"\bрассчита\w*\s+количеств|\bопредели\w*\s+количеств|"
    r"\bчему\s+рав\w*\s+количеств)",
    re.IGNORECASE,
)
_WANTS_VOLUME_RE = re.compile(
    r"(?:\bкакой\s+объем|\bкакую\s+объем|\bкаков\s+объем|"
    r"\bчему\s+рав\w*\s+объем|\bнайд\w*\s+объем|"
    r"\bрассчита\w*\s+объем|\bопредели\w*\s+объем|"
    r"\bсколько\s+литр\w*)",
    re.IGNORECASE,
)
_FORMATION_RE = re.compile(
    r"(?:образу\w*|получ\w*|выделя\w*|выход\w*)", re.IGNORECASE
)
_CONSUMPTION_RE = re.compile(
    r"(?:потребу\w*|необходим\w*|вступит\w*|израсходу\w*|"
    r"\bнужно\b|\bнужен\b|\bнужна\b)",
    re.IGNORECASE,
)
_TARGET_CLASS_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"кислотн\w*\s+оксид", "AcidicOxide"),
    (r"основн\w*\s+оксид", "BasicOxide"),
    (r"амфотерн\w*\s+оксид", "AmphotericOxide"),
    (r"несолеобразующ\w*\s+оксид", "NonSaltFormingOxide"),
    (r"кислот", "Acid"),
    (r"(?:основани|щелоч)", "Base"),
    (r"сол(?:ь|и|ей|ью|ями|ях)", "Salt"),
    (r"оксид", "Oxide"),
)


def _decimal_value(value) -> Decimal:
    return Decimal(str(value))


def _fmt_number(value) -> str:
    number = Decimal(value)
    if number == number.to_integral_value():
        text = str(number.quantize(Decimal(1)))
    else:
        text = format(number.normalize(), "f").rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _extract_formula_spans(question: str) -> list[tuple[int, int, str, dict[str, int]]]:
    text = _normalize_formula_digits(normalize_yo(question))
    spans: list[tuple[int, int, str, dict[str, int]]] = []
    for match in _FORMULA_EXTRACT_RE.finditer(text):
        token = match.group(1)
        if token in _ROMAN_VALUES:
            continue
        try:
            counts = chemistry.parse_formula(token)
        except chemistry.ChemicalReasoningError:
            continue
        if len(counts) == 1 and not re.search(r"\d", token):
            continue
        spans.append((match.start(1), match.end(1), token, counts))
    for pattern, formula in _COMMON_NAME_PATTERNS:
        open_spans = list(spans)
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if any(
                not (match.end() <= start or match.start() >= end)
                for start, end, _, _ in open_spans
            ):
                continue
            try:
                counts = chemistry.parse_formula(formula)
            except chemistry.ChemicalReasoningError:
                continue
            spans.append((match.start(), match.end(), formula, counts))
    spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    deduped: list[tuple[int, int, str, dict[str, int]]] = []
    seen_spans: set[tuple[int, int, str]] = set()
    for item in spans:
        key = (item[0], item[1], item[2])
        if key in seen_spans:
            continue
        seen_spans.add(key)
        deduped.append(item)
    return deduped


def _extract_formulas(question: str) -> list[tuple[str, dict[str, int]]]:
    result: list[tuple[str, dict[str, int]]] = []
    seen: set[str] = set()
    for _, _, formula, counts in _extract_formula_spans(question):
        if formula in seen:
            continue
        seen.add(formula)
        result.append((formula, counts))
    return result


def _element_kind(symbol: str, graph) -> str | None:
    types = {_local_name(item) for item in _types_of(graph, str(CHEM[symbol]))}
    if "Metal" in types:
        return "metal"
    if "Metalloid" in types:
        return "metalloid"
    if "Nonmetal" in types:
        return "nonmetal"
    return None


def _element_type_steps(counts: dict[str, int], graph, ontology) -> list[dict] | None:
    steps: list[dict] = []
    for symbol in sorted(counts):
        kind = _element_kind(symbol, graph)
        if kind is None:
            return None
        class_local = {
            "metal": "Metal",
            "metalloid": "Metalloid",
            "nonmetal": "Nonmetal",
        }[kind]
        class_uri = str(CHEM[class_local])
        uri = str(CHEM[symbol])
        label = _element_label(symbol, graph, ontology)
        steps.append(
            make_step(
                "ontology",
                (
                    f"В онтологии {label} ({symbol}) имеет тип "
                    f"«{_label_for(class_uri, graph, ontology)}»."
                ),
                ontology_source(
                    uri,
                    label=label,
                    object_uri=class_uri,
                    predicate="rdf:type",
                ),
            )
        )
    return steps


def _atomic_mass(symbol: str, graph) -> Decimal | None:
    values = set()
    for value in graph.objects(URIRef(str(CHEM[symbol])), CHEM.relativeAtomicMass):
        try:
            values.add(_decimal_value(value))
        except Exception:  # noqa: BLE001
            return None
    if len(values) != 1:
        return None
    return values.pop()


def _mass_facts_steps(
    counts_list: list[dict[str, int]], graph, ontology
) -> tuple[list[dict], dict[str, Decimal]] | None:
    symbols: set[str] = set()
    for counts in counts_list:
        symbols.update(counts)
    steps: list[dict] = []
    masses: dict[str, Decimal] = {}
    for symbol in sorted(symbols):
        if _element_kind(symbol, graph) is None:
            return None
        mass = _atomic_mass(symbol, graph)
        if mass is None:
            return None
        masses[symbol] = mass
        uri = str(CHEM[symbol])
        label = _element_label(symbol, graph, ontology)
        value_text = _fmt_number(mass)
        steps.append(
            make_step(
                "ontology",
                (
                    f"Относительная атомная масса {label} ({symbol}) "
                    f"равна {value_text}."
                ),
                ontology_source(
                    uri,
                    label=label,
                    predicate="relativeAtomicMass",
                    value=value_text,
                ),
            )
        )
    return steps, masses


def _molar_mass(
    formula: str, counts: dict[str, int], masses: dict[str, Decimal]
) -> tuple[Decimal, str]:
    total = Decimal(0)
    terms: list[str] = []
    for symbol, count in counts.items():
        mass = masses[symbol]
        total += mass * count
        if count == 1:
            terms.append(_fmt_number(mass))
        else:
            terms.append(f"{count}·{_fmt_number(mass)}")
    expression = " + ".join(terms)
    statement = (
        f"M({formula}) = {expression} = {_fmt_number(total)} г/моль."
    )
    return total, statement


def _formula_display(formula: str, graph, ontology) -> str:
    uri = str(CHEM[formula])
    entry = ontology.by_uri.get(uri)
    if entry is not None and entry.labels:
        return f"{entry.labels[0]} ({formula})"
    label = next(iter(graph.objects(URIRef(uri), RDFS.label)), None)
    if label is not None and str(label).strip():
        return f"{str(label).strip()} ({formula})"
    return formula


def _rule_quotes(rule_local: str, ontology) -> list[dict]:
    fields = _entry_source_fields(_rule_uri(rule_local), ontology)
    if not fields:
        return []
    quotes: list[dict] = []
    if fields.get("textbook_page"):
        quotes.append(
            {
                "text": str(fields["textbook_quote"]),
                "page": fields["textbook_page"],
                "chunk_id": f"ontology:{rule_local}:textbook",
            }
        )
    if fields.get("zommer_page"):
        quotes.append(
            {
                "text": str(fields["zommer_quote"]),
                "page": fields["zommer_page"],
                "chunk_id": f"ontology:{rule_local}:zommer",
                "source_type": "zommer",
            }
        )
    return quotes


def _merge_quotes(*groups: list[dict]) -> list[dict]:
    result: list[dict] = []
    seen: set[tuple] = set()
    for group in groups:
        for item in group:
            key = (
                item.get("source_type", "textbook"),
                item.get("page"),
                item.get("text"),
            )
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
    return result


def _append_rule_evidence_steps(
    steps: list[dict], rule_locals: list[str], ontology
) -> list[dict] | None:
    quotes: list[dict] = []
    for rule_local in rule_locals:
        rule_steps = _rule_and_citation_steps(rule_local, ontology)
        if not rule_steps:
            return None
        steps.extend(rule_steps)
        quotes.extend(_rule_quotes(rule_local, ontology))
    return quotes


def _acid_parts(formula: str, counts: dict[str, int], graph) -> dict | None:
    if formula in {"H2O", "H2O2"}:
        return None
    match = re.fullmatch(r"H(\d*)(.+)", formula)
    if not match:
        return None
    hydrogen_count = int(match.group(1)) if match.group(1) else 1
    residue = match.group(2)
    try:
        residue_counts = chemistry.parse_formula(residue)
    except chemistry.ChemicalReasoningError:
        return None
    if "H" in residue_counts:
        return None
    if counts.get("H") != hydrogen_count:
        return None
    combined = dict(residue_counts)
    combined["H"] = combined.get("H", 0) + hydrogen_count
    if combined != counts:
        return None
    for symbol in residue_counts:
        kind = _element_kind(symbol, graph)
        if kind not in {"nonmetal", "metalloid"}:
            return None
    known_charge = _ACID_RESIDUE_CHARGES.get(residue)
    if known_charge is not None and known_charge != hydrogen_count:
        return None
    return {
        "residue": residue,
        "charge": hydrogen_count,
        "hydrogen_count": hydrogen_count,
        "oxygen_containing": "O" in residue_counts,
    }


def _base_parts(formula: str, counts: dict[str, int], graph) -> dict | None:
    metal = ""
    oh_count = 0
    match = re.fullmatch(r"([A-Z][a-z]?)(\d*)\(OH\)(\d*)", formula)
    if match:
        metal = match.group(1)
        metal_count = int(match.group(2)) if match.group(2) else 1
        oh_count = int(match.group(3)) if match.group(3) else 1
        if metal_count != 1:
            return None
    else:
        match = re.fullmatch(r"([A-Z][a-z]?)OH", formula)
        if not match:
            return None
        metal = match.group(1)
        oh_count = 1
    if _element_kind(metal, graph) != "metal":
        return None
    if counts != {metal: 1, "O": oh_count, "H": oh_count}:
        return None
    return {
        "metal": metal,
        "oh_count": oh_count,
        "valence": oh_count,
        "soluble": metal in {"Li", "Na", "K"},
    }


def _residue_match(
    residue_counts: dict[str, int],
) -> tuple[str, int, int] | None:
    matches: list[tuple[str, int, int]] = []
    for residue, charge in _ACID_RESIDUE_CHARGES.items():
        try:
            reference = chemistry.parse_formula(residue)
        except chemistry.ChemicalReasoningError:
            continue
        if set(reference) != set(residue_counts):
            continue
        ratios = set()
        valid = True
        for symbol, count in reference.items():
            if residue_counts[symbol] % count != 0:
                valid = False
                break
            ratios.add(residue_counts[symbol] // count)
        if not valid or len(ratios) != 1:
            continue
        multiplier = ratios.pop()
        if multiplier < 1:
            continue
        matches.append((residue, charge, multiplier))
    if len(matches) != 1:
        return None
    return matches[0]


def _salt_parts(formula: str, counts: dict[str, int], graph) -> dict | None:
    if formula.startswith("(NH4)") or formula.startswith("NH4"):
        if formula.startswith("(NH4)"):
            match = re.fullmatch(r"\(NH4\)(\d*)(.+)", formula)
            if not match:
                return None
            ammonium_count = int(match.group(1)) if match.group(1) else 1
        else:
            rest = formula[3:]
            if not rest:
                return None
            ammonium_count = 1
        if ammonium_count < 1:
            return None
        residue_counts = dict(counts)
        for symbol, need in (("N", ammonium_count), ("H", 4 * ammonium_count)):
            available = residue_counts.get(symbol, 0)
            if available < need:
                return None
            remaining = available - need
            if remaining:
                residue_counts[symbol] = remaining
            else:
                residue_counts.pop(symbol, None)
        if not residue_counts:
            return None
        matched = _residue_match(residue_counts)
        if matched is None:
            return None
        residue, charge, residue_count = matched
        if charge * residue_count != ammonium_count:
            return None
        return {
            "metal": "NH4",
            "metal_count": ammonium_count,
            "valence": 1,
            "residue": residue,
            "residue_charge": charge,
            "residue_count": residue_count,
        }

    elements = list(counts)
    metals = [symbol for symbol in elements if _element_kind(symbol, graph) == "metal"]
    if len(metals) != 1:
        return None
    metal = metals[0]
    if metal == "H":
        return None
    metal_count = counts[metal]
    residue_counts = {
        symbol: count for symbol, count in counts.items() if symbol != metal
    }
    if not residue_counts:
        return None
    for symbol in residue_counts:
        if _element_kind(symbol, graph) is None:
            return None
    matched = _residue_match(residue_counts)
    if matched is None:
        return None
    residue, charge, residue_count = matched
    total_charge = charge * residue_count
    if total_charge % metal_count != 0:
        return None
    valence = total_charge // metal_count
    if not 1 <= valence <= 8:
        return None
    return {
        "metal": metal,
        "metal_count": metal_count,
        "valence": valence,
        "residue": residue,
        "residue_charge": charge,
        "residue_count": residue_count,
    }


def _classify_formula(
    formula: str, counts: dict[str, int], graph
) -> dict | None:
    if formula in {"H2O", "H2O2"}:
        return None
    if len(counts) < 2:
        return None

    if len(counts) == 2 and "O" in counts:
        other = next(symbol for symbol in counts if symbol != "O")
        kind = _element_kind(other, graph)
        if kind is None:
            return None
        if kind == "metal":
            if formula in {"Al2O3", "ZnO", "BeO"}:
                return {
                    "kind": "amphoteric_oxide",
                    "details": {"element": other, "metal": other},
                }
            if formula in {"CrO3", "Mn2O7"}:
                return {
                    "kind": "acidic_oxide",
                    "details": {"element": other, "metal": other},
                }
            return {
                "kind": "basic_oxide",
                "details": {"element": other, "metal": other},
            }
        if formula in {"CO", "NO", "N2O"}:
            return {
                "kind": "non_salt_oxide",
                "details": {"element": other},
            }
        return {
            "kind": "acidic_oxide",
            "details": {"element": other},
        }

    base = _base_parts(formula, counts, graph)
    if base is not None:
        return {"kind": "base", "details": base}

    acid = _acid_parts(formula, counts, graph)
    if acid is not None:
        return {"kind": "acid", "details": acid}

    salt = _salt_parts(formula, counts, graph)
    if salt is not None:
        return {"kind": "salt", "details": salt}

    return None


def _oxide_metal(
    formula: str, counts: dict[str, int], graph
) -> tuple[str, int, int] | None:
    if len(counts) != 2 or "O" not in counts:
        return None
    other = next(symbol for symbol in counts if symbol != "O")
    if _element_kind(other, graph) != "metal":
        return None
    return other, counts[other], counts["O"]


def _oxide_metal_valence(counts: dict[str, int]) -> int | None:
    other = next(symbol for symbol in counts if symbol != "O")
    metal_count = counts[other]
    oxygen_count = counts["O"]
    if metal_count <= 0:
        return None
    total = 2 * oxygen_count
    if total % metal_count != 0:
        return None
    return total // metal_count


def _base_formula(metal: str, valence: int) -> str:
    if valence == 1:
        return f"{metal}OH"
    return f"{metal}(OH){valence}"


def _combine_salt(metal: str, valence: int, residue: str, charge: int) -> str:
    divisor = gcd(valence, charge)
    metal_count = charge // divisor
    residue_count = valence // divisor
    metal_part = metal + (str(metal_count) if metal_count > 1 else "")
    try:
        residue_elements = chemistry.parse_formula(residue)
    except chemistry.ChemicalReasoningError:
        residue_elements = {residue: 1}
    if residue_count > 1 and len(residue_elements) > 1:
        residue_part = f"({residue}){residue_count}"
    elif residue_count > 1:
        residue_part = f"{residue}{residue_count}"
    else:
        residue_part = residue
    return metal_part + residue_part


def _salt_is_soluble(metal: str, residue: str) -> bool:
    if metal in {"Na", "K", "Li", "NH4"}:
        return True
    if residue in {"NO3", "NO2", "ClO4"}:
        return True
    if residue in {"Cl", "Br", "I"}:
        return metal not in {"Ag", "Pb"}
    if residue in {"SO4", "SO3"}:
        return metal not in {"Ag", "Pb", "Ba"}
    return False


def _predict_reaction_pair(
    formula_a: str,
    counts_a: dict[str, int],
    formula_b: str,
    counts_b: dict[str, int],
    graph,
) -> dict | None:
    if formula_a == formula_b:
        return None
    if formula_a == "H2O" or formula_b == "H2O":
        other_formula = formula_b if formula_a == "H2O" else formula_a
        other_counts = counts_b if formula_a == "H2O" else counts_a
        other_class = _classify_formula(other_formula, other_counts, graph)
        if other_class is None:
            return None
        if other_class["kind"] == "acidic_oxide":
            acid = _OXIDE_ACIDS.get(other_formula)
            if not acid:
                return None
            return {
                "rule_local": "RuleOxideWaterReaction",
                "products": [acid],
                "description": (
                    "Кислотный оксид реагирует с водой с образованием кислоты."
                ),
            }
        if other_class["kind"] == "basic_oxide":
            parts = _oxide_metal(other_formula, other_counts, graph)
            if parts is None:
                return None
            metal, _, _ = parts
            if metal not in _ACTIVE_BASIC_OXIDE_METALS:
                return None
            valence = _oxide_metal_valence(other_counts)
            if valence is None:
                return None
            return {
                "rule_local": "RuleOxideWaterReaction",
                "products": [_base_formula(metal, valence)],
                "description": (
                    "Основной оксид активного металла реагирует с водой "
                    "с образованием основания (щёлочи)."
                ),
            }
        return None

    class_a = _classify_formula(formula_a, counts_a, graph)
    class_b = _classify_formula(formula_b, counts_b, graph)
    if class_a is None or class_b is None:
        return None
    kind_a = class_a["kind"]
    kind_b = class_b["kind"]

    if {kind_a, kind_b} == {"acid", "base"}:
        acid_formula, acid_counts, acid_class = (
            (formula_a, counts_a, class_a)
            if kind_a == "acid"
            else (formula_b, counts_b, class_b)
        )
        base_class = class_b if kind_a == "acid" else class_a
        acid = _acid_parts(acid_formula, acid_counts, graph)
        if acid is None:
            return None
        base = base_class["details"]
        salt = _combine_salt(
            base["metal"],
            base["valence"],
            acid["residue"],
            acid["charge"],
        )
        return {
            "rule_local": "RuleNeutralizationReaction",
            "products": [salt, "H2O"],
            "description": (
                "Реакция нейтрализации: кислота и основание образуют "
                "соль и воду."
            ),
        }

    def _acidic_and_base() -> dict | None:
        if kind_a == "acidic_oxide" and kind_b == "base":
            oxide_formula = formula_a
            base_class = class_b
        elif kind_b == "acidic_oxide" and kind_a == "base":
            oxide_formula = formula_b
            base_class = class_a
        else:
            return None
        residue_info = _OXIDE_RESIDUES.get(oxide_formula)
        base = base_class["details"]
        if residue_info is None or base["metal"] not in _ALKALI_METALS:
            return None
        residue, charge = residue_info
        salt = _combine_salt(base["metal"], base["valence"], residue, charge)
        return {
            "rule_local": "RuleAcidBasicOxideReaction",
            "products": [salt, "H2O"],
            "description": (
                "Кислотный оксид и щёлочь образуют соль и воду."
            ),
        }

    predicted = _acidic_and_base()
    if predicted is not None:
        return predicted

    def _basic_oxide_and_acid() -> dict | None:
        if kind_a == "basic_oxide" and kind_b == "acid":
            oxide_formula, oxide_counts = formula_a, counts_a
            acid_formula, acid_counts = formula_b, counts_b
        elif kind_b == "basic_oxide" and kind_a == "acid":
            oxide_formula, oxide_counts = formula_b, counts_b
            acid_formula, acid_counts = formula_a, counts_a
        else:
            return None
        parts = _oxide_metal(oxide_formula, oxide_counts, graph)
        if parts is None:
            return None
        metal, _, _ = parts
        valence = _oxide_metal_valence(oxide_counts)
        acid = _acid_parts(acid_formula, acid_counts, graph)
        if valence is None or acid is None:
            return None
        salt = _combine_salt(
            metal, valence, acid["residue"], acid["charge"]
        )
        return {
            "rule_local": "RuleAcidBasicOxideReaction",
            "products": [salt, "H2O"],
            "description": (
                "Основной оксид и кислота образуют соль и воду."
            ),
        }

    predicted = _basic_oxide_and_acid()
    if predicted is not None:
        return predicted

    if {kind_a, kind_b} == {"salt", "base"}:
        if kind_a == "salt" and kind_b == "base":
            salt_class, base_class = class_a, class_b
        else:
            salt_class, base_class = class_b, class_a
        salt = salt_class["details"]
        base = base_class["details"]
        if base["metal"] not in _SALT_ALKALI_METALS:
            return None
        if salt["metal"] in {"NH4"}:
            return None
        if salt["metal"] == base["metal"]:
            return None
        if salt["metal"] not in _INSOLUBLE_HYDROXIDE_METALS:
            return None
        if not _salt_is_soluble(salt["metal"], salt["residue"]):
            return None
        new_base = _base_formula(salt["metal"], salt["valence"])
        new_salt = _combine_salt(
            base["metal"],
            base["valence"],
            salt["residue"],
            salt["residue_charge"],
        )
        return {
            "rule_local": "RuleSaltAlkaliReaction",
            "products": [new_base, new_salt],
            "description": (
                "Растворимая соль и щёлочь образуют нерастворимое основание "
                "и новую соль."
            ),
        }

    return None


def _balance_predicted_reaction(
    reactant_formulas: list[str], product_formulas: list[str]
) -> tuple[Any, str, str] | None:
    try:
        equation = chemistry.ChemicalEquation(
            left=tuple(
                chemistry.ReactionTerm(formula=formula, coefficient=1)
                for formula in reactant_formulas
            ),
            right=tuple(
                chemistry.ReactionTerm(formula=formula, coefficient=1)
                for formula in product_formulas
            ),
            arrow="=",
        )
        balanced = chemistry.balance_equation(equation)
    except chemistry.ChemicalReasoningError:
        return None
    return balanced, balanced.render(), balanced.render_atom_counts()


def _classification_extra_text(cls: dict) -> str:
    kind = cls["kind"]
    details = cls["details"]
    if kind == "acid":
        if details.get("oxygen_containing"):
            return "кислородсодержащая кислота"
        return "бескислородная кислота"
    if kind == "base" and details.get("soluble"):
        return "растворимое основание, щёлочь"
    return ""


def _fast_formula_classification(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    open_classification = bool(_CLASSIFY_OPEN_RE.search(low)) or bool(
        re.search(r"определ\w*\s+класс", low)
    )
    yes_no = False
    if not open_classification:
        if any(marker in low for marker in _CLASSIFY_YESNO_MARKERS):
            yes_no = True
        elif "?" in question and re.search(
            r"(?:^|\s)[-—–]\s*(?:это\s+)?", low
        ):
            yes_no = True
    if not open_classification and not yes_no:
        return None

    formulas = _extract_formulas(question)
    if len(formulas) != 1:
        return None
    formula, counts = formulas[0]
    cls = _classify_formula(formula, counts, graph)
    if cls is None:
        return None
    kind = cls["kind"]
    class_local = _FORMULA_CLASS_LOCALS[kind]
    class_uri = str(CHEM[class_local])
    rule_local = _FORMULA_RULE_LOCALS[kind]
    class_label = _label_for(class_uri, graph, ontology)
    display = _formula_display(formula, graph, ontology)
    detail_text = _classification_extra_text(cls)
    detail_suffix = f" ({detail_text})" if detail_text else ""

    element_steps = _element_type_steps(counts, graph, ontology)
    if element_steps is None:
        return None
    steps: list[dict] = list(element_steps)

    if yes_no:
        target_local = None
        for pattern, candidate in _TARGET_CLASS_PATTERNS:
            if re.search(pattern, low):
                target_local = candidate
                break
        if target_local is None:
            return None
        target_uri = str(CHEM[target_local])
        path = _subclass_path(graph, class_uri, target_uri)
        if path is None:
            return None
        target_label = _label_for(target_uri, graph, ontology)
        chain = _ancestor_chain(graph, class_uri)
        chain_labels = [_label_for(uri, graph, ontology) for uri in chain]
        answer = (
            f"Да, {display} относится к классу «{target_label}»"
            f"{detail_suffix}."
        )
        if len(chain_labels) > 1:
            answer += (
                " Цепочка классов онтологии: "
                + " → ".join(chain_labels)
                + "."
            )
        _append_evidence_steps(
            steps, class_uri, ontology, context="класс вещества"
        )
        rule_steps_quotes = _append_rule_evidence_steps(
            steps, [rule_local], ontology
        )
        if rule_steps_quotes is None:
            return None
        if len(path) > 1:
            for prev_uri, next_uri in zip(path, path[1:]):
                prev_label = _label_for(prev_uri, graph, ontology)
                next_label = _label_for(next_uri, graph, ontology)
                steps.append(
                    make_step(
                        "ontology",
                        (
                            f"Класс «{prev_label}» является подклассом класса "
                            f"«{next_label}» (rdfs:subClassOf)."
                        ),
                        ontology_source(
                            prev_uri,
                            label=prev_label,
                            object_uri=next_uri,
                            predicate="rdfs:subClassOf",
                        ),
                    )
                )
        computation = (
            f"{display}: по составу формулы и типу элементов вещество "
            f"отнесено к классу «{class_label}» ({_FORMULA_KIND_LABELS[kind]})."
        )
        steps.append(
            make_step("computation", computation, computation_source(computation))
        )
        premises = list(range(1, len(steps) + 1))
        steps.append(
            make_step(
                "conclusion",
                answer,
                derivation_source(premises),
                premises=premises,
            )
        )
        derivation = build_derivation(
            "formula_classification_fast_path",
            steps,
            reason=(
                "Класс вещества определён по формуле и правилу вывода онтологии."
            ),
        )
        uris = [str(CHEM[formula])] if str(CHEM[formula]) in individuals else []
        uris.extend([class_uri, *[str(CHEM[s]) for s in sorted(counts)]])
        uris.append(_rule_uri(rule_local))
        return _finalize_fast(
            question,
            definition="",
            answer=answer,
            explanation="",
            quotes=rule_steps_quotes,
            ontology_uris=uris,
            derivation=derivation,
        )

    chain = _ancestor_chain(graph, class_uri)
    chain_labels = [_label_for(uri, graph, ontology) for uri in chain]
    if chain:
        _append_evidence_steps(
            steps, class_uri, ontology, context="класс вещества"
        )
    rule_steps_quotes = _append_rule_evidence_steps(
        steps, [rule_local], ontology
    )
    if rule_steps_quotes is None:
        return None
    for prev_uri, next_uri in zip(chain, chain[1:]):
        prev_label = _label_for(prev_uri, graph, ontology)
        next_label = _label_for(next_uri, graph, ontology)
        steps.append(
            make_step(
                "ontology",
                (
                    f"Класс «{prev_label}» является подклассом класса "
                    f"«{next_label}» (rdfs:subClassOf)."
                ),
                ontology_source(
                    prev_uri,
                    label=prev_label,
                    object_uri=next_uri,
                    predicate="rdfs:subClassOf",
                ),
            )
        )
    computation = (
        f"{display}: по составу формулы и типу элементов вещество "
        f"отнесено к классу «{class_label}» ({_FORMULA_KIND_LABELS[kind]})."
    )
    steps.append(
        make_step("computation", computation, computation_source(computation))
    )
    answer = f"{display} относится к классу «{class_label}»{detail_suffix}."
    if len(chain_labels) > 1:
        answer += (
            " Цепочка классов онтологии: "
            + " → ".join(chain_labels)
            + "."
        )
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "formula_classification_fast_path",
        steps,
        reason=(
            "Класс вещества определён по формуле и правилу вывода онтологии."
        ),
    )
    uris = [str(CHEM[formula])] if str(CHEM[formula]) in individuals else []
    uris.extend([class_uri, *[str(CHEM[s]) for s in sorted(counts)]])
    uris.append(_rule_uri(rule_local))
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation="",
        quotes=rule_steps_quotes,
        ontology_uris=uris,
        derivation=derivation,
    )


def _fast_reaction_prediction(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    if _QUANTITY_RE.search(low) or _MOLAR_MASS_RE.search(low):
        return None
    if (
        _WANTS_MASS_RE.search(low)
        or _WANTS_AMOUNT_RE.search(low)
        or _WANTS_VOLUME_RE.search(low)
    ):
        return None
    formulas = _extract_formulas(question)
    if len(formulas) != 2:
        return None
    marker = bool(
        re.search(
            r"(?:реакц|взаимодейств|реагир|уравнен|получ\w*\s+при|"
            r"образу\w*\s+при)",
            low,
        )
    )
    if not marker and "+" not in question:
        return None
    (formula_a, counts_a), (formula_b, counts_b) = formulas
    predicted = _predict_reaction_pair(
        formula_a, counts_a, formula_b, counts_b, graph
    )
    if predicted is None:
        return None
    balanced_result = _balance_predicted_reaction(
        [formula_a, formula_b], predicted["products"]
    )
    if balanced_result is None:
        return None
    balanced, equation_text, atom_counts_text = balanced_result

    class_parts: list[str] = []
    uris: list[str] = []
    for formula, counts in formulas:
        if formula == "H2O":
            class_parts.append(f"{formula} — вода")
            continue
        cls = _classify_formula(formula, counts, graph)
        if cls is None:
            return None
        class_local = _FORMULA_CLASS_LOCALS[cls["kind"]]
        class_uri = str(CHEM[class_local])
        class_label = _label_for(class_uri, graph, ontology)
        class_parts.append(f"{formula} — {_FORMULA_KIND_LABELS[cls['kind']]}")
        uris.append(class_uri)
        if str(CHEM[formula]) in individuals:
            uris.append(str(CHEM[formula]))
        for symbol in sorted(counts):
            uris.append(str(CHEM[symbol]))

    steps: list[dict] = []
    all_counts: dict[str, int] = {}
    for _, counts in formulas:
        all_counts.update(counts)
    element_steps = _element_type_steps(all_counts, graph, ontology)
    if element_steps is None:
        return None
    steps.extend(element_steps)
    rule_local = predicted["rule_local"]
    rule_quotes = _append_rule_evidence_steps(steps, [rule_local], ontology)
    if rule_quotes is None:
        return None
    classification_text = "Классы реагентов: " + "; ".join(class_parts) + "."
    steps.append(
        make_step(
            "computation",
            classification_text,
            computation_source(classification_text),
        )
    )
    balance_text = (
        f"Уравнение реакции: {equation_text}. "
        f"Проверка сохранения атомов: {atom_counts_text}."
    )
    steps.append(
        make_step(
            "computation", balance_text, computation_source(balance_text)
        )
    )
    answer = (
        f"{predicted['description']} Уравнение реакции: {equation_text}."
    )
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "reaction_prediction_fast_path",
        steps,
        reason=(
            "Тип реакции определён по классам реагентов, коэффициенты — "
            "балансировкой уравнения."
        ),
    )
    uris.append(_rule_uri(rule_local))
    deduped_uris = list(dict.fromkeys(uris))
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=classification_text,
        quotes=rule_quotes,
        ontology_uris=deduped_uris,
        derivation=derivation,
    )


def _find_quantities(text: str) -> list[dict]:
    quantities: list[dict] = []
    for match in _QUANTITY_RE.finditer(text):
        unit = match.group("unit").lower()
        after = text[match.end() : match.end() + 12]
        if unit in {"г", "гр"} and re.match(r"\s*/\s*моль", after):
            continue
        value = Decimal(match.group("value").replace(",", "."))
        if unit == "кг":
            kind = "mass"
            value *= Decimal(1000)
        elif unit.startswith("г"):
            kind = "mass"
        elif unit.startswith("мол"):
            kind = "amount"
        else:
            kind = "volume"
        quantities.append(
            {
                "kind": kind,
                "value": value,
                "unit": unit,
                "start": match.start(),
                "end": match.end(),
            }
        )
    return quantities


def _nearest_formula_for_quantity(
    quantity: dict,
    spans: list[tuple[int, int, str, dict[str, int]]],
) -> str | None:
    best_formula = None
    best_gap: int | None = None
    tied = False
    for start, end, formula, _ in spans:
        if start >= quantity["end"]:
            gap = start - quantity["end"]
        elif end <= quantity["start"]:
            gap = quantity["start"] - end
        else:
            gap = 0
        if gap > 50:
            continue
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_formula = formula
            tied = False
        elif gap == best_gap and formula != best_formula:
            tied = True
    if tied:
        return None
    return best_formula


def _wants_kinds(low: str) -> list[str]:
    kinds: list[str] = []
    if _WANTS_MASS_RE.search(low):
        kinds.append("mass")
    if _WANTS_AMOUNT_RE.search(low):
        kinds.append("amount")
    if _WANTS_VOLUME_RE.search(low):
        kinds.append("volume")
    return kinds


def _normal_conditions_conflict(low: str) -> bool:
    if not re.search(r"(?:температур|давлен|°c|atm|атм)", low):
        return False
    return not re.search(
        r"(?:нормальн\w*\s+услови|н\.?\s*у\.?)", low
    )


def _fast_calculations(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    text = normalize_yo(question)
    spans = _extract_formula_spans(question)
    formulas = _extract_formulas(question)
    quantities = _find_quantities(text)

    if _MOLAR_MASS_RE.search(low):
        if len(formulas) != 1 or quantities:
            return None
        formula, counts = formulas[0]
        steps: list[dict] = []
        rule_quotes = _append_rule_evidence_steps(
            steps, ["RuleMolarMassAndAmountRelations"], ontology
        )
        if rule_quotes is None:
            return None
        facts = _mass_facts_steps([counts], graph, ontology)
        if facts is None:
            return None
        mass_steps, masses = facts
        steps.extend(mass_steps)
        molar_mass, calculation = _molar_mass(formula, counts, masses)
        steps.append(
            make_step(
                "computation", calculation, computation_source(calculation)
            )
        )
        answer = f"Молярная масса {formula} равна {_fmt_number(molar_mass)} г/моль."
        premises = list(range(1, len(steps) + 1))
        steps.append(
            make_step(
                "conclusion",
                answer,
                derivation_source(premises),
                premises=premises,
            )
        )
        derivation = build_derivation(
            "calculation_fast_path",
            steps,
            reason="Молярная масса вычислена по относительным атомным массам.",
        )
        return _finalize_fast(
            question,
            definition="",
            answer=answer,
            explanation=calculation,
            quotes=rule_quotes,
            ontology_uris=[
                _rule_uri("RuleMolarMassAndAmountRelations"),
                *[str(CHEM[s]) for s in sorted(counts)],
            ],
            derivation=derivation,
        )

    target_kinds = _wants_kinds(low)
    if len(target_kinds) != 1:
        return None
    target_kind = target_kinds[0]
    if len(quantities) != 1:
        return None
    quantity = quantities[0]
    if _normal_conditions_conflict(low):
        return None

    if len(formulas) == 1:
        formula, counts = formulas[0]
        known_kind = quantity["kind"]
        if known_kind == target_kind:
            return None
        if (
            known_kind == "volume" or target_kind == "volume"
        ) and formula not in _GAS_FORMULAS:
            return None
        rule_locals: list[str] = []
        needs_molar_mass = known_kind == "mass" or target_kind == "mass"
        if needs_molar_mass:
            rule_locals.append("RuleMolarMassAndAmountRelations")
        if known_kind == "volume" or target_kind == "volume":
            rule_locals.append("RuleGasVolumeAndReactionStoichiometry")
        if not rule_locals:
            return None
        steps = []
        rule_quotes = _append_rule_evidence_steps(steps, rule_locals, ontology)
        if rule_quotes is None:
            return None
        masses: dict[str, Decimal] = {}
        molar_mass: Decimal | None = None
        if needs_molar_mass:
            facts = _mass_facts_steps([counts], graph, ontology)
            if facts is None:
                return None
            mass_steps, masses = facts
            steps.extend(mass_steps)
            molar_mass, calculation = _molar_mass(formula, counts, masses)
            steps.append(
                make_step(
                    "computation",
                    calculation,
                    computation_source(calculation),
                )
            )

        value = quantity["value"]
        if known_kind == "mass":
            assert molar_mass is not None
            moles = value / molar_mass
            conversion = (
                f"n({formula}) = m / M = {_fmt_number(value)} / "
                f"{_fmt_number(molar_mass)} = {_fmt_number(moles)} моль."
            )
            steps.append(
                make_step(
                    "computation", conversion, computation_source(conversion)
                )
            )
        elif known_kind == "amount":
            moles = value
        else:
            moles = value / Decimal("22.4")
            conversion = (
                f"n({formula}) = V / V_m = {_fmt_number(value)} / 22,4 = "
                f"{_fmt_number(moles)} моль (н. у.)."
            )
            steps.append(
                make_step(
                    "computation", conversion, computation_source(conversion)
                )
            )

        explanation = ""
        if target_kind == "amount":
            answer = f"Количество вещества n({formula}) = {_fmt_number(moles)} моль."
        elif target_kind == "mass":
            assert molar_mass is not None
            result = moles * molar_mass
            explanation = (
                f"m({formula}) = n·M = {_fmt_number(moles)}·"
                f"{_fmt_number(molar_mass)} = {_fmt_number(result)} г."
            )
            steps.append(
                make_step(
                    "computation",
                    explanation,
                    computation_source(explanation),
                )
            )
            answer = f"Масса m({formula}) = {_fmt_number(result)} г."
        else:
            result = moles * Decimal("22.4")
            explanation = (
                f"V({formula}) = n·V_m = {_fmt_number(moles)}·22,4 = "
                f"{_fmt_number(result)} л (н. у.)."
            )
            steps.append(
                make_step(
                    "computation",
                    explanation,
                    computation_source(explanation),
                )
            )
            answer = f"Объём V({formula}) = {_fmt_number(result)} л (н. у.)."

        premises = list(range(1, len(steps) + 1))
        steps.append(
            make_step(
                "conclusion",
                answer,
                derivation_source(premises),
                premises=premises,
            )
        )
        derivation = build_derivation(
            "calculation_fast_path",
            steps,
            reason="Расчёт выполнен по формулам количества вещества.",
        )
        uris = [
            *(_rule_uri(rule) for rule in rule_locals),
            str(CHEM[formula]) if str(CHEM[formula]) in individuals else "",
            *[str(CHEM[s]) for s in sorted(counts)],
        ]
        return _finalize_fast(
            question,
            definition="",
            answer=answer,
            explanation=explanation,
            quotes=rule_quotes,
            ontology_uris=[uri for uri in uris if uri],
            derivation=derivation,
        )

    # Stoichiometry by a predicted reaction equation.
    if len(formulas) < 2:
        return None
    known_formula = _nearest_formula_for_quantity(quantity, spans)
    if known_formula is None:
        return None
    counts_by_formula = {formula: counts for formula, counts in formulas}
    candidates: list[tuple[Any, dict, str, str, dict, dict]] = []
    for index, (formula_a, counts_a) in enumerate(formulas):
        for formula_b, counts_b in formulas[index + 1 :]:
            predicted = _predict_reaction_pair(
                formula_a, counts_a, formula_b, counts_b, graph
            )
            if predicted is None:
                continue
            if known_formula not in {formula_a, formula_b}:
                continue
            balanced_result = _balance_predicted_reaction(
                [formula_a, formula_b], predicted["products"]
            )
            if balanced_result is None:
                continue
            balanced, equation_text, atom_counts_text = balanced_result
            candidates.append(
                (
                    balanced,
                    predicted,
                    formula_a,
                    formula_b,
                    counts_a,
                    counts_b,
                )
            )
    if len(candidates) != 1:
        return None
    (
        balanced,
        predicted,
        formula_a,
        formula_b,
        counts_a,
        counts_b,
    ) = candidates[0]
    equation_text = balanced.render()
    atom_counts_text = balanced.render_atom_counts()
    reactant_set = {term.formula for term in balanced.equation.left}
    product_set = {term.formula for term in balanced.equation.right}
    if known_formula not in reactant_set:
        return None
    explicit_formulas = {formula for formula, _ in formulas}

    target_formula = None
    if _FORMATION_RE.search(low):
        product_candidates = [
            formula
            for formula in explicit_formulas
            if formula in product_set and formula != known_formula
        ]
        if len(product_candidates) == 1:
            target_formula = product_candidates[0]
        elif not product_candidates:
            inferred = [formula for formula in predicted["products"] if formula != "H2O"]
            if len(inferred) == 1:
                target_formula = inferred[0]
    elif _CONSUMPTION_RE.search(low):
        reactant_candidates = [
            formula for formula in reactant_set if formula != known_formula
        ]
        if len(reactant_candidates) == 1:
            target_formula = reactant_candidates[0]
    else:
        remaining = [
            formula
            for formula in explicit_formulas
            if formula != known_formula
            and (formula in reactant_set or formula in product_set)
        ]
        if len(remaining) == 1:
            target_formula = remaining[0]
    if target_formula is None:
        return None
    if target_formula not in reactant_set and target_formula not in product_set:
        return None
    if target_kind == "volume" and target_formula not in _GAS_FORMULAS:
        return None
    if quantity["kind"] == "volume" and known_formula not in _GAS_FORMULAS:
        return None

    rule_locals = [predicted["rule_local"]]
    needs_molar_mass = quantity["kind"] == "mass" or target_kind == "mass"
    if needs_molar_mass:
        rule_locals.append("RuleMolarMassAndAmountRelations")
    rule_locals.append("RuleGasVolumeAndReactionStoichiometry")
    rule_locals = list(dict.fromkeys(rule_locals))
    steps = []
    rule_quotes = _append_rule_evidence_steps(steps, rule_locals, ontology)
    if rule_quotes is None:
        return None

    counts_needed: list[dict[str, int]] = []
    if quantity["kind"] == "mass":
        counts_needed.append(counts_by_formula[known_formula])
    if target_kind == "mass":
        if target_formula not in counts_by_formula:
            try:
                counts_by_formula[target_formula] = chemistry.parse_formula(
                    target_formula
                )
            except chemistry.ChemicalReasoningError:
                return None
        counts_needed.append(counts_by_formula[target_formula])
    masses: dict[str, Decimal] = {}
    if counts_needed:
        facts = _mass_facts_steps(counts_needed, graph, ontology)
        if facts is None:
            return None
        mass_steps, masses = facts
        steps.extend(mass_steps)

    known_molar_mass: Decimal | None = None
    if quantity["kind"] == "mass":
        known_counts = counts_by_formula[known_formula]
        known_molar_mass, calculation = _molar_mass(
            known_formula, known_counts, masses
        )
        steps.append(
            make_step("computation", calculation, computation_source(calculation))
        )
        known_moles = quantity["value"] / known_molar_mass
        conversion = (
            f"n({known_formula}) = m / M = {_fmt_number(quantity['value'])} / "
            f"{_fmt_number(known_molar_mass)} = {_fmt_number(known_moles)} моль."
        )
        steps.append(
            make_step("computation", conversion, computation_source(conversion))
        )
    elif quantity["kind"] == "amount":
        known_moles = quantity["value"]
    else:
        known_moles = quantity["value"] / Decimal("22.4")
        conversion = (
            f"n({known_formula}) = V / V_m = {_fmt_number(quantity['value'])} / "
            f"22,4 = {_fmt_number(known_moles)} моль (н. у.)."
        )
        steps.append(
            make_step("computation", conversion, computation_source(conversion))
        )

    coefficients: dict[str, int] = {}
    for term in (*balanced.equation.left, *balanced.equation.right):
        coefficients[term.formula] = term.coefficient
    known_coefficient = coefficients.get(known_formula)
    target_coefficient = coefficients.get(target_formula)
    if not known_coefficient or not target_coefficient:
        return None
    target_moles = (
        known_moles * Decimal(target_coefficient) / Decimal(known_coefficient)
    )
    ratio_text = (
        f"По уравнению реакции {equation_text}: "
        f"n({target_formula}) = n({known_formula}) · "
        f"{target_coefficient} / {known_coefficient} = "
        f"{_fmt_number(known_moles)} · {target_coefficient} / "
        f"{known_coefficient} = {_fmt_number(target_moles)} моль."
    )
    steps.append(
        make_step(
            "computation",
            f"Уравнение реакции: {equation_text}. "
            f"Проверка сохранения атомов: {atom_counts_text}.",
            computation_source(
                f"Уравнение реакции: {equation_text}. "
                f"Проверка сохранения атомов: {atom_counts_text}."
            ),
        )
    )
    steps.append(
        make_step("computation", ratio_text, computation_source(ratio_text))
    )

    if target_kind == "amount":
        answer = (
            f"По уравнению {equation_text}: количество вещества "
            f"n({target_formula}) = {_fmt_number(target_moles)} моль."
        )
    elif target_kind == "mass":
        target_counts = counts_by_formula[target_formula]
        target_molar_mass, calculation = _molar_mass(
            target_formula, target_counts, masses
        )
        steps.append(
            make_step(
                "computation", calculation, computation_source(calculation)
            )
        )
        result = target_moles * target_molar_mass
        calculation = (
            f"m({target_formula}) = n·M = {_fmt_number(target_moles)}·"
            f"{_fmt_number(target_molar_mass)} = {_fmt_number(result)} г."
        )
        steps.append(
            make_step("computation", calculation, computation_source(calculation))
        )
        answer = (
            f"По уравнению {equation_text}: масса {target_formula} "
            f"равна {_fmt_number(result)} г."
        )
    else:
        result = target_moles * Decimal("22.4")
        calculation = (
            f"V({target_formula}) = n·V_m = {_fmt_number(target_moles)}·22,4 = "
            f"{_fmt_number(result)} л (н. у.)."
        )
        steps.append(
            make_step("computation", calculation, computation_source(calculation))
        )
        answer = (
            f"По уравнению {equation_text}: объём {target_formula} "
            f"равен {_fmt_number(result)} л (н. у.)."
        )

    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "calculation_fast_path",
        steps,
        reason=(
            "Расчёт выполнен по уравнению реакции и формулам количества "
            "вещества."
        ),
    )
    uris = [_rule_uri(rule) for rule in rule_locals]
    for formula, _ in formulas:
        if str(CHEM[formula]) in individuals:
            uris.append(str(CHEM[formula]))
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=ratio_text,
        quotes=rule_quotes,
        ontology_uris=list(dict.fromkeys(uris)),
        derivation=derivation,
    )


_SYNTH_TRIGGER_RE = re.compile(
    r"\b(?:получени\w*|получить|получите|получу|получим|получают|синтез\w*)\b",
    re.IGNORECASE,
)
_SYNTH_SOURCE_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\bсер(?:а|ы|е|у|ой)\b", "S"),
    (r"\bкислород\w*", "O2"),
    (r"\bвод(?:а|ы|е|у|ой)\b", "H2O"),
    (r"\bводород(?:а|у|ом|е)?\b", "H2"),
    (r"\bфосфор(?:а|у|ом|е)?\b", "P"),
    (r"\bхлор(?:а|у|ом|е)?\b", "Cl2"),
    (r"\bсернист\w*\s+газ\w*", "SO2"),
    (r"\bдиоксид\s+серы\b", "SO2"),
    (r"\bтриоксид\s+серы\b", "SO3"),
    (r"\bсерный\s+ангидрид\b", "SO3"),
    (r"\bвысш\w*\s+оксид\s+серы\b", "SO3"),
    (r"\bоксид\s+серы\s*\(\s*vi\s*\)", "SO3"),
    (r"\bоксид\s+серы\s*\(\s*iv\s*\)", "SO2"),
    (r"\bуглекисл\w*\s+газ\w*", "CO2"),
    (r"\bдиоксид\s+углерода\b", "CO2"),
    (r"\bоксид\s+серы\b", "SO3"),
    (r"\bоксид\w*\s+кальци\w*\b", "CaO"),
)
_SYNTH_TARGET_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bсероводородн\w*\s+кислот\w*", "H2S"),
    (r"\bсернист\w*\s+кислот\w*", "H2SO3"),
    (r"\bсерн\w*\s+кислот\w*", "H2SO4"),
    (r"\bугольн\w*\s+кислот\w*", "H2CO3"),
    (r"\bфосфорн\w*\s+кислот\w*", "H3PO4"),
    (r"\bсолян\w*\s+кислот\w*", "HCl"),
    (r"\bхлороводородн\w*\s+кислот\w*", "HCl"),
    (r"\bхлороводород\w*", "HCl"),
    (r"\bазотн\w*\s+кислот\w*", "HNO3"),
    (r"\bазотист\w*\s+кислот\w*", "HNO2"),
    (r"\bгидроксид\w*\s+кальци\w*", "Ca(OH)2"),
)
_SYNTH_STAGE_EXPLANATIONS: dict[tuple[tuple[str, ...], tuple[str, ...]], str] = {
    (("S", "O2"), ("SO2",)): "Сера сгорает в кислороде до диоксида серы (SO2).",
    (("SO2", "O2"), ("SO3",)): (
        "Диоксид серы окисляется кислородом до триоксида серы (SO3) "
        "на ванадиевом катализаторе при 450 °C."
    ),
    (("SO3", "H2O"), ("H2SO4",)): (
        "Триоксид серы энергично реагирует с водой, образуя серную кислоту (H2SO4)."
    ),
    (("SO2", "H2O"), ("H2SO3",)): (
        "Диоксид серы реагирует с водой с образованием сернистой кислоты (H2SO3)."
    ),
    (("CO2", "H2O"), ("H2CO3",)): (
        "Углекислый газ реагирует с водой с образованием угольной кислоты (H2CO3)."
    ),
    (("CaO", "H2O"), ("Ca(OH)2",)): (
        "Оксид кальция (негашёная известь) реагирует с водой с образованием "
        "гидроксида кальция — гашёной извести (Ca(OH)2); реакцию называют "
        "гашением извести."
    ),
    (("P", "O2"), ("P2O5",)): (
        "Фосфор сгорает в кислороде с образованием оксида фосфора(V) (P2O5)."
    ),
    (("P2O5", "H2O"), ("H3PO4",)): (
        "Оксид фосфора(V) взаимодействует с водой с образованием фосфорной кислоты (H3PO4)."
    ),
    (("H2", "Cl2"), ("HCl",)): (
        "Водород взаимодействует с хлором с образованием хлороводорода (HCl); "
        "растворяя хлороводород в воде, получают соляную кислоту."
    ),
}
_SYNTH_DEFAULT_SOURCES: dict[str, tuple[str, ...]] = {
    "H2SO4": ("S",),
    "H2SO3": ("S",),
    "H3PO4": ("P",),
    "H2CO3": ("CO2",),
    "HCl": ("Cl2", "H2"),
    "Ca(OH)2": ("CaO",),
}
_SYNTH_STAGE_TEXTBOOK_QUOTES: dict[
    tuple[tuple[str, ...], tuple[str, ...]], list[tuple[int, str]]
] = {
    (("P", "O2"), ("P2O5",)): [(51, "4P + 5O2 = 2P2O5")],
    (("P2O5", "H2O"), ("H3PO4",)): [(51, "P2O5 + 3H2O = 2H3PO4")],
    (("CaO", "H2O"), ("Ca(OH)2",)): [
        (91, "CaO + H2O = Ca(OH)2"),
    ],
    (("H2", "Cl2"), ("HCl",)): [
        (110, "H2 + Cl2 = 2HCl"),
        (
            77,
            "Растворив его в воде, они получили кислоту, которую назвали соляной кислотой",
        ),
    ],
}
_SYNTH_STAGE_ZOMMER_QUOTES: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[int, str]]] = {
    (("S", "O2"), ("SO2",)): [(160, "сгорает голубым пламенем до диоксида серы")],
    (("SO2", "O2"), ("SO3",)): [
        (161, "Взаимодействует с кислородом с образованием триоксида серы"),
        (251, "смешанным ванадиевым катализатором при температуре 450°С"),
    ],
    (("SO3", "H2O"), ("H2SO4",)): [
        (161, "очень энергично реагирует с водой с образованием серной кислоты")
    ],
}


def _synth_target_formula(text: str) -> str | None:
    for pattern, formula in _SYNTH_TARGET_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return formula
    return None


def _ontology_entry_formula(entry) -> str | None:
    """Return the canonical chemical formula for an ontology individual."""
    for label in (*entry.labels, *entry.alt_labels):
        formulas = _extract_formulas(label)
        if formulas:
            return formulas[0][0]
    local = entry.local_name
    if not re.fullmatch(r"[A-Za-z0-9()]+", local):
        return None
    try:
        counts = chemistry.parse_formula(local)
    except chemistry.ChemicalReasoningError:
        return None
    if len(counts) >= 2 or re.search(r"\d", local):
        return local
    return None


_SYNTH_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9₀-₉]+")
_SYNTH_IZ_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё-])из(?![A-Za-zА-Яа-яЁё-])",
    re.IGNORECASE,
)


def _stemic_tokens_with_spans(text: str) -> list[tuple[int, int, str]]:
    normalized = normalize_yo(text)
    return [
        (match.start(), match.end(), _class_token_stem(match.group(0)))
        for match in _SYNTH_TOKEN_RE.finditer(normalized)
    ]


def _ontology_stemic_mentions(
    text: str,
    ontology,
    individuals: set[str] | None = None,
) -> list[tuple[int, int, str]]:
    """Match ontology labels/altLabels by token stems, including ellipsis.

    Multiword aliases are matched as inflected token sequences.  A two-word
    alias may also be shortened to its first word ("гашёная" for "гашёная
    известь") when that first word is unique among ontology aliases and the
    head word is Cyrillic, so formula-like labels such as "Сера S₈" are not
    turned into ambiguous ellipses.
    """
    tokens = _stemic_tokens_with_spans(text)
    if not tokens:
        return []
    stems = [stem for _, _, stem in tokens]
    alias_specs: list[tuple[tuple[str, ...], str]] = []
    ellipsis_candidates: list[tuple[str, str]] = []
    prefix_formulas: dict[str, set[str]] = {}
    seen_aliases: set[tuple[tuple[str, ...], str]] = set()
    for entry in ontology.entries:
        if entry.is_rule:
            continue
        if individuals is not None and entry.uri not in individuals:
            continue
        formula = _ontology_entry_formula(entry)
        if formula is None:
            continue
        for label in (*entry.labels, *entry.alt_labels):
            for variant in _alias_variants(label):
                raw_tokens = _SYNTH_TOKEN_RE.findall(
                    normalize_yo(variant).lower()
                )
                if len(raw_tokens) < 2:
                    continue
                alias_stems = tuple(
                    _class_token_stem(token) for token in raw_tokens
                )
                if "веществ" in alias_stems:
                    continue
                key = (alias_stems, formula)
                if key in seen_aliases:
                    continue
                seen_aliases.add(key)
                alias_specs.append((alias_stems, formula))
                prefix_formulas.setdefault(alias_stems[0], set()).add(formula)
                if len(raw_tokens) == 2 and re.fullmatch(
                    r"[а-я]+", raw_tokens[1]
                ):
                    ellipsis_candidates.append((alias_stems[0], formula))
    ellipsis_specs: dict[str, str] = {}
    for prefix_stem, formula in ellipsis_candidates:
        if len(prefix_formulas.get(prefix_stem, set())) != 1:
            continue
        ellipsis_specs.setdefault(prefix_stem, formula)

    spans: list[tuple[int, int, str]] = []
    for alias_stems, formula in alias_specs:
        width = len(alias_stems)
        if width > len(stems):
            continue
        for index in range(len(stems) - width + 1):
            if tuple(stems[index : index + width]) == alias_stems:
                spans.append(
                    (
                        tokens[index][0],
                        tokens[index + width - 1][1],
                        formula,
                    )
                )
    for index, (start, end, stem) in enumerate(tokens):
        formula = ellipsis_specs.get(stem)
        if formula is not None:
            spans.append((start, end, formula))
    return spans


def _best_stemic_individual(
    question: str,
    ontology,
    individuals: set[str],
    *,
    predicate: Callable[[str], bool] | None = None,
) -> str | None:
    """Resolve ontology individuals by inflected labels/altLabels and ellipsis."""
    mentions = _ontology_stemic_mentions(question, ontology, individuals)
    if not mentions:
        return None
    formula_to_uris: dict[str, list[str]] = {}
    for uri in sorted(individuals):
        if predicate is not None and not predicate(uri):
            continue
        entry = ontology.by_uri.get(uri)
        if entry is None or entry.is_rule:
            continue
        formula = _ontology_entry_formula(entry)
        if formula is not None:
            formula_to_uris.setdefault(formula, []).append(uri)
    best_by_uri: dict[str, int] = {}
    for start, end, formula in mentions:
        uris = formula_to_uris.get(formula, [])
        if len(uris) != 1:
            continue
        uri = uris[0]
        best_by_uri[uri] = max(best_by_uri.get(uri, 0), end - start)
    if not best_by_uri:
        return None
    max_length = max(best_by_uri.values())
    winners = [
        uri for uri, length in best_by_uri.items() if length == max_length
    ]
    return winners[0] if len(winners) == 1 else None


def _synthesis_mentions(
    question: str,
    ontology,
    individuals: set[str],
) -> list[tuple[int, int, str]]:
    """Collect non-overlapping substance mentions with source positions."""
    text = normalize_yo(question)
    raw: list[tuple[int, int, int, str]] = []
    for start, end, formula, _counts in _extract_formula_spans(question):
        raw.append((0, start, end, formula))
    for priority, patterns in (
        (1, _SYNTH_TARGET_PATTERNS),
        (2, _SYNTH_SOURCE_ALIASES),
    ):
        for pattern, formula in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                raw.append((priority, match.start(), match.end(), formula))
    for start, end, formula in _ontology_stemic_mentions(
        text, ontology, individuals
    ):
        raw.append((3, start, end, formula))
    raw.sort(
        key=lambda item: (
            -(item[2] - item[1]),
            item[0],
            item[1],
            item[3],
        )
    )
    selected: list[tuple[int, int, str]] = []
    for _priority, start, end, formula in raw:
        if any(
            not (end <= selected_end or start >= selected_start)
            for selected_start, selected_end, _ in selected
        ):
            continue
        selected.append((start, end, formula))
    selected.sort(key=lambda item: (item[0], item[1]))
    return selected


def _synthesis_roles(
    text: str,
    mentions: list[tuple[int, int, str]],
    target_hint: str | None,
) -> tuple[str, set[str], bool] | None:
    """Split mentions into the synthesis target and source substances."""

    def unique_formulas(items: list[tuple[int, int, str]]) -> list[str]:
        result: list[str] = []
        for _, _, formula in items:
            if formula not in result:
                result.append(formula)
        return result

    iz_match = _SYNTH_IZ_RE.search(text)
    if iz_match is None:
        unique = unique_formulas(mentions)
        if target_hint is not None and target_hint in unique:
            target = target_hint
        elif len(unique) == 1:
            target = unique[0]
        elif target_hint is not None:
            target = target_hint
        else:
            return None
        return target, {formula for formula in unique if formula != target}, False

    iz_start, iz_end = iz_match.span()
    triggers = list(_SYNTH_TRIGGER_RE.finditer(text))
    after_triggers = [match for match in triggers if match.start() >= iz_end]
    if after_triggers:
        trigger = after_triggers[0]
        source_mentions = [
            mention
            for mention in mentions
            if mention[0] >= iz_end and mention[1] <= trigger.start()
        ]
        target_mentions = [
            mention
            for mention in mentions
            if mention[1] <= iz_start or mention[0] >= trigger.end()
        ]
    else:
        target_mentions = [
            mention for mention in mentions if mention[1] <= iz_start
        ]
        after_mentions = [
            mention for mention in mentions if mention[0] >= iz_end
        ]
        if target_mentions:
            source_mentions = after_mentions
        else:
            unique_after = unique_formulas(after_mentions)
            if len(unique_after) < 2:
                return None
            target_formula = after_mentions[-1][2]
            target_mentions = [
                mention
                for mention in after_mentions
                if mention[2] == target_formula
            ]
            source_mentions = [
                mention
                for mention in after_mentions
                if mention[2] != target_formula
            ]
    source_formulas = set(unique_formulas(source_mentions))
    if not source_formulas:
        return None
    target_candidates = unique_formulas(target_mentions)
    if len(target_candidates) == 1:
        target = target_candidates[0]
    elif len(target_candidates) > 1:
        if target_hint in target_candidates:
            target = target_hint
        else:
            return None
    elif target_hint is not None and target_hint not in source_formulas:
        target = target_hint
    else:
        return None
    if target in source_formulas:
        return None
    return target, source_formulas, True


def _synth_stage_plan(target: str, sources: set[str]):
    """Return ``(stages, added)`` for a synthesis target.

    Each stage is ``{"reactants": [...], "products": [...]}``.
    Missing helper substances (O2, H2O) are added and reported in
    ``added``.
    """
    stages: list[dict] = []
    available = set(sources)
    added: set[str] = set()

    def ensure(formula: str) -> None:
        if formula not in available:
            available.add(formula)
            added.add(formula)

    def add_stage(reactants: list[str], products: list[str]) -> None:
        stages.append({"reactants": list(reactants), "products": list(products)})
        for formula in products:
            available.add(formula)

    if target in _OXIDE_ACIDS.values():
        oxide = _OXIDE_ACIDS_INVERSE[target]
        if oxide in available:
            ensure("H2O")
            add_stage([oxide, "H2O"], [target])
    if target in {"H2SO4", "H2SO3"} and "S" in available:
        ensure("O2")
        add_stage(["S", "O2"], ["SO2"])
        if target == "H2SO4":
            add_stage(["SO2", "O2"], ["SO3"])
            ensure("H2O")
            add_stage(["SO3", "H2O"], [target])
        else:
            ensure("H2O")
            add_stage(["SO2", "H2O"], [target])
    if target == "H3PO4" and "P" in available:
        ensure("O2")
        add_stage(["P", "O2"], ["P2O5"])
        ensure("H2O")
        add_stage(["P2O5", "H2O"], [target])
    if target == "HCl" and ({"H2", "Cl2"} & available):
        ensure("Cl2")
        ensure("H2")
        add_stage(["H2", "Cl2"], ["HCl"])
    if target == "Ca(OH)2" and "CaO" in available:
        ensure("H2O")
        add_stage(["CaO", "H2O"], [target])
    return stages, added


def _fast_synthesis(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    if not _SYNTH_TRIGGER_RE.search(low):
        return None
    text = normalize_yo(question)
    mentions = _synthesis_mentions(question, ontology, individuals)
    roles = _synthesis_roles(text, mentions, _synth_target_formula(text))
    if roles is None:
        return None
    target, sources, has_iz = roles
    if "S" in sources and re.search(
        r"\b(?:оксид|диоксид|триоксид)\w*\s+серы",
        text,
        re.IGNORECASE,
    ):
        sources.discard("S")
    if target is None:
        return None
    used_defaults = False
    if not sources:
        if has_iz:
            return None
        default_sources = _SYNTH_DEFAULT_SOURCES.get(target)
        if not default_sources:
            return None
        sources = set(default_sources)
        used_defaults = True
    stages, added = _synth_stage_plan(target, sources)
    if not stages:
        return None

    all_formulas: list[str] = []
    seen: set[str] = set()
    for stage in stages:
        for formula in stage["reactants"] + stage["products"]:
            if formula not in seen:
                seen.add(formula)
                all_formulas.append(formula)
    for formula in [target, *sorted(sources)]:
        if formula not in seen:
            seen.add(formula)
            all_formulas.append(formula)

    steps: list[dict] = []
    quotes: list[dict] = []
    uris: list[str] = []
    used_rule_locals: list[str] = []
    stage_equations: list[str] = []
    stage_explanations: list[str] = []

    for stage in stages:
        reactants = stage["reactants"]
        products = stage["products"]
        balanced_result = _balance_predicted_reaction(reactants, products)
        if balanced_result is None:
            return None
        _balanced, equation_text, atom_counts_text = balanced_result
        stage_equations.append(equation_text)
        key = (tuple(reactants), tuple(products))
        stage_explanations.append(
            _SYNTH_STAGE_EXPLANATIONS.get(
                key,
                "Стадия {} → {} сбалансирована по атомам.".format(
                    " + ".join(reactants), " + ".join(products)
                ),
            )
        )
        for page, quote in _SYNTH_STAGE_ZOMMER_QUOTES.get(key, []):
            step = make_step(
                "quote",
                f"Книга Зоммера, с. {page}: «{quote}».",
                zommer_source(
                    page, quote, chunk_id=f"synthesis:{'-'.join(reactants)}"
                ),
            )
            steps.append(step)
            quotes.append(
                {
                    "text": quote,
                    "page": page,
                    "chunk_id": f"synthesis:{'-'.join(reactants)}",
                    "source_type": "zommer",
                }
            )
        for page, quote in _SYNTH_STAGE_TEXTBOOK_QUOTES.get(key, []):
            step = make_step(
                "quote",
                f"Учебник 8 класса, с. {page}: «{quote}».",
                textbook_source(
                    page,
                    quote,
                    chunk_id=f"synthesis:{'-'.join(reactants)}",
                ),
            )
            steps.append(step)
            quotes.append(
                {
                    "text": quote,
                    "page": page,
                    "chunk_id": f"synthesis:{'-'.join(reactants)}",
                    "source_type": "textbook",
                }
            )
        rule_locals: list[str] = []
        if "H2O" in reactants:
            rule_locals.append("RuleOxideWaterReaction")
        for rule_local in rule_locals:
            if rule_local not in used_rule_locals:
                used_rule_locals.append(rule_local)
        if rule_locals:
            rule_quotes = _append_rule_evidence_steps(steps, rule_locals, ontology)
            if rule_quotes is None:
                return None
            quotes.extend(rule_quotes)
        comp_text = (
            f"Уравнение стадии ({' + '.join(reactants)} → {' + '.join(products)}): "
            f"{equation_text}. Проверка сохранения атомов: {atom_counts_text}."
        )
        steps.append(
            make_step("computation", comp_text, computation_source(comp_text))
        )

    answer = "Цепочка реакций получения " + target + ":\n" + "\n".join(
        f"{index}. {equation}"
        for index, equation in enumerate(stage_equations, start=1)
    )
    if added:
        answer += "\nДополнены вспомогательные вещества: " + ", ".join(sorted(added)) + "."
    if target == "HCl":
        answer += (
            "\nРастворение хлороводорода HCl в воде даёт соляную "
            "(хлороводородную) кислоту."
        )
    explanation_parts = list(stage_explanations)
    if used_defaults:
        explanation_parts.insert(
            0,
            "Исходные вещества не указаны, показана типовая цепочка получения.",
        )
    explanation = " ".join(explanation_parts)
    premises = list(range(1, len(steps) + 1))
    conclusion_text = answer
    steps.append(
        make_step(
            "conclusion",
            conclusion_text,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "synthesis_fast_path",
        steps,
        reason=(
            "Стадии синтеза сбалансированы по атомам и подтверждены "
            "цитатами и правилом реакции оксида с водой."
            if used_rule_locals
            else "Стадии синтеза сбалансированы по атомам и подтверждены "
            "цитатами из учебника."
        ),
    )
    for formula in all_formulas:
        if formula in CHEM:
            uri = str(CHEM[formula])
            if uri in ontology.by_uri and uri not in uris:
                uris.append(uri)
    for rule_local in used_rule_locals:
        uri = _rule_uri(rule_local)
        if uri in ontology.by_uri and uri not in uris:
            uris.append(uri)
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=explanation,
        quotes=quotes,
        ontology_uris=uris,
        derivation=derivation,
    )

_BASE_PREP_TRIGGER_RE = re.compile(
    r"\b(?:получени\w*|получают|получается|получаются|получить|получу|"
    r"получим|способы?\s+получения|формул\w*\s+получения)\b",
    re.IGNORECASE,
)
_BASE_EXISTENCE_RE = re.compile(
    r"\b(?:существует|существуют|есть\s+ли|имеется|имеются|содержащ\w*|"
    r"содержит|содержат|какие\s+(?:\w+\s+){0,2}основан\w*|"
    r"какое\s+(?:\w+\s+){0,2}основан\w*)\b",
    re.IGNORECASE,
)
_BASE_WORD_RE = re.compile(
    r"\bосновани(?:е|я|ю|ем|и|й|ям|ями|ях)\b|\bгидроксид\w*\b",
    re.IGNORECASE,
)
_BASE_GENERAL_RE = re.compile(
    r"\bосновани(?:я|й|ям|ями|ях)\b",
    re.IGNORECASE,
)
_BASE_ROMAN_I_RE = re.compile(
    r"\(\s*i\s*\)|\bмед[иь]\w*\s+i\b", re.IGNORECASE
)
_BASE_ROMAN_II_RE = re.compile(
    r"\(\s*ii\s*\)|\bмед[иь]\w*\s+ii\b", re.IGNORECASE
)
_BASE_QUOTES: dict[str, tuple[int, str]] = {
    "cu_formulas": (
        106,
        "CuOH — гидроксид меди(I); Cu(OH)2 — гидроксид меди(II).",
    ),
    "cu_insoluble": (
        92,
        (
            "Нерастворимые в воде основания, например гидроксид железа(II) "
            "Fe(OH)2 и гидроксид хрома(II) Cr(OH)2, гидроксид меди(I) CuOH "
            "и гидроксид меди(II) Cu(OH)2, не изменяют окраску индикаторов."
        ),
    ),
    "base_methods_alkali": (
        107,
        (
            "В лабораторных условиях щёлочи можно получить взаимодействием "
            "металлов IА- или IIА-групп (начиная с Ca) или их оксидов с водой"
        ),
    ),
    "base_methods_insoluble": (
        107,
        (
            "Нерастворимые основания получают реакцией обмена между "
            "растворами щёлочи и соли соответствующего металла"
        ),
    ),
    "cuo_water_no": (
        102,
        (
            "Получить таким способом гидроксид меди(II) нельзя, так как он "
            "нерастворим в воде"
        ),
    ),
}


def _append_base_quote_step(
    steps: list[dict],
    quotes: list[dict],
    key: str,
    *,
    chunk_suffix: str = "",
) -> None:
    page, text = _BASE_QUOTES[key]
    chunk_id = f"base_preparation:{key}{chunk_suffix}"
    steps.append(
        make_step(
            "quote",
            f"Учебник 8 класса, с. {page}: «{text}».",
            textbook_source(page, text, chunk_id=chunk_id),
        )
    )
    quotes.append(
        {
            "text": text,
            "page": page,
            "chunk_id": chunk_id,
            "source_type": "textbook",
        }
    )


def _base_candidates(
    ontology,
    graph,
    individuals: set[str],
    symbol: str,
) -> list[tuple[str, str, str, int]]:
    element_uri = str(CHEM[symbol])
    result: list[tuple[str, str, str, int]] = []
    for uri in sorted(individuals):
        entry = ontology.by_uri.get(uri)
        if entry is None or entry.is_rule:
            continue
        if not _types_include(graph, uri, "Base"):
            continue
        elements = {
            str(obj)
            for obj in graph.objects(
                URIRef(uri), CHEM.hasConstituentElement
            )
        }
        if element_uri not in elements:
            continue
        formula = _ontology_entry_formula(entry)
        if formula is None:
            continue
        try:
            counts = chemistry.parse_formula(formula)
        except chemistry.ChemicalReasoningError:
            continue
        parts = _base_parts(formula, counts, graph)
        if parts is None:
            continue
        label = entry.labels[0] if entry.labels else entry.local_name
        result.append((uri, label, formula, parts["oh_count"]))
    return result


def _base_target_symbol(low: str, metals: list[str]) -> str | None:
    if len(metals) == 1:
        return metals[0]
    if "Cu" in metals and re.search(
        r"\bгидроксид\w*\s+мед\w*|\bмедн\w*\s+основан\w*|"
        r"\bоснован\w*[^.!?]{0,50}\bмед\w*",
        low,
        re.IGNORECASE,
    ):
        return "Cu"
    return None


def _base_valence_filter(low: str) -> int | None:
    if _BASE_ROMAN_II_RE.search(low):
        return 2
    if _BASE_ROMAN_I_RE.search(low):
        return 1
    return None


def _balanced_base_equation(
    reactants: list[str], products: list[str]
) -> tuple[str, str] | None:
    result = _balance_predicted_reaction(reactants, products)
    if result is None:
        return None
    _balanced, equation_text, atom_counts_text = result
    return equation_text, atom_counts_text


def _append_base_computation(
    steps: list[dict],
    caption: str,
    equation: tuple[str, str],
) -> None:
    equation_text, atom_counts_text = equation
    statement = (
        f"{caption}: {equation_text}. Проверка сохранения атомов: "
        f"{atom_counts_text}."
    )
    steps.append(make_step("computation", statement, computation_source(statement)))


def _general_bases_answer(question: str, ontology) -> dict | None:
    equation_specs = (
        (
            "na_water",
            ["Na", "H2O"],
            ["NaOH", "H2"],
            "Получение щёлочи взаимодействием активного металла с водой",
        ),
        (
            "bao_water",
            ["BaO", "H2O"],
            ["Ba(OH)2"],
            "Получение щёлочи взаимодействием основного оксида с водой",
        ),
        (
            "fe_exchange",
            ["KOH", "FeCl2"],
            ["Fe(OH)2", "KCl"],
            "Получение нерастворимого основания обменом щёлочи с солью",
        ),
        (
            "cu_exchange",
            ["CuSO4", "KOH"],
            ["Cu(OH)2", "K2SO4"],
            "Получение гидроксида меди(II) обменом щёлочи с солью",
        ),
    )
    equations: dict[str, tuple[str, str]] = {}
    for key, reactants, products, _caption in equation_specs:
        equation = _balanced_base_equation(reactants, products)
        if equation is None:
            return None
        equations[key] = equation

    steps: list[dict] = []
    quotes: list[dict] = []
    _append_base_quote_step(steps, quotes, "base_methods_alkali")
    _append_base_quote_step(steps, quotes, "base_methods_insoluble")
    rule_quotes = _append_rule_evidence_steps(
        steps, ["RuleSaltAlkaliReaction"], ontology
    )
    if rule_quotes is None:
        return None
    quotes.extend(rule_quotes)
    for key, _reactants, _products, caption in equation_specs:
        _append_base_computation(steps, caption, equations[key])

    answer = (
        "Основания получают двумя способами (учебник, с. 107):\n"
        "1. Щёлочи (растворимые основания) — взаимодействием активных "
        "металлов IА- и IIА-групп (начиная с Ca) или их оксидов с водой: "
        f"{equations['na_water'][0]}; {equations['bao_water'][0]}.\n"
        "2. Нерастворимые основания — реакцией обмена между растворами "
        "щёлочи и растворимой соли соответствующего металла: "
        f"{equations['fe_exchange'][0]}; например, "
        f"{equations['cu_exchange'][0]}."
    )
    explanation = (
        "Щёлочи получают из активных металлов или их оксидов и воды; "
        "нерастворимые основания — обменом раствора щёлочи с растворимой "
        "солью соответствующего металла."
    )
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "base_preparation_fast_path",
        steps,
        reason=(
            "Способы получения оснований подтверждены цитатами учебника и "
            "правилом обмена соли со щёлочью; уравнения сбалансированы."
        ),
    )
    uris: list[str] = []
    for candidate in (
        str(CHEM.Base),
        str(CHEM.NaOH),
        str(CHEM.CuSO4),
        str(CHEM.CuOH),
        str(CHEM.CuOH2),
        _rule_uri("RuleSaltAlkaliReaction"),
    ):
        if candidate in ontology.by_uri and candidate not in uris:
            uris.append(candidate)
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=explanation,
        quotes=quotes,
        ontology_uris=uris,
        derivation=derivation,
    )


def _copper_bases_answer(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
    *,
    has_prep: bool,
) -> dict | None:
    candidates = _base_candidates(ontology, graph, individuals, "Cu")
    valence = _base_valence_filter(low)
    if valence is not None:
        candidates = [item for item in candidates if item[3] == valence]
    if not candidates:
        return None
    has_cu1 = any(item[2] == "CuOH" for item in candidates)
    has_cu2 = any(item[2] == "Cu(OH)2" for item in candidates)
    general_request = bool(_BASE_GENERAL_RE.search(low))
    impossible_cuo_water = bool(
        has_prep
        and re.search(r"оксид\w*\s+мед\w*", low, re.IGNORECASE)
        and re.search(r"\bвод[аыуеой]\b", low, re.IGNORECASE)
    )

    equation_specs: list[
        tuple[str, list[str], list[str], str]
    ] = []
    if has_prep:
        equation_specs.append(
            (
                "fe_exchange",
                ["KOH", "FeCl2"],
                ["Fe(OH)2", "KCl"],
                "Обмен щёлочи с растворимой солью (общий пример)",
            )
        )
        if has_cu2:
            equation_specs.extend(
                [
                    (
                        "cu_naoh",
                        ["CuSO4", "NaOH"],
                        ["Cu(OH)2", "Na2SO4"],
                        "Получение гидроксида меди(II) обменом сульфата меди(II) со щёлочью",
                    ),
                    (
                        "cu_koh",
                        ["CuSO4", "KOH"],
                        ["Cu(OH)2", "K2SO4"],
                        "Получение гидроксида меди(II) обменом сульфата меди(II) с гидроксидом калия",
                    ),
                ]
            )
        if general_request:
            equation_specs.extend(
                [
                    (
                        "na_water",
                        ["Na", "H2O"],
                        ["NaOH", "H2"],
                        "Получение щёлочи взаимодействием активного металла с водой",
                    ),
                    (
                        "bao_water",
                        ["BaO", "H2O"],
                        ["Ba(OH)2"],
                        "Получение щёлочи взаимодействием основного оксида с водой",
                    ),
                ]
            )
    equations: dict[str, tuple[str, str]] = {}
    for key, reactants, products, _caption in equation_specs:
        equation = _balanced_base_equation(reactants, products)
        if equation is None:
            return None
        equations[key] = equation

    steps: list[dict] = []
    quotes: list[dict] = []
    _append_base_quote_step(steps, quotes, "cu_formulas")
    _append_base_quote_step(steps, quotes, "cu_insoluble")
    for uri, label, formula, _oh in candidates:
        statement = (
            f"В онтологии вещество «{label}» имеет формулу {formula} и "
            "относится к классу «Основание»."
        )
        source = ontology_source(
            uri,
            label=label,
            predicate="rdf:type",
            object_uri=str(CHEM.Base),
        )
        source.update(_entry_annotation_kwargs(uri, ontology))
        steps.append(make_step("ontology", statement, source))

    if has_prep:
        _append_base_quote_step(steps, quotes, "base_methods_insoluble")
        if general_request:
            _append_base_quote_step(steps, quotes, "base_methods_alkali")
        if impossible_cuo_water:
            _append_base_quote_step(steps, quotes, "cuo_water_no")
        rule_quotes = _append_rule_evidence_steps(
            steps, ["RuleSaltAlkaliReaction"], ontology
        )
        if rule_quotes is None:
            return None
        quotes.extend(rule_quotes)
        for key, _reactants, _products, caption in equation_specs:
            _append_base_computation(steps, caption, equations[key])

    def lower_first(text: str) -> str:
        return text[:1].lower() + text[1:] if text else text

    bases_text = ", ".join(
        f"{lower_first(label)} {formula}"
        for _uri, label, formula, _oh in candidates
    )
    if has_prep:
        lines: list[str] = []
        if impossible_cuo_water:
            lines.append(
                "Гидроксид меди(II) нельзя получить из оксида меди(II) и воды: "
                "CuO с водой не реагирует, а гидроксид меди(II) нерастворим "
                "в воде (учебник, с. 102)."
            )
            lines.append(
                f"Основания, содержащие медь: {bases_text}. Они относятся "
                "к нерастворимым в воде основаниям."
            )
        elif valence is not None and len(candidates) == 1:
            label, formula = candidates[0][1], candidates[0][2]
            lines.append(
                f"{label} {formula} — нерастворимое в воде основание."
            )
        else:
            lines.append(
                f"Да, основания, содержащие медь, существуют: {bases_text}. "
                "Они относятся к нерастворимым в воде основаниям."
            )
        lines.append("Способы получения оснований (учебник, с. 107):")
        lines.append(
            "• нерастворимые основания получают реакцией обмена между "
            "растворами щёлочи и растворимой соли соответствующего металла "
            f"(общий пример: {equations['fe_exchange'][0]})."
        )
        if has_cu2:
            lines.append(
                "• для гидроксида меди(II): "
                f"{equations['cu_naoh'][0]}; {equations['cu_koh'][0]} "
                "(пример учебника, с. 107)."
            )
        if has_cu1:
            if has_cu2 and valence is None:
                lines.append(
                    "• гидроксид меди(I) CuOH также указан в учебнике как "
                    "нерастворимое основание (с. 92, 106); уравнение его "
                    "получения не приводится."
                )
            else:
                lines.append(
                    "• для гидроксида меди(I) CuOH в учебнике приведены "
                    "формула и название (с. 106), но уравнение получения "
                    "не приводится."
                )
        if general_request:
            lines.append(
                "• щёлочи получают взаимодействием активных металлов IА- и "
                "IIА-групп (начиная с Ca) или их оксидов с водой: "
                f"{equations['na_water'][0]}; {equations['bao_water'][0]}."
            )
        answer = "\n".join(lines)
    else:
        answer = (
            f"Да, основания, содержащие медь, существуют: {bases_text}. "
            "Они относятся к нерастворимым в воде основаниям."
        )
    if has_cu1 and has_cu2:
        explanation = (
            "Гидроксиды меди(I) и меди(II) нерастворимы в воде; нерастворимые "
            "основания получают обменом щёлочи с растворимой солью меди."
        )
    elif has_cu2:
        explanation = (
            "Гидроксид меди(II) нерастворим в воде; нерастворимые основания "
            "получают обменом щёлочи с растворимой солью меди."
        )
    else:
        explanation = (
            "Гидроксид меди(I) нерастворим в воде; общий способ получения "
            "нерастворимых оснований — обмен щёлочи с растворимой солью."
        )
    premises = list(range(1, len(steps) + 1))
    steps.append(
        make_step(
            "conclusion",
            answer,
            derivation_source(premises),
            premises=premises,
        )
    )
    derivation = build_derivation(
        "base_preparation_fast_path",
        steps,
        reason=(
            "Наличие оснований меди установлено по формулам и цитатам "
            "учебника; уравнения получения сбалансированы по атомам."
            if has_prep
            else "Наличие и состав оснований меди подтверждены цитатами "
            "учебника и онтологией."
        ),
    )
    uris: list[str] = []
    for uri, _label, _formula, _oh in candidates:
        if uri not in uris:
            uris.append(uri)
    for candidate in (
        str(CHEM.Base),
        str(CHEM.Cu),
        str(CHEM.CuSO4),
        str(CHEM.NaOH),
        _rule_uri("RuleSaltAlkaliReaction"),
    ):
        if (
            has_prep
            and candidate in ontology.by_uri
            and candidate not in uris
        ):
            uris.append(candidate)
    return _finalize_fast(
        question,
        definition="",
        answer=answer,
        explanation=explanation,
        quotes=quotes,
        ontology_uris=uris,
        derivation=derivation,
    )


def _fast_base_preparation(
    question: str,
    low: str,
    ontology,
    graph,
    individuals: set[str],
) -> dict | None:
    if not _BASE_WORD_RE.search(low):
        return None
    has_prep = bool(_BASE_PREP_TRIGGER_RE.search(low))
    has_existence = bool(_BASE_EXISTENCE_RE.search(low))
    if not has_prep and not has_existence:
        return None
    elements = {
        uri
        for uri in individuals
        if _types_include(graph, uri, "ChemicalElement")
    }
    metal_symbols: list[str] = []
    for uri in _element_uris_in_question(
        question, ontology, graph, elements
    ):
        symbol = _local_name(uri)
        if (
            _element_kind(symbol, graph) == "metal"
            and symbol not in metal_symbols
        ):
            metal_symbols.append(symbol)
    target_symbol = _base_target_symbol(low, metal_symbols)
    if target_symbol is None:
        if metal_symbols or not has_prep:
            return None
        return _general_bases_answer(question, ontology)
    if target_symbol != "Cu":
        return None
    return _copper_bases_answer(
        question,
        low,
        ontology,
        graph,
        individuals,
        has_prep=has_prep,
    )


def _fast_ontology_facts(
    question: str,
    ontology,
    graph,
) -> dict | None:
    low = normalize_yo(question).lower()
    individuals = _individual_uris(graph)
    classes = _class_uris(graph)

    rule_answer = _fast_bond_type(
        question, low, ontology, graph, individuals
    )
    if rule_answer is not None:
        return rule_answer
    rule_answer = _fast_oxidation_state(
        question, low, ontology, graph, individuals
    )
    if rule_answer is not None:
        return rule_answer
    rule_answer = _fast_valence_from_formula(
        question, low, ontology, graph, individuals
    )
    if rule_answer is not None:
        return rule_answer
    rule_answer = _fast_ion_charge(
        question, low, ontology, graph, individuals
    )
    if rule_answer is not None:
        return rule_answer

    calculation_answer = _fast_calculations(
        question, low, ontology, graph, individuals
    )
    if calculation_answer is not None:
        return calculation_answer
    synthesis_answer = _fast_synthesis(
        question, low, ontology, graph, individuals
    )
    if synthesis_answer is not None:
        return synthesis_answer
    reaction_answer = _fast_reaction_prediction(
        question, low, ontology, graph, individuals
    )
    if reaction_answer is not None:
        return reaction_answer
    formula_classification = _fast_formula_classification(
        question, low, ontology, graph, individuals
    )
    if formula_classification is not None:
        return formula_classification
    bases_answer = _fast_base_preparation(
        question, low, ontology, graph, individuals
    )
    if bases_answer is not None:
        return bases_answer

    if _COMPOSITION_RE.search(low):
        return _fast_composition(question, ontology, graph, individuals)

    classification = _fast_classification(
        question, low, ontology, graph, individuals, classes
    )
    if classification is not None:
        return classification

    property_answer = _fast_element_property(
        question, low, ontology, graph, individuals
    )
    if property_answer is not None:
        return property_answer

    formula_or_name = _fast_formula_or_name(
        question, low, ontology, graph, individuals
    )
    if formula_or_name is not None:
        return formula_or_name
    return None


def try_fast_answer(
    question: str,
    *,
    ontology=None,
    wiki_path=None,
    ontology_path=None,
) -> dict | None:
    """Return a deterministic answer or ``None`` when normal RAG is needed."""
    if not isinstance(question, str) or not question.strip():
        return None
    if ontology is None:
        ontology = load_ontology(ontology_path)
    graph = _load_graph(ontology_path)
    cards = wiki_module.load_wiki_cards(wiki_path)
    current_sha = ontology_sha256(ontology_path)
    verified_cards = [
        card
        for card in cards
        if card.get("status") == "verified"
        and wiki_module._card_is_current(card, current_sha)
    ]

    equation_answer = _fast_equation(question, verified_cards)
    if equation_answer is not None:
        return equation_answer

    qa_answer = _fast_verified_qa(
        question,
        ontology,
        wiki_path=wiki_path,
        ontology_path=ontology_path,
    )
    if qa_answer is not None:
        return qa_answer

    definition_answer = _fast_definition(
        question,
        ontology,
        verified_cards,
        wiki_path=wiki_path,
        ontology_path=ontology_path,
    )
    if definition_answer is not None:
        return definition_answer

    ontology_answer = _fast_ontology_facts(question, ontology, graph)
    if ontology_answer is not None:
        return ontology_answer
    return None
