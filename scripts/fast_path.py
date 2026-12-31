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
from typing import Any, Callable

from rdflib import OWL, RDF, RDFS, URIRef

from scripts import chemical_reasoning as chemistry
from scripts import wiki as wiki_module
from scripts.derivation import (
    build_derivation,
    derivation_source,
    make_step,
    ontology_source,
    textbook_source,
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
    for uri in candidates:
        entry = ontology.by_uri.get(uri)
        local = entry.local_name if entry is not None else _local_name(uri)
        if len(local) < 2 or not re.fullmatch(r"[A-Z][A-Za-z0-9_]*", local):
            continue
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(local)}(?![A-Za-z0-9_])"
        )
        if pattern.search(question) or pattern.search(compact_question):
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
    return matches[0].uri if matches else None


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

    clean_quotes = [
        quote
        for quote in quotes
        if isinstance(quote, dict)
        and _is_int(quote.get("page"))
        and str(quote.get("text", "")).strip()
    ]
    pages = sorted({int(quote["page"]) for quote in clean_quotes})
    result = {
        "status": "answered",
        "definition": definition,
        "answer": answer,
        "explanation": explanation,
        "pages": pages,
        "quotes": clean_quotes,
        "related_quotes": [],
        "ontology_uris": list(dict.fromkeys(ontology_uris)),
        "backend": "fast_path",
        "llm_backend": "none",
        "fallback": False,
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
    derivation = build_derivation(
        "wiki_question_answer_fast_path",
        [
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
            make_step(
                "conclusion",
                answer_text,
                derivation_source([1]),
                premises=[1],
            ),
        ],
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
    ontology_uris = _valid_ontology_uris(card.get("ontology_uris"), ontology)
    for uri in ontology_uris[:3]:
        label = _label_for(uri, _load_graph(ontology_path), ontology)
        steps.append(
            make_step(
                "ontology",
                (
                    f"Карточка Wiki связывает понятие «{title}» с сущностью "
                    f"онтологии «{label}»."
                ),
                ontology_source(uri, label=label),
            )
        )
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

    derivation = build_derivation(
        "ontology_fast_path",
        [
            make_step("ontology", statement, source),
            make_step(
                "conclusion",
                answer,
                derivation_source([1]),
                premises=[1],
            ),
        ],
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
    individual_uri = _best_individual(question, ontology, individuals)
    if individual_uri is None:
        return None
    ind_label = _label_for(individual_uri, graph, ontology)
    ind_local = _local_name(individual_uri)

    if wants_formula:
        answer = (
            f"Химическая формула вещества «{ind_label}» — {ind_local}."
        )
        statement = (
            f"В онтологии вещество «{ind_label}» представлено локальным "
            f"именем (формулой) {ind_local}."
        )
        source = ontology_source(
            individual_uri,
            label=ind_label,
            predicate="rdfs:label",
            value=ind_local,
        )
        reason = "Формула взята из локального имени индивида онтологии."
    else:
        answer = f"Вещество {ind_local} называется «{ind_label}»."
        statement = (
            f"В онтологии индивид {ind_local} имеет подпись «{ind_label}» "
            "(rdfs:label)."
        )
        source = ontology_source(
            individual_uri,
            label=ind_label,
            predicate="rdfs:label",
            value=ind_label,
        )
        reason = "Название взято из подписи индивида онтологии."
    derivation = build_derivation(
        "ontology_fast_path",
        [
            make_step("ontology", statement, source),
            make_step(
                "conclusion",
                answer,
                derivation_source([1]),
                premises=[1],
            ),
        ],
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


def _fast_ontology_facts(
    question: str,
    ontology,
    graph,
) -> dict | None:
    low = normalize_yo(question).lower()
    individuals = _individual_uris(graph)
    classes = _class_uris(graph)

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
