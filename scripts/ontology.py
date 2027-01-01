"""Local RDF/OWL ontology access for terminology linking and query expansion."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef

from scripts.text_processing import (
    STOPWORDS,
    canonicalize_formulas,
    lemmatize_token,
    normalize_term,
    normalize_yo,
)

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY_PATH = ROOT / "учебники" / "химия2.ttl"
CHEM = Namespace("http://example.org/chemistry#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
OWL = Namespace("http://www.w3.org/2002/07/owl#")
DC = Namespace("http://purl.org/dc/elements/1.1/")
ONTOLOGY_URI = "http://example.org/chemistry"
_GRAPH_CACHE: dict[tuple[str, int, int], Graph] = {}
_INDEX_CACHE: dict[tuple[str, int, int], "OntologyIndex"] = {}


@dataclass(frozen=True)
class OntologyEntry:
    uri: str
    local_name: str
    labels: tuple[str, ...]
    definition: str
    note: str
    types: tuple[str, ...]
    alt_labels: tuple[str, ...] = ()
    constituent_elements: tuple[str, ...] = ()
    zommer_page: int | None = None
    zommer_quote: str = ""
    textbook_page: int | None = None
    textbook_quote: str = ""
    is_rule: bool = False
    rule_premise: str = ""
    rule_conclusion: str = ""
    rule_uses_property: tuple[str, ...] = ()
    rule_yields_class: tuple[str, ...] = ()


@dataclass(frozen=True)
class OntologyMatch:
    uri: str
    label: str
    matched_alias: str
    definition: str
    note: str


def _lemma_sequence(text: str) -> tuple[str, ...]:
    value = canonicalize_formulas(text)
    value = normalize_yo(value).lower()
    tokens = re.findall(r"[a-zа-я0-9]+", value)
    result = []
    for token in tokens:
        if token in STOPWORDS:
            continue
        if re.search(r"[а-я]", token) and not re.search(r"\d", token):
            token = lemmatize_token(token)
        result.append(token)
    return tuple(result)


def _raw_lemma_tokens(text: str) -> tuple[str, ...]:
    """Tokenize without dropping stopwords, so "натрий и хлор" stays separate."""
    value = canonicalize_formulas(text)
    value = normalize_yo(value).lower()
    tokens = re.findall(r"[a-zа-я0-9]+", value)
    result = []
    for token in tokens:
        if re.search(r"[а-я]", token) and not re.search(r"\d", token):
            token = lemmatize_token(token)
        result.append(token)
    return tuple(result)


def _alias_variants(label: str) -> list[str]:
    variants = [label.strip()]
    # "Атомная (ковалентная) связь" -> add both "атомная связь" and
    # "ковалентная связь"; "Биполярный ион (цвиттер-ион)" -> add variants.
    match = re.match(r"^(.*?)\(([^)]+)\)(.*)$", label)
    if match:
        before, inside, after = (part.strip() for part in match.groups())
        for option in [inside, re.sub(r"\s+", " ", f"{before} {inside} {after}")]:
            if option:
                variants.append(option)
        combined = re.sub(r"\s+", " ", f"{before} {after}").strip()
        if combined:
            variants.append(combined)
    # Split comma-separated synonyms such as "Сера, сера" only when short.
    if "," in label and len(label) < 80:
        for part in label.split(","):
            if part.strip():
                variants.append(part.strip())
    return list(dict.fromkeys(v for v in variants if v))


class OntologyIndex:
    def __init__(self, entries: list[OntologyEntry]):
        self.entries = entries
        self.by_uri = {entry.uri: entry for entry in entries}
        self.rules = [entry for entry in entries if entry.is_rule]
        self._aliases: list[tuple[tuple[str, ...], str, OntologyEntry]] = []
        self._compounds_by_elements: dict[frozenset[str], list[OntologyEntry]] = {}
        for entry in entries:
            for label in (*entry.labels, *entry.alt_labels):
                for variant in _alias_variants(label):
                    alias = _lemma_sequence(variant)
                    if alias:
                        self._aliases.append((alias, variant, entry))
            # Formula-like local names (H2SO4, CuSO4, ...) are useful aliases.
            local = entry.local_name
            if re.search(r"\d", local) or (
                len(local) <= 3 and local.isupper() and local.isascii()
            ):
                alias = _lemma_sequence(local)
                if alias:
                    self._aliases.append((alias, local, entry))
            if len(entry.constituent_elements) >= 2:
                key = frozenset(entry.constituent_elements)
                self._compounds_by_elements.setdefault(key, []).append(entry)
        # Longer, more specific aliases win when matching.
        self._aliases.sort(key=lambda item: (-len(item[0]), -len(item[1])))

    def match_text(self, text: str, max_matches: int = 12) -> list[OntologyMatch]:
        tokens = _lemma_sequence(text)
        if not tokens:
            return []
        token_set = set(tokens)
        matches: list[OntologyMatch] = []
        seen: set[str] = set()
        for alias, variant, entry in self._aliases:
            if entry.uri in seen:
                continue
            if len(alias) == 1:
                found = alias[0] in token_set
            else:
                width = len(alias)
                found = any(
                    tokens[index : index + width] == alias
                    for index in range(0, len(tokens) - width + 1)
                )
            if not found:
                continue
            seen.add(entry.uri)
            matches.append(
                OntologyMatch(
                    uri=entry.uri,
                    label=entry.labels[0] if entry.labels else entry.local_name,
                    matched_alias=variant,
                    definition=entry.definition,
                    note=entry.note,
                )
            )
            if len(matches) >= max_matches:
                break
        return matches

    def link_text(self, text: str, max_uris: int = 12) -> list[str]:
        return sorted(match.uri for match in self.match_text(text, max_uris))

    def _element_positions(
        self, question: str, element_uris: list[str]
    ) -> dict[str, list[tuple[int, int]]]:
        raw = _raw_lemma_tokens(question)
        positions: dict[str, list[tuple[int, int]]] = {}
        for uri in element_uris:
            entry = self.by_uri.get(uri)
            if entry is None:
                continue
            found: list[tuple[int, int]] = []
            for label in (*entry.labels, *entry.alt_labels):
                for variant in _alias_variants(label):
                    alias = _lemma_sequence(variant)
                    width = len(alias)
                    if not width:
                        continue
                    for start in range(0, len(raw) - width + 1):
                        if raw[start : start + width] == alias:
                            found.append((start, start + width))
            if found:
                positions[uri] = found
        return positions

    @staticmethod
    def _has_adjacent_pair(
        positions: dict[str, list[tuple[int, int]]]
    ) -> bool:
        items = list(positions.items())
        for index, (left_uri, left_spans) in enumerate(items):
            for right_uri, right_spans in items[index + 1 :]:
                for _left_start, left_end in left_spans:
                    for right_start, _right_end in right_spans:
                        if left_end == right_start:
                            return True
                for right_start, right_end in right_spans:
                    for left_start, _left_end in left_spans:
                        if right_end == left_start:
                            return True
        return False

    def infer_compounds(
        self, question: str, matches: list[OntologyMatch] | None = None
    ) -> list[OntologyMatch]:
        """Resolve a binary compound in formation context or from a bare pair."""
        if matches is None:
            matches = self.match_text(question, max_matches=8)
        compound_context = re.compile(
            r"(?ix)"
            r"образует|образуется|образован|образовани|получ|реагир|реакц|"
            r"взаимодейств|соединени|состоит из|из каких элементов"
        )
        comparison_context = re.compile(
            r"(?ix)сравн|отлич|различ|свойств|строени|атом|молекул"
        )
        has_formation_context = bool(compound_context.search(question))
        if not has_formation_context:
            if comparison_context.search(question):
                return []
            # "натрий хлор" is a juxtaposed element pair and means the
            # compound NaCl; "натрий и хлор" keeps the elements separate.
            element_uris_for_positions = [
                match.uri
                for match in matches
                if (
                    (entry := self.by_uri.get(match.uri)) is not None
                    and str(CHEM.ChemicalElement) in entry.types
                )
            ]
            positions = self._element_positions(
                question, element_uris_for_positions
            )
            if not self._has_adjacent_pair(positions):
                return []
        element_uris: list[str] = []
        seen_uris = {match.uri for match in matches}
        for match in matches:
            entry = self.by_uri.get(match.uri)
            if entry is None:
                continue
            if str(CHEM.ChemicalElement) in entry.types:
                element_uris.append(entry.uri)
        inferred: list[OntologyMatch] = []
        for left, right in combinations(sorted(set(element_uris)), 2):
            for entry in self._compounds_by_elements.get(frozenset((left, right)), ()):
                if entry.uri in seen_uris:
                    continue
                seen_uris.add(entry.uri)
                inferred.append(
                    OntologyMatch(
                        uri=entry.uri,
                        label=entry.labels[0] if entry.labels else entry.local_name,
                        matched_alias="",
                        definition=entry.definition,
                        note=entry.note,
                    )
                )
        return inferred

    def expand_query(self, question: str) -> dict:
        matches = self.match_text(question, max_matches=5)
        inferred = self.infer_compounds(question, matches)
        if inferred:
            matches = list(matches) + inferred[: max(0, 6 - len(matches))]
        terms: list[str] = []
        labels: list[str] = []
        uris: list[str] = []
        for match in matches:
            uris.append(match.uri)
            labels.append(match.label)
            terms.extend(_lemma_sequence(match.label))
            # Add the most informative words from the ontology definition.
            definition_tokens = _lemma_sequence(match.definition)
            informative = [
                token
                for token in definition_tokens
                if len(token) >= 4 and not token.isdigit()
            ]
            terms.extend(informative[:12])
        terms = list(dict.fromkeys(terms))
        return {
            "uris": uris,
            "labels": labels,
            "terms": terms,
            "matches": matches,
            "inferred_uris": [match.uri for match in inferred],
        }

    def uri_for_label(self, label: str) -> str | None:
        target = _lemma_sequence(label)
        for alias, _variant, entry in self._aliases:
            if alias == target:
                return entry.uri
        return None


def _text_value(graph: Graph, subject, predicate) -> str:
    value = next(iter(graph.objects(subject, predicate)), None)
    return str(value).strip() if value is not None else ""


def _page_value(graph: Graph, subject, predicate) -> int | None:
    value = next(iter(graph.objects(subject, predicate)), None)
    if value is None:
        return None
    try:
        page = int(value)
    except (TypeError, ValueError):
        return None
    return page if page >= 1 else None


def clear_cache() -> None:
    _GRAPH_CACHE.clear()
    _INDEX_CACHE.clear()


def _resolve_path(path: str | Path | None) -> Path:
    return Path(path) if path else ONTOLOGY_PATH


def _cache_key(ontology_path: Path) -> tuple[str, int, int]:
    stat = ontology_path.stat()
    return (str(ontology_path.resolve()), stat.st_mtime_ns, stat.st_size)


def _load_graph(path: str | Path | None = None) -> Graph:
    ontology_path = _resolve_path(path)
    if not ontology_path.is_file():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
    key = _cache_key(ontology_path)
    cached = _GRAPH_CACHE.get(key)
    if cached is not None:
        return cached
    graph = Graph().parse(str(ontology_path), format="turtle")
    # Keep the cache small: an edited ontology gets a new mtime/size key.
    _GRAPH_CACHE.clear()
    _INDEX_CACHE.clear()
    _GRAPH_CACHE[key] = graph
    return graph


def load_ontology(path: str | Path | None = None) -> OntologyIndex:
    ontology_path = _resolve_path(path)
    if not ontology_path.is_file():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
    key = _cache_key(ontology_path)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    graph = _load_graph(ontology_path)
    entries: list[OntologyEntry] = []
    subjects = set(graph.subjects(RDFS.label, None))
    for subject in subjects:
        uri = str(subject)
        if not uri.startswith("http"):
            continue
        labels = tuple(
            str(label)
            for label in graph.objects(subject, RDFS.label)
            if str(label).strip()
        )
        if not labels:
            continue
        alt_labels = tuple(
            str(label)
            for label in graph.objects(subject, SKOS.altLabel)
            if str(label).strip()
        )
        constituent_elements = tuple(
            sorted(
                str(value)
                for value in graph.objects(subject, CHEM.hasConstituentElement)
                if isinstance(value, URIRef)
            )
        )
        definition = next(
            (str(value) for value in graph.objects(subject, SKOS.definition)),
            "",
        )
        note = next(
            (str(value) for value in graph.objects(subject, SKOS.note)),
            "",
        )
        types = tuple(sorted(str(value) for value in graph.objects(subject, RDF.type)))
        local_name = uri.rsplit("#", 1)[-1]
        entries.append(
            OntologyEntry(
                uri=uri,
                local_name=local_name,
                labels=labels,
                definition=definition,
                note=note,
                types=types,
                alt_labels=alt_labels,
                constituent_elements=constituent_elements,
                zommer_page=_page_value(graph, subject, CHEM.zommerPage),
                zommer_quote=_text_value(graph, subject, CHEM.zommerQuote),
                textbook_page=_page_value(graph, subject, CHEM.textbookPage),
                textbook_quote=_text_value(graph, subject, CHEM.textbookQuote),
                is_rule=(subject, RDF.type, CHEM.InferenceRule) in graph,
                rule_premise=_text_value(graph, subject, CHEM.rulePremise),
                rule_conclusion=_text_value(graph, subject, CHEM.ruleConclusion),
                rule_uses_property=tuple(sorted(
                    str(value) for value in graph.objects(subject, CHEM.ruleUsesProperty)
                    if isinstance(value, URIRef)
                )),
                rule_yields_class=tuple(sorted(
                    str(value) for value in graph.objects(subject, CHEM.ruleYieldsClass)
                    if isinstance(value, URIRef)
                )),
            )
        )
    entries.sort(key=lambda entry: entry.uri)
    if not entries:
        raise RuntimeError(f"Ontology has no labelled resources: {ontology_path}")
    index = OntologyIndex(entries)
    _INDEX_CACHE[key] = index
    return index


def ontology_sha256(path: str | Path | None = None) -> str:
    ontology_path = _resolve_path(path)
    if not ontology_path.is_file():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
    return hashlib.sha256(ontology_path.read_bytes()).hexdigest()


def validate_ontology_file(path: str | Path | None = None) -> list[str]:
    """Validate Turtle syntax and the minimum labelled-resource contract."""
    ontology_path = _resolve_path(path)
    if not ontology_path.is_file():
        return [f"Ontology file not found: {ontology_path}"]
    try:
        graph = Graph().parse(str(ontology_path), format="turtle")
    except Exception as exc:  # rdflib raises several parser exception types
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
    for subject in sorted(
        set(graph.subjects(RDF.type, CHEM.InferenceRule)), key=str
    ):
        local = str(subject).rsplit("#", 1)[-1]
        if (subject, RDF.type, OWL.NamedIndividual) not in graph:
            problems.append(f"Inference rule {local} must be an owl:NamedIndividual.")
        if not _text_value(graph, subject, CHEM.rulePremise):
            problems.append(f"Inference rule {local} has no rulePremise.")
        if not _text_value(graph, subject, CHEM.ruleConclusion):
            problems.append(f"Inference rule {local} has no ruleConclusion.")
        book_evidence = 0
        for book in ("zommer", "textbook"):
            page = _page_value(graph, subject, CHEM[f"{book}Page"])
            quote = _text_value(graph, subject, CHEM[f"{book}Quote"])
            if page is not None and not quote:
                problems.append(
                    f"Inference rule {local} has {book}Page but no {book}Quote."
                )
            elif page is None and quote:
                problems.append(
                    f"Inference rule {local} has {book}Quote but no valid {book}Page."
                )
            elif page is not None and quote:
                book_evidence += 1
        if book_evidence == 0:
            problems.append(
                f"Inference rule {local} has no textbook or Zommer page/quote evidence."
            )
        if not next(iter(graph.objects(subject, CHEM.ruleUsesProperty)), None):
            problems.append(f"Inference rule {local} has no ruleUsesProperty.")
        if not next(iter(graph.objects(subject, CHEM.ruleYieldsClass)), None):
            problems.append(f"Inference rule {local} has no ruleYieldsClass.")
    return problems


def ontology_metadata(path: str | Path | None = None) -> dict:
    ontology_path = _resolve_path(path)
    graph = _load_graph(ontology_path)
    index = load_ontology(ontology_path)
    ontology_node = URIRef(ONTOLOGY_URI)

    def first_value(predicate) -> str:
        value = next(iter(graph.objects(ontology_node, predicate)), "")
        return str(value) if value is not None else ""

    class_count = len(set(graph.subjects(RDF.type, OWL.Class)))
    property_types = (
        OWL.ObjectProperty,
        OWL.DatatypeProperty,
        OWL.AnnotationProperty,
    )
    property_count = len(
        {
            subject
            for prop_type in property_types
            for subject in graph.subjects(RDF.type, prop_type)
        }
    )
    stat = ontology_path.stat()
    return {
        "path": str(ontology_path),
        "sha256": ontology_sha256(ontology_path),
        "size": stat.st_size,
        "modified_at": stat.st_mtime,
        "entries": len(index.entries),
        "triples": len(graph),
        "classes": class_count,
        "properties": property_count,
        "title": first_value(DC.title),
        "source": first_value(DC.source),
        "comment": first_value(RDFS.comment),
        "note": first_value(SKOS.note),
        "rules": [
            {
                "uri": entry.uri,
                "local_name": entry.local_name,
                "label": entry.labels[0] if entry.labels else entry.local_name,
                "premise": entry.rule_premise,
                "conclusion": entry.rule_conclusion,
                "uses_property": list(entry.rule_uses_property),
                "yields_class": list(entry.rule_yields_class),
                "zommer_page": entry.zommer_page,
                "zommer_quote": entry.zommer_quote,
                "textbook_page": entry.textbook_page,
                "textbook_quote": entry.textbook_quote,
            }
            for entry in index.rules
        ],
        "rule_count": len(index.rules),
        "problems": validate_ontology_file(ontology_path),
    }


def _term_label(graph: Graph, term) -> str:
    if isinstance(term, Literal):
        return str(term)
    if isinstance(term, URIRef):
        label = next(iter(graph.objects(term, RDFS.label)), None)
        if label is not None:
            return str(label)
        uri = str(term)
        if "#" in uri:
            return uri.rsplit("#", 1)[-1]
        return uri.rstrip("/").rsplit("/", 1)[-1]
    return str(term)


def entry_details(uri: str, path: str | Path | None = None) -> dict | None:
    """Return ontology entry data and RDF relations for one URI (rdflib)."""
    index = load_ontology(path)
    entry = index.by_uri.get(uri)
    if entry is None:
        return None
    graph = _load_graph(path)
    subject = URIRef(uri)
    relations: list[dict] = []
    seen: set[tuple] = set()
    for predicate, obj in graph.predicate_objects(subject):
        key = ("out", str(predicate), str(obj))
        if key in seen:
            continue
        seen.add(key)
        relations.append(
            {
                "direction": "out",
                "predicate": str(predicate),
                "predicate_label": _term_label(graph, predicate),
                "target": str(obj),
                "target_label": _term_label(graph, obj),
                "is_uri": isinstance(obj, URIRef),
            }
        )
    for subj, predicate in graph.subject_predicates(subject):
        key = ("in", str(predicate), str(subj))
        if key in seen:
            continue
        seen.add(key)
        relations.append(
            {
                "direction": "in",
                "predicate": str(predicate),
                "predicate_label": _term_label(graph, predicate),
                "target": str(subj),
                "target_label": _term_label(graph, subj),
                "is_uri": isinstance(subj, URIRef),
            }
        )
    relations.sort(
        key=lambda item: (
            item["direction"] != "out",
            item["predicate_label"],
            item["target_label"],
        )
    )
    return {
        "uri": entry.uri,
        "local_name": entry.local_name,
        "labels": list(entry.labels),
        "definition": entry.definition,
        "note": entry.note,
        "types": list(entry.types),
        "zommer_page": entry.zommer_page,
        "zommer_quote": entry.zommer_quote,
        "textbook_page": entry.textbook_page,
        "textbook_quote": entry.textbook_quote,
        "is_rule": entry.is_rule,
        "rule_premise": entry.rule_premise,
        "rule_conclusion": entry.rule_conclusion,
        "rule_uses_property": list(entry.rule_uses_property),
        "rule_yields_class": list(entry.rule_yields_class),
        "relations": relations[:120],
        "relations_total": len(relations),
    }


def validate_ontology_uris(uris: list[str]) -> list[str]:
    """Return only URIs that actually exist in the local RDF graph."""
    ontology = load_ontology()
    return sorted({uri for uri in uris if uri in ontology.by_uri})
