"""Grounded symbolic balancing of chemical equations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce

from scripts.derivation import (
    build_derivation,
    computation_source,
    derivation_source,
    make_step,
    rule_source,
    textbook_source,
)
from scripts.text_processing import canonicalize_formulas, normalize_yo


SOURCE_PDF = "учебники/5eb6e10c5b_himija_8_klass_o_s_gabrieljan_2025_g.pdf"
SOURCE_SHA256 = "a5effecae3369ee5d78f7ad1337de44698e7fbb3be6f28183547a3d29392eff9"
ZOMMER_PDF = "учебники/K_Zommer_Akkumulyator_Znany_Po_Khimii.pdf"
ZOMMER_SHA256 = "52d3a67173d33afba9aee45bd534346a0c77aba1caf3fff6b57e5e417db84b4d"

MASS_CONSERVATION_RULE = {
    "id": "textbook-mass-conservation",
    "rule_uri": "http://example.org/chemistry#RuleMassConservation",
    "source_pdf": SOURCE_PDF,
    "source_sha256": SOURCE_SHA256,
    "zommer_pdf": ZOMMER_PDF,
    "zommer_sha256": ZOMMER_SHA256,
    "quote": (
        "Химические уравнения должны соответствовать основному закону химии — "
        "закону сохранения массы веществ."
    ),
    "page": 51,
    "textbook_page": 51,
    "textbook_quote": (
        "Химические уравнения должны соответствовать основному закону химии — "
        "закону сохранения массы веществ."
    ),
    "zommer_page": 24,
    "zommer_quote": (
        "Проверяем, одинаковое ли число атомов каждого из элементов имеется "
        "в обеих частях уравнения."
    ),
}

_ELEMENT = r"[A-Z][a-z]?\d*"
_GROUP = rf"\((?:{_ELEMENT}|\([^()]+\)\d*)+\)\d*"
_FORMULA = rf"(?:{_ELEMENT}|{_GROUP})+(?:[↑↓])?"
_TERM = rf"(?:\d+\s*)?{_FORMULA}"
_SIDE = rf"{_TERM}(?:\s*\+\s*{_TERM})*"
_EQUATION_RE = re.compile(
    rf"(?<![A-Za-z0-9(+])(?P<left>{_SIDE})\s*"
    rf"(?P<arrow>->|→|⟶|=)\s*(?P<right>{_SIDE})(?![A-Za-z0-9(])"
)
_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_BALANCE_INTENT = (
    "уравня",
    "сбалансир",
    "баланс",
    "расстав",
    "проверь",
)
_OCR_VERIFIED_EQUATIONS = (
    {
        "page": 55,
        "source_pdf": SOURCE_PDF,
        "source_sha256": SOURCE_SHA256,
        "left": ("H2O2",),
        "right": ("H2O", "O2"),
        "quote": "2H2O2 = O2↑ + 2H2O",
    },
)


class ChemicalReasoningError(ValueError):
    """Raised when a reaction cannot be safely balanced by this pilot."""


@dataclass(frozen=True)
class ReactionTerm:
    formula: str
    coefficient: int


@dataclass(frozen=True)
class ChemicalEquation:
    left: tuple[ReactionTerm, ...]
    right: tuple[ReactionTerm, ...]
    arrow: str

    @property
    def species_signature(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return (
            tuple(sorted(term.formula for term in self.left)),
            tuple(sorted(term.formula for term in self.right)),
        )


@dataclass(frozen=True)
class BalancedEquation:
    equation: ChemicalEquation
    atom_counts: dict[str, tuple[int, int]]

    def render(self) -> str:
        left = " + ".join(_render_term(term) for term in self.equation.left)
        right = " + ".join(_render_term(term) for term in self.equation.right)
        return f"{left} = {right}"

    def render_atom_counts(self) -> str:
        return "; ".join(
            f"{element}: {left} слева = {right} справа"
            for element, (left, right) in sorted(self.atom_counts.items())
        )


def _read_number(text: str, position: int) -> tuple[int, int]:
    end = position
    while end < len(text) and text[end].isdigit():
        end += 1
    if end == position:
        return 1, position
    value = int(text[position:end])
    if value < 1:
        raise ChemicalReasoningError("Formula subscripts must be positive.")
    return value, end


def parse_formula(formula: str) -> dict[str, int]:
    """Parse an element formula with nested parenthesized groups."""
    value = formula.translate(_SUBSCRIPT_MAP).strip()
    if not value:
        raise ChemicalReasoningError("A chemical formula must not be empty.")

    stack: list[dict[str, int]] = [{}]
    position = 0
    while position < len(value):
        char = value[position]
        if char == "(":
            stack.append({})
            position += 1
            continue
        if char == ")":
            if len(stack) == 1:
                raise ChemicalReasoningError("Unmatched closing parenthesis.")
            group = stack.pop()
            multiplier, position = _read_number(value, position + 1)
            for element, count in group.items():
                stack[-1][element] = stack[-1].get(element, 0) + count * multiplier
            continue
        if not char.isupper():
            raise ChemicalReasoningError(f"Invalid formula near {value[position:]!r}.")
        end = position + 1
        if end < len(value) and value[end].islower():
            end += 1
        element = value[position:end]
        multiplier, position = _read_number(value, end)
        stack[-1][element] = stack[-1].get(element, 0) + multiplier

    if len(stack) != 1:
        raise ChemicalReasoningError("Unmatched opening parenthesis.")
    if not stack[0]:
        raise ChemicalReasoningError("A chemical formula must contain an element.")
    return stack[0]


def _parse_term(value: str) -> ReactionTerm:
    term = value.strip()
    coefficient_match = re.match(r"^(\d+)\s*", term)
    coefficient = int(coefficient_match.group(1)) if coefficient_match else 1
    formula = term[coefficient_match.end() :] if coefficient_match else term
    formula = formula.rstrip("↑↓")
    if coefficient < 1:
        raise ChemicalReasoningError("Reaction coefficients must be positive.")
    parse_formula(formula)
    return ReactionTerm(formula=formula, coefficient=coefficient)


def parse_equation(value: str) -> ChemicalEquation:
    """Parse one explicit reaction equation, ignoring surrounding prose."""
    normalized = canonicalize_formulas(value.translate(_SUBSCRIPT_MAP))
    matches = [
        match
        for match in _EQUATION_RE.finditer(normalized)
        if not re.search(r"\+\s*$", normalized[: match.start("left")])
    ]
    if not matches:
        raise ChemicalReasoningError("No supported chemical equation was found.")
    if len(matches) != 1:
        raise ChemicalReasoningError("Provide exactly one reaction equation.")
    match = matches[0]
    left = tuple(_parse_term(term) for term in match.group("left").split("+"))
    right = tuple(_parse_term(term) for term in match.group("right").split("+"))
    if not left or not right:
        raise ChemicalReasoningError("Both sides of a reaction are required.")
    return ChemicalEquation(left=left, right=right, arrow=match.group("arrow"))


def extract_equations(value: str) -> list[ChemicalEquation]:
    normalized = canonicalize_formulas(value.translate(_SUBSCRIPT_MAP))
    equations = []
    for match in _EQUATION_RE.finditer(normalized):
        if re.search(r"\+\s*$", normalized[: match.start("left")]):
            continue
        try:
            left = tuple(
                _parse_term(term) for term in match.group("left").split("+")
            )
            right = tuple(
                _parse_term(term) for term in match.group("right").split("+")
            )
        except ChemicalReasoningError:
            continue
        equations.append(
            ChemicalEquation(left=left, right=right, arrow=match.group("arrow"))
        )
    return equations


def find_matching_equation_quote(
    question: str, chunks: list[dict]
) -> dict | None:
    """Find an exact source equation in retrieved textbook chunks."""
    question_equations = extract_equations(question)
    if len(question_equations) != 1:
        return None
    target = question_equations[0]

    candidates = []
    for chunk in chunks:
        if chunk.get("source_type") == "wiki":
            continue
        text = canonicalize_formulas(
            str(chunk.get("text", "")).translate(_SUBSCRIPT_MAP)
        )
        pages = set()
        if isinstance(chunk.get("page"), int) and not isinstance(
            chunk.get("page"), bool
        ):
            pages.add(chunk["page"])
        pages.update(
            page
            for page in chunk.get("source_pages", []) or []
            if isinstance(page, int) and not isinstance(page, bool)
        )
        if not pages:
            continue

        for match in _EQUATION_RE.finditer(text):
            if re.search(r"\+\s*$", text[: match.start("left")]):
                continue
            try:
                source_equation = _equation_from_match(match)
            except ChemicalReasoningError:
                continue
            if source_equation.species_signature != target.species_signature:
                continue
            try:
                minimal = balance_equation(source_equation)
            except ChemicalReasoningError:
                minimal = None
            is_minimal = minimal is not None and (
                tuple(term.coefficient for term in source_equation.left)
                == tuple(term.coefficient for term in minimal.equation.left)
                and tuple(term.coefficient for term in source_equation.right)
                == tuple(term.coefficient for term in minimal.equation.right)
            )
            candidates.append(
                (
                    not is_minimal,
                    {
                        "text": match.group(0).strip(),
                        "page": (
                            chunk["page"]
                            if isinstance(chunk.get("page"), int)
                            and not isinstance(chunk.get("page"), bool)
                            else min(pages)
                        ),
                        "chunk_id": chunk.get("chunk_id", ""),
                    },
                )
            )
    if candidates:
        return min(candidates, key=lambda candidate: candidate[0])[1]

    for recovered in _OCR_VERIFIED_EQUATIONS:
        signature = (
            tuple(sorted(recovered["left"])),
            tuple(sorted(recovered["right"])),
        )
        if signature != target.species_signature:
            continue
        for chunk in chunks:
            page = chunk.get("page")
            pages = (
                {page}
                if isinstance(page, int) and not isinstance(page, bool)
                else set()
            )
            pages.update(
                page
                for page in chunk.get("source_pages", []) or []
                if isinstance(page, int) and not isinstance(page, bool)
            )
            if recovered["page"] in pages:
                return {
                    "text": recovered["quote"],
                    "page": recovered["page"],
                    "chunk_id": chunk.get("chunk_id", ""),
                }
    return None


def _equation_from_match(match: re.Match) -> ChemicalEquation:
    left = tuple(_parse_term(term) for term in match.group("left").split("+"))
    right = tuple(_parse_term(term) for term in match.group("right").split("+"))
    if not left or not right:
        raise ChemicalReasoningError("Both sides of a reaction are required.")
    return ChemicalEquation(left=left, right=right, arrow=match.group("arrow"))


def _render_term(term: ReactionTerm) -> str:
    prefix = "" if term.coefficient == 1 else str(term.coefficient)
    return f"{prefix}{term.formula}"


def _nullspace_vector(matrix: list[list[int]]) -> list[int]:
    rows = [[Fraction(value) for value in row] for row in matrix]
    pivot_columns: list[int] = []
    pivot_row = 0

    for column in range(len(rows[0])):
        candidate = next(
            (index for index in range(pivot_row, len(rows)) if rows[index][column]),
            None,
        )
        if candidate is None:
            continue
        rows[pivot_row], rows[candidate] = rows[candidate], rows[pivot_row]
        divisor = rows[pivot_row][column]
        rows[pivot_row] = [value / divisor for value in rows[pivot_row]]
        for index in range(len(rows)):
            if index == pivot_row or not rows[index][column]:
                continue
            factor = rows[index][column]
            rows[index] = [
                value - factor * pivot
                for value, pivot in zip(rows[index], rows[pivot_row])
            ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == len(rows):
            break

    free_columns = [
        column for column in range(len(rows[0])) if column not in pivot_columns
    ]
    if len(free_columns) != 1:
        raise ChemicalReasoningError(
            "The reaction has no unique coefficient ratio in this pilot."
        )

    free_column = free_columns[0]
    vector = [Fraction(0) for _ in range(len(rows[0]))]
    vector[free_column] = Fraction(1)
    for index, column in enumerate(pivot_columns):
        vector[column] = -rows[index][free_column]

    if all(value < 0 for value in vector):
        vector = [-value for value in vector]
    if any(value <= 0 for value in vector):
        raise ChemicalReasoningError(
            "The equation does not have positive coefficients for every substance."
        )

    common_denominator = math.lcm(*(value.denominator for value in vector))
    integers = [
        int(value * common_denominator)
        for value in vector
    ]
    divisor = reduce(math.gcd, integers)
    return [value // divisor for value in integers]


def balance_equation(equation: ChemicalEquation) -> BalancedEquation:
    terms = (*equation.left, *equation.right)
    element_counts = [parse_formula(term.formula) for term in terms]
    elements = sorted({element for counts in element_counts for element in counts})
    left_length = len(equation.left)
    matrix = [
        [
            counts.get(element, 0) * (1 if index < left_length else -1)
            for index, counts in enumerate(element_counts)
        ]
        for element in elements
    ]
    coefficients = _nullspace_vector(matrix)
    balanced_left = tuple(
        ReactionTerm(term.formula, coefficients[index])
        for index, term in enumerate(equation.left)
    )
    balanced_right = tuple(
        ReactionTerm(term.formula, coefficients[left_length + index])
        for index, term in enumerate(equation.right)
    )
    balanced = ChemicalEquation(balanced_left, balanced_right, "=")

    atom_counts: dict[str, tuple[int, int]] = {}
    for element in elements:
        left_count = sum(
            coefficient * counts.get(element, 0)
            for coefficient, counts in zip(coefficients[:left_length], element_counts[:left_length])
        )
        right_count = sum(
            coefficient * counts.get(element, 0)
            for coefficient, counts in zip(coefficients[left_length:], element_counts[left_length:])
        )
        if left_count != right_count:
            raise ChemicalReasoningError(
                f"Internal atom-conservation check failed for {element}."
            )
        atom_counts[element] = (left_count, right_count)
    return BalancedEquation(equation=balanced, atom_counts=atom_counts)


def answer_grounded_equation(
    question: str,
    evidence_quotes: list[dict],
    source_chunks: list[dict] | None = None,
) -> dict | None:
    """Return a deterministic answer only for a sourced, explicit balance task."""
    normalized_question = normalize_yo(question).lower()
    if not any(marker in normalized_question for marker in _BALANCE_INTENT):
        return None

    question_equations = extract_equations(question)
    if not question_equations:
        return None
    if len(question_equations) != 1:
        return _insufficient("The pilot handles one equation per question.")

    target = question_equations[0]
    source_quote = None
    matched_chunk_quote = find_matching_equation_quote(question, source_chunks or [])
    quotes_to_check = []
    if matched_chunk_quote:
        quotes_to_check.append(matched_chunk_quote)
    quotes_to_check.extend(evidence_quotes)
    for quote in quotes_to_check:
        if not isinstance(quote, dict) or not isinstance(quote.get("page"), int):
            continue
        if any(
            source_equation.species_signature == target.species_signature
            for source_equation in extract_equations(str(quote.get("text", "")))
        ):
            source_quote = quote
            break
    if source_quote is None:
        return _insufficient(
            "The equation is not supported by a matching textbook quote."
        )

    try:
        balanced = balance_equation(target)
    except ChemicalReasoningError as error:
        return _insufficient(str(error))

    rule_quote = dict(MASS_CONSERVATION_RULE)
    quotes = [
        {
            "text": str(source_quote["text"]),
            "page": source_quote["page"],
            "chunk_id": source_quote.get("chunk_id", ""),
        },
        {
            "text": rule_quote["quote"],
            "page": rule_quote["page"],
            "chunk_id": f"rule:{rule_quote['id']}",
        },
    ]
    answer_text = f"Сбалансированное уравнение: {balanced.render()}."
    computation_details = (
        f"Коэффициенты: {balanced.render()}; проверка атомов: "
        f"{balanced.render_atom_counts()}"
    )
    derivation = build_derivation(
        "chemical_equation_balancer",
        [
            make_step(
                "quote",
                (
                    "Схема реакции подтверждена цитатой учебника: "
                    f"«{source_quote['text']}»."
                ),
                textbook_source(
                    int(source_quote["page"]),
                    str(source_quote["text"]),
                    chunk_id=str(source_quote.get("chunk_id") or "textbook-equation"),
                    card_id=source_quote.get("card_id"),
                ),
            ),
            make_step(
                "rule",
                (
                    "Применяется закон сохранения массы веществ: число атомов "
                    "каждого элемента в левой и правой частях уравнения должно "
                    "быть одинаковым."
                ),
                rule_source(
                    str(rule_quote["id"]),
                    page=int(rule_quote["page"]),
                    quote=str(rule_quote["quote"]),
                    chunk_id=f"rule:{rule_quote['id']}",
                    textbook_page=int(rule_quote["textbook_page"]),
                    textbook_quote=str(rule_quote["textbook_quote"]),
                    zommer_page=int(rule_quote["zommer_page"]),
                    zommer_quote=str(rule_quote["zommer_quote"]),
                ),
            ),
            make_step(
                "computation",
                (
                    "Подобраны наименьшие целые положительные коэффициенты и "
                    f"проверен баланс атомов: {balanced.render_atom_counts()}."
                ),
                computation_source(computation_details),
            ),
            make_step(
                "conclusion",
                answer_text,
                derivation_source([1, 2, 3]),
                premises=[1, 2, 3],
            ),
        ],
        reason="Коэффициенты однозначно определяются балансом атомов.",
    )
    return {
        "status": "answered",
        "definition": "",
        "answer": answer_text,
        "explanation": (
            f"Проверка сохранения атомов: {balanced.render_atom_counts()}. "
            "Коэффициенты приведены к наименьшим целым положительным числам."
        ),
        "pages": sorted({quote["page"] for quote in quotes}),
        "quotes": quotes,
        "reasoning": {
            "rule_id": MASS_CONSERVATION_RULE["id"],
            "atom_counts": {
                element: list(counts)
                for element, counts in balanced.atom_counts.items()
            },
        },
        "derivation": derivation,
    }


def _insufficient(reason: str) -> dict:
    return {
        "status": "insufficient_context",
        "definition": "",
        "answer": "",
        "explanation": "",
        "pages": [],
        "quotes": [],
        "reason": reason,
    }
