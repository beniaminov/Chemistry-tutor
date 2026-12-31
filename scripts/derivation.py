"""Unified provenance-aware derivation format for deterministic answers.

A derivation is a small, serialisable proof object:

    {
        "status": "proven" | "partial" | "not_proven",
        "strength": "strong" | "moderate" | "none",
        "engine": "chemical_equation_balancer" | "wiki_fast_path" | ...,
        "steps": [
            {
                "index": 1,
                "kind": "quote" | "ontology" | "rule" | "computation" | ...,
                "statement": "...",
                "source": {...},
                "premises": [<indices of earlier steps>],
            },
            ...
        ],
        "hypotheses": [...],
        "reason": "...",
    }

Every step must carry a non-empty source.  A conclusion step must refer to
earlier steps, and ``status="proven"`` is allowed only when all steps are
grounded and there are no hypotheses.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Iterable

DERIVATION_STATUSES = ("proven", "partial", "not_proven")
DERIVATION_STRENGTHS = ("strong", "moderate", "none")
STEP_KINDS = (
    "quote",
    "ontology",
    "rule",
    "computation",
    "hypothesis",
    "conclusion",
)
SOURCE_TYPES = (
    "textbook",
    "ontology",
    "rule",
    "computation",
    "derivation",
    "hypothesis",
)

KIND_LABELS = {
    "quote": "Цитата учебника",
    "ontology": "Факт онтологии",
    "rule": "Правило",
    "computation": "Вычисление",
    "hypothesis": "Гипотеза",
    "conclusion": "Вывод",
}
STATUS_LABELS = {
    "proven": "доказано",
    "partial": "частично подтверждено",
    "not_proven": "не доказано",
}


class DerivationValidationError(ValueError):
    """Raised when a derivation object violates the project contract."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def textbook_source(
    page: int,
    quote: str,
    *,
    chunk_id: str = "",
    card_id: str | None = None,
) -> dict:
    source = {
        "type": "textbook",
        "page": page,
        "quote": quote,
        "chunk_id": chunk_id,
    }
    if card_id:
        source["card_id"] = card_id
    return source


def ontology_source(
    uri: str,
    *,
    label: str = "",
    object_uri: str | None = None,
    predicate: str | None = None,
    value: str | None = None,
) -> dict:
    source = {
        "type": "ontology",
        "uri": uri,
        "label": label or uri,
    }
    if object_uri:
        source["object_uri"] = object_uri
    if predicate:
        source["predicate"] = predicate
    if value is not None:
        source["value"] = value
    return source


def rule_source(
    rule_id: str,
    *,
    page: int | None = None,
    quote: str = "",
    chunk_id: str = "",
) -> dict:
    source = {
        "type": "rule",
        "rule_id": rule_id,
        "quote": quote,
    }
    if page is not None:
        source["page"] = page
    if chunk_id:
        source["chunk_id"] = chunk_id
    return source


def computation_source(details: str) -> dict:
    return {
        "type": "computation",
        "details": details,
    }


def hypothesis_source(reason: str) -> dict:
    return {
        "type": "hypothesis",
        "reason": reason,
    }


def derivation_source(premises: Iterable[int]) -> dict:
    return {
        "type": "derivation",
        "premises": list(premises),
    }


def make_step(
    kind: str,
    statement: str,
    source: dict,
    *,
    index: int | None = None,
    premises: Iterable[int] | None = None,
) -> dict:
    step = {
        "kind": kind,
        "statement": statement,
        "source": source,
        "premises": list(premises or ()),
    }
    if index is not None:
        step["index"] = index
    return step


def _validate_source(source: Any) -> list[str]:
    if not isinstance(source, dict) or not source:
        return ["source must be a non-empty object"]
    source_type = source.get("type")
    if source_type not in SOURCE_TYPES:
        return [f"unsupported source type: {source_type!r}"]
    errors: list[str] = []
    if source_type == "textbook":
        if not _is_int(source.get("page")) or source["page"] < 1:
            errors.append("textbook source requires a positive integer page")
        if not _non_empty_text(source.get("quote")):
            errors.append("textbook source requires a non-empty quote")
        if not _non_empty_text(source.get("chunk_id")):
            errors.append("textbook source requires a non-empty chunk_id")
    elif source_type == "ontology":
        if not _non_empty_text(source.get("uri")):
            errors.append("ontology source requires a uri")
    elif source_type == "rule":
        if not _non_empty_text(source.get("rule_id")):
            errors.append("rule source requires a rule_id")
        if "page" in source and (
            not _is_int(source.get("page")) or source["page"] < 1
        ):
            errors.append("rule source page must be a positive integer")
    elif source_type == "computation":
        details = source.get("details")
        if not (_non_empty_text(details) or (isinstance(details, dict) and details)):
            errors.append("computation source requires details")
    elif source_type == "derivation":
        premises = source.get("premises")
        if not isinstance(premises, list) or not premises:
            errors.append("derivation source requires non-empty premises")
        elif any(not _is_int(item) for item in premises):
            errors.append("derivation source premises must be indices")
    elif source_type == "hypothesis":
        if not _non_empty_text(source.get("reason")):
            errors.append("hypothesis source requires a reason")
    return errors


def validate_derivation(derivation: Any) -> list[str]:
    """Return a list of contract violations; empty means valid."""
    errors: list[str] = []
    if not isinstance(derivation, dict):
        return ["derivation must be an object"]
    status = derivation.get("status")
    strength = derivation.get("strength")
    if status not in DERIVATION_STATUSES:
        errors.append(f"invalid derivation status: {status!r}")
    if strength not in DERIVATION_STRENGTHS:
        errors.append(f"invalid derivation strength: {strength!r}")
    if not _non_empty_text(derivation.get("engine")):
        errors.append("derivation engine must be a non-empty string")
    if not isinstance(derivation.get("hypotheses"), list):
        errors.append("derivation hypotheses must be a list")
    if not isinstance(derivation.get("reason"), str):
        errors.append("derivation reason must be a string")
    steps = derivation.get("steps")
    if not isinstance(steps, list):
        return errors + ["derivation steps must be a list"]

    has_hypothesis = False
    for position, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            errors.append(f"step {position}: must be an object")
            continue
        if step.get("index") != position:
            errors.append(
                f"step {position}: index must be {position}, got {step.get('index')!r}"
            )
        kind = step.get("kind")
        if kind not in STEP_KINDS:
            errors.append(f"step {position}: invalid kind {kind!r}")
        if kind == "hypothesis":
            has_hypothesis = True
        if not _non_empty_text(step.get("statement")):
            errors.append(f"step {position}: statement must be non-empty")
        for source_error in _validate_source(step.get("source")):
            errors.append(f"step {position}: {source_error}")
        premises = step.get("premises")
        if not isinstance(premises, list):
            errors.append(f"step {position}: premises must be a list")
        else:
            for premise in premises:
                if not _is_int(premise) or not 1 <= premise < position:
                    errors.append(
                        f"step {position}: premise {premise!r} must refer to an earlier step"
                    )

    if status == "proven":
        if not steps:
            errors.append("proven derivation requires at least one step")
        else:
            last = steps[-1]
            if not isinstance(last, dict) or last.get("kind") != "conclusion":
                errors.append("proven derivation must end with a conclusion step")
            elif not last.get("premises"):
                errors.append("conclusion step must refer to earlier steps")
        if derivation.get("hypotheses"):
            errors.append("proven derivation must not contain hypotheses")
        if has_hypothesis:
            errors.append("proven derivation must not contain hypothesis steps")
        if strength != "strong":
            errors.append("proven derivation must have strong strength")
    if status == "not_proven" and strength != "none":
        errors.append("not_proven derivation must have none strength")
    if status == "partial" and strength == "strong":
        errors.append("partial derivation cannot have strong strength")
    return errors


def build_derivation(
    engine: str,
    steps: Iterable[dict],
    *,
    hypotheses: Iterable[Any] | None = None,
    reason: str = "",
    status: str | None = None,
) -> dict:
    """Build and validate a derivation, assigning 1-based step indices."""
    normalised_steps: list[dict] = []
    for position, raw_step in enumerate(steps, start=1):
        if not isinstance(raw_step, dict):
            raise DerivationValidationError("Each derivation step must be an object.")
        step = copy.deepcopy(raw_step)
        step["index"] = position
        step.setdefault("premises", [])
        normalised_steps.append(step)
    hypothesis_list = list(hypotheses or [])

    if status is None:
        has_conclusion = bool(normalised_steps) and normalised_steps[-1].get(
            "kind"
        ) == "conclusion"
        has_valid_premises = has_conclusion and bool(
            normalised_steps[-1].get("premises")
        )
        status = (
            "proven"
            if has_conclusion and has_valid_premises and not hypothesis_list
            else "not_proven"
        )
    if status not in DERIVATION_STATUSES:
        raise DerivationValidationError(f"Invalid derivation status: {status!r}")

    if status == "proven":
        strength = "strong" if not hypothesis_list else "moderate"
    elif status == "partial":
        strength = "moderate"
    else:
        strength = "none"

    derivation = {
        "status": status,
        "strength": strength,
        "engine": engine,
        "steps": normalised_steps,
        "hypotheses": hypothesis_list,
        "reason": reason,
    }
    errors = validate_derivation(derivation)
    if errors:
        raise DerivationValidationError("; ".join(errors))
    return derivation


def derivation_status_label(status: str) -> str:
    return STATUS_LABELS.get(status, status)


def step_kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind, kind)


def render_derivation(derivation: dict) -> str:
    """Render a derivation as readable Russian text with numbered steps."""
    errors = validate_derivation(derivation)
    if errors:
        raise DerivationValidationError("; ".join(errors))
    lines = [
        "Обоснование ответа "
        f"({derivation_status_label(derivation['status'])}, "
        f"статус: {derivation['status']}; движок: {derivation['engine']}):"
    ]
    for step in derivation["steps"]:
        prefix = f"{step['index']}. [{step_kind_label(step['kind'])}]"
        line = f"{prefix} {step['statement']}"
        source = step["source"]
        source_parts: list[str] = []
        if source["type"] == "textbook":
            source_parts.append(f"учебник, с. {source['page']}")
            if source.get("quote"):
                source_parts.append(f"«{source['quote']}»")
        elif source["type"] == "ontology":
            source_parts.append(f"онтология: {source.get('label') or source['uri']}")
            if source.get("predicate"):
                source_parts.append(str(source["predicate"]))
            if source.get("object_uri"):
                source_parts.append(str(source["object_uri"]))
            if source.get("value") is not None:
                source_parts.append(str(source["value"]))
        elif source["type"] == "rule":
            source_parts.append(f"правило: {source['rule_id']}")
            if source.get("page"):
                source_parts.append(f"с. {source['page']}")
            if source.get("quote"):
                source_parts.append(f"«{source['quote']}»")
        elif source["type"] == "computation":
            source_parts.append(f"вычисление: {source['details']}")
        elif source["type"] == "derivation":
            source_parts.append(
                "посылки: "
                + ", ".join(str(item) for item in source.get("premises", []))
            )
        elif source["type"] == "hypothesis":
            source_parts.append(f"гипотеза: {source['reason']}")
        if source_parts:
            line += " — " + "; ".join(source_parts)
        lines.append(line)
    if derivation.get("reason"):
        lines.append(f"Примечание: {derivation['reason']}")
    return "\n".join(lines)


def derivation_to_dict(derivation: dict) -> dict:
    """Return a JSON-compatible deep copy after validation."""
    errors = validate_derivation(derivation)
    if errors:
        raise DerivationValidationError("; ".join(errors))
    return copy.deepcopy(derivation)


def derivation_to_json(derivation: dict) -> str:
    return json.dumps(
        derivation_to_dict(derivation),
        ensure_ascii=False,
        indent=2,
    )
