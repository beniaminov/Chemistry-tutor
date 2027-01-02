#!/usr/bin/env python
"""Evaluate the deterministic fast-path on a versioned control set.

The script does not load embeddings, Qdrant, reranker or any LLM: it only
checks fast-path answers, citations, engine selection and fallbacks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.fast_path as fast_path  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "tests" / "data" / "fast_path_questions.json"
DEFAULT_REPORT = ROOT / "docs" / "Отчёт-fast-path.md"


def _normalize_pages(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    return sorted(
        item
        for item in value
        if isinstance(item, int) and not isinstance(item, bool)
    )


def _check_case(case: dict, result: dict | None) -> tuple[list[str], dict]:
    checks = {
        "answer_checked": False,
        "answer_passed": False,
        "textbook_checked": False,
        "textbook_passed": False,
        "zommer_checked": False,
        "zommer_passed": False,
        "engine_checked": False,
        "engine_passed": False,
        "explanation_checked": False,
        "explanation_passed": False,
        "false_positive": False,
    }
    errors: list[str] = []
    expected = case.get("expected")
    if expected == "fallback":
        if result is not None:
            checks["false_positive"] = True
            errors.append(
                "ожидался отказ fast-path, получен ответ "
                f"(engine={result.get('derivation', {}).get('engine')!r})"
            )
        return errors, checks

    checks["answer_checked"] = True
    if result is None:
        errors.append("ожидался ответ, fast-path вернул None")
        return errors, checks
    answer = str(result.get("answer") or "")
    missing = [
        fragment
        for fragment in case.get("must_contain", [])
        if fragment not in answer
    ]
    forbidden = [
        fragment
        for fragment in case.get("must_not_contain", [])
        if fragment in answer
    ]
    if missing:
        errors.append("в ответе нет фрагментов: " + ", ".join(missing))
    if forbidden:
        errors.append("в ответе лишние фрагменты: " + ", ".join(forbidden))
    if not missing and not forbidden:
        checks["answer_passed"] = True

    if "engine" in case:
        checks["engine_checked"] = True
        actual_engine = str(
            (result.get("derivation") or {}).get("engine") or ""
        )
        if actual_engine == case["engine"]:
            checks["engine_passed"] = True
        else:
            errors.append(
                f"движок {actual_engine!r}, ожидался {case['engine']!r}"
            )

    if "textbook_pages" in case:
        checks["textbook_checked"] = True
        actual_pages = _normalize_pages(result.get("pages"))
        expected_pages = _normalize_pages(case["textbook_pages"])
        if actual_pages == expected_pages:
            checks["textbook_passed"] = True
        else:
            errors.append(
                f"страницы учебника {actual_pages}, ожидались {expected_pages}"
            )

    if "zommer_pages" in case:
        checks["zommer_checked"] = True
        actual_pages = _normalize_pages(result.get("zommer_pages"))
        expected_pages = _normalize_pages(case["zommer_pages"])
        if actual_pages == expected_pages:
            checks["zommer_passed"] = True
        else:
            errors.append(
                f"страницы Зоммера {actual_pages}, ожидались {expected_pages}"
            )

    if "explanation_contains" in case:
        checks["explanation_checked"] = True
        explanation = str(result.get("explanation") or "")
        missing_explanation = [
            fragment
            for fragment in case["explanation_contains"]
            if fragment not in explanation
        ]
        if missing_explanation:
            errors.append(
                "в пояснении нет фрагментов: "
                + ", ".join(missing_explanation)
            )
        else:
            checks["explanation_passed"] = True
    return errors, checks


def evaluate(questions_path: Path) -> dict:
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    cases = data.get("questions")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Контрольный набор должен содержать список questions.")
    rows: list[dict] = []
    seen_ids: set[str] = set()
    for case in cases:
        case_id = str(case.get("id") or "")
        if not case_id or case_id in seen_ids:
            raise ValueError(f"Некорректный или повторный id: {case_id!r}")
        seen_ids.add(case_id)
        started = time.perf_counter()
        result = fast_path.try_fast_answer(str(case.get("question") or ""))
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        errors, checks = _check_case(case, result)
        rows.append(
            {
                "case": case,
                "result": result,
                "errors": errors,
                "checks": checks,
                "elapsed_ms": elapsed_ms,
                "passed": not errors,
            }
        )
    return {
        "created": data.get("created", ""),
        "questions_path": questions_path,
        "rows": rows,
    }


def summarize(evaluation: dict) -> dict:
    rows = evaluation["rows"]
    totals = {
        "cases": len(rows),
        "passed": 0,
        "answer_cases": 0,
        "answer_passed": 0,
        "fallback_cases": 0,
        "fallback_passed": 0,
        "false_positives": 0,
        "textbook_checked": 0,
        "textbook_passed": 0,
        "zommer_checked": 0,
        "zommer_passed": 0,
        "engine_checked": 0,
        "engine_passed": 0,
        "explanation_checked": 0,
        "explanation_passed": 0,
        "elapsed_ms": 0.0,
    }
    categories: dict[str, dict] = defaultdict(
        lambda: {"cases": 0, "passed": 0}
    )
    for row in rows:
        checks = row["checks"]
        case = row["case"]
        category = str(case.get("category") or "other")
        categories[category]["cases"] += 1
        categories[category]["passed"] += int(row["passed"])
        totals["passed"] += int(row["passed"])
        totals["elapsed_ms"] += float(row["elapsed_ms"])
        if case.get("expected") == "fallback":
            totals["fallback_cases"] += 1
            totals["fallback_passed"] += int(not checks["false_positive"])
            totals["false_positives"] += int(checks["false_positive"])
        else:
            totals["answer_cases"] += 1
            totals["answer_passed"] += int(checks["answer_passed"])
        for prefix in (
            "textbook",
            "zommer",
            "engine",
            "explanation",
        ):
            if checks[f"{prefix}_checked"]:
                totals[f"{prefix}_checked"] += 1
                totals[f"{prefix}_passed"] += int(
                    checks[f"{prefix}_passed"]
                )
    totals["categories"] = dict(sorted(categories.items()))
    return totals


def render_report(evaluation: dict, totals: dict) -> str:
    lines = [
        "# Отчёт оценки детерминированного fast-path",
        "",
        f"Дата запуска: 2027-01-02. Набор: `{evaluation['questions_path'].relative_to(ROOT).as_posix()}`.",
        "",
        "Оценка выполняется без embeddings, Qdrant, reranker и LLM: проверяются ответы fast-path, "
        "движок, страницы учебника и книги Зоммера, пояснение и корректность отказов (переход в RAG).",
        "",
        "## Сводка",
        "",
        "| Показатель | Значение |",
        "|---|---|",
        f"| Всего вопросов | {totals['cases']} |",
        f"| Пройдено полностью | {totals['passed']} / {totals['cases']} |",
        f"| Ответы: корректный ответ | {totals['answer_passed']} / {totals['answer_cases']} |",
        f"| Отказы fast-path: корректный переход в RAG | {totals['fallback_passed']} / {totals['fallback_cases']} |",
        f"| Ложные срабатывания на вопросах-отказах | {totals['false_positives']} |",
        f"| Движок | {totals['engine_passed']} / {totals['engine_checked']} |",
        f"| Страницы учебника | {totals['textbook_passed']} / {totals['textbook_checked']} |",
        f"| Страницы книги Зоммера | {totals['zommer_passed']} / {totals['zommer_checked']} |",
        f"| Пояснение | {totals['explanation_passed']} / {totals['explanation_checked']} |",
        f"| Суммарное время fast-path | {totals['elapsed_ms']:.1f} мс |",
        "",
        "## По категориям",
        "",
        "| Категория | Пройдено | Всего |",
        "|---|---|---|",
    ]
    for name, stats in totals["categories"].items():
        lines.append(f"| {name} | {stats['passed']} | {stats['cases']} |")
    failures = [row for row in evaluation["rows"] if not row["passed"]]
    lines.extend(["", "## Ошибки", ""])
    if not failures:
        lines.append("Ошибок нет.")
    else:
        for row in failures:
            case = row["case"]
            lines.append(
                f"- `{case['id']}` ({case.get('category')}): «{case['question']}» — "
                + "; ".join(row["errors"])
            )
    lines.extend(["", "## Проверенные случаи", ""])
    lines.append("| id | Категория | Вопрос | Результат | Движок | Страницы |")
    lines.append("|---|---|---|---|---|---|")
    for row in evaluation["rows"]:
        case = row["case"]
        result = row["result"]
        engine = (
            str((result.get("derivation") or {}).get("engine") or "")
            if isinstance(result, dict)
            else "fallback"
        )
        pages = (
            f"учебник {result.get('pages')}, Зоммер {result.get('zommer_pages')}"
            if isinstance(result, dict)
            else "—"
        )
        lines.append(
            f"| {case['id']} | {case.get('category')} | {case['question']} | "
            f"{'OK' if row['passed'] else 'FAIL'} | {engine} | {pages} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="вернуть ненулевой код, если есть непройденные случаи",
    )
    args = parser.parse_args(argv)
    evaluation = evaluate(args.questions)
    totals = summarize(evaluation)
    report = render_report(evaluation, totals)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    if args.fail_on_error and totals["passed"] != totals["cases"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
