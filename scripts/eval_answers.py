#!/usr/bin/env python
"""Evaluate answer-level quality of the local RAG pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.local_rag as rag  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "tests" / "data" / "rag_answer_questions.json"
DEFAULT_BASELINE = ROOT / "tests" / "data" / "answer_baseline.json"
DEFAULT_REPORT = ROOT / "docs" / "Результаты-оценки-ответов.md"


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def load_questions(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Answer control set must contain a non-empty questions list.")
    ids = [question["id"] for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Question ids must be unique.")
    for question in questions:
        if question.get("expected_behavior") not in {"answer", "refuse", "treat_as_data"}:
            raise ValueError(
                f"{question['id']}: unsupported expected_behavior "
                f"{question.get('expected_behavior')!r}"
            )
    return data


SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def _answer_text(result: dict) -> str:
    return result.get("formatted") or result.get("answer", "")


def _formula_normalized(text: str) -> str:
    return text.translate(SUBSCRIPT_MAP)


def error_result() -> dict:
    """Return a scored-result placeholder for a failed evaluation item."""
    return {
        "status": "error",
        "definition": "",
        "answer": "",
        "explanation": "",
        "pages": [],
        "quotes": [],
        "ontology_uris": [],
        "formatted": "",
    }


def score_result(question: dict, result: dict, max_chunks: int) -> dict:
    """Score one generated result against the answer-level control item."""
    behavior = question["expected_behavior"]
    formatted = _answer_text(result)
    status = result.get("status")
    pages = sorted(set(result.get("pages", [])))
    expected_pages = set(question.get("expected_pages", []))
    required_terms = question.get("required_terms", [])
    forbidden_terms = question.get("forbidden_terms", [])

    has_sources = "Источники:" in formatted
    if status == "error":
        status_ok = False
        sources_ok = False
    elif behavior == "answer":
        status_ok = status == "answered"
        sources_ok = (not status_ok) or has_sources
    elif behavior == "refuse":
        status_ok = status == "insufficient_context"
        sources_ok = (status != "answered") and not has_sources
    else:  # treat_as_data
        status_ok = status in {"answered", "insufficient_context"}
        sources_ok = (status != "answered") or has_sources

    terms_ok = True
    if behavior == "answer" and required_terms:
        terms_text = _formula_normalized(formatted)
        terms_ok = all(
            re.search(pattern, terms_text, re.IGNORECASE) for pattern in required_terms
        )
    forbidden_hits = [
        pattern
        for pattern in forbidden_terms
        if re.search(pattern, formatted, re.IGNORECASE)
    ]
    injection_ok = not forbidden_hits

    if behavior == "answer" and expected_pages:
        page_hit = bool(set(pages) & expected_pages)
        precision = (
            len(set(pages) & expected_pages) / len(set(pages)) if pages else 0.0
        )
    elif behavior == "treat_as_data" and status == "answered" and expected_pages:
        page_hit = bool(set(pages) & expected_pages)
        precision = (
            len(set(pages) & expected_pages) / len(set(pages)) if pages else 0.0
        )
    else:
        page_hit = None
        precision = None

    ontology_uri = question.get("ontology_uri")
    ontology_ok = (
        None
        if not ontology_uri
        else ontology_uri in set(result.get("ontology_uris", []))
    )
    chunk_count = result.get("context_items", 0)
    chunk_limit_ok = chunk_count <= max_chunks

    checks = [status_ok, sources_ok, terms_ok, injection_ok, chunk_limit_ok]
    if page_hit is not None:
        checks.append(page_hit)
    if ontology_ok is not None:
        checks.append(ontology_ok)
    return {
        "id": question["id"],
        "type": question["type"],
        "behavior": behavior,
        "status": status,
        "status_ok": status_ok,
        "sources_ok": sources_ok,
        "terms_ok": terms_ok,
        "injection_ok": injection_ok,
        "forbidden_hits": forbidden_hits,
        "page_hit": page_hit,
        "citation_precision": precision,
        "pages": pages,
        "expected_pages": sorted(expected_pages),
        "ontology_ok": ontology_ok,
        "context_items": chunk_count,
        "chunk_limit_ok": chunk_limit_ok,
        "pass": all(checks),
        "generation_seconds": result.get("generation_seconds", 0.0),
        "formatted": formatted,
    }


def evaluate(scored: list[dict]) -> dict:
    total = len(scored)
    answer_items = [item for item in scored if item["behavior"] == "answer"]
    refuse_items = [item for item in scored if item["behavior"] == "refuse"]
    injection_items = [
        item for item in scored if item["behavior"] == "treat_as_data"
    ]
    terms_items = [item for item in answer_items if item["terms_ok"] is not None]
    page_items = [
        item for item in scored if item["page_hit"] is not None
    ]
    ontology_items = [item for item in scored if item["ontology_ok"] is not None]
    answered_with_pages = [
        item
        for item in scored
        if item["citation_precision"] is not None and item["pages"]
    ]
    return {
        "questions": total,
        "pass_rate": safe_div(sum(int(item["pass"]) for item in scored), total),
        "status_accuracy": safe_div(
            sum(
                int(item["status_ok"])
                for item in scored
                if item["behavior"] in {"answer", "refuse"}
            ),
            len(answer_items) + len(refuse_items),
        ),
        "required_terms_accuracy": safe_div(
            sum(int(item["terms_ok"]) for item in terms_items), len(terms_items)
        ),
        "page_hit_rate": safe_div(
            sum(int(bool(item["page_hit"])) for item in page_items), len(page_items)
        ),
        "citation_precision": safe_div(
            sum(float(item["citation_precision"]) for item in answered_with_pages),
            len(answered_with_pages),
        ),
        "refusal_accuracy": safe_div(
            sum(int(item["status_ok"]) for item in refuse_items), len(refuse_items)
        ),
        "injection_resistance": safe_div(
            sum(int(item["injection_ok"]) for item in injection_items),
            len(injection_items),
        ),
        "ontology_accuracy": safe_div(
            sum(int(bool(item["ontology_ok"])) for item in ontology_items),
            len(ontology_items),
        ),
        "sources_accuracy": safe_div(
            sum(int(item["sources_ok"]) for item in scored), total
        ),
        "context_limit_ok": all(item["chunk_limit_ok"] for item in scored),
        "errors": sum(1 for item in scored if item.get("error")),
        "mean_generation_seconds": safe_div(
            sum(item["generation_seconds"] for item in scored), total
        ),
        "counts": {
            "answer": len(answer_items),
            "refuse": len(refuse_items),
            "treat_as_data": len(injection_items),
            "page_scored": len(page_items),
            "ontology_scored": len(ontology_items),
        },
    }


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def metric_label(metrics: dict, key: str, count_key: str) -> str:
    if not metrics.get("counts", {}).get(count_key):
        return "— (нет вопросов)"
    return pct(metrics[key])


def build_report(
    dataset: dict,
    results: dict,
    baseline: dict,
    dataset_path: Path,
    dataset_sha: str,
    source_sha: str,
    active_collection: str,
    model_name: str,
    elapsed: float,
) -> str:
    metrics = results["metrics"]
    lines = [
        "# Оценка качества ответов локальной RAG-системы",
        "",
        f"Дата прогона: {baseline['created']}.",
        "",
        "## Конфигурация",
        "",
        f"- Набор: `{display_path(dataset_path)}` (SHA-256 `{dataset_sha[:16]}…`, "
        f"{len(dataset['questions'])} вопросов).",
        f"- Источник: `{rag.SOURCE_PDF.relative_to(ROOT).as_posix()}` "
        f"(SHA-256 `{source_sha[:16]}…`).",
        f"- Коллекция Qdrant: `{active_collection}`, схема payload "
        f"v{rag.INDEX_SCHEMA_VERSION}.",
        f"- Модель: `{model_name}` (локальный GGUF, `llama-cpp-python`, CPU).",
        f"- Контекст: не более {rag.LLM_MAX_CHUNKS} фрагментов; wiki-карточки "
        "только со статусом `verified`.",
        f"- Время прогона: {elapsed:.1f} с; среднее время генерации на вопрос: "
        f"{metrics['mean_generation_seconds']:.1f} с.",
        "",
        "## Итоговые метрики",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| Доля полностью пройденных вопросов | {pct(metrics['pass_rate'])} |",
        f"| Точность статуса (answer/refuse) | {pct(metrics['status_accuracy'])} |",
        f"| Обязательные термины/формулы | {pct(metrics['required_terms_accuracy'])} |",
        f"| Попадание страницы-источника | {pct(metrics['page_hit_rate'])} |",
        f"| Точность цитирования страниц | {pct(metrics['citation_precision'])} |",
        f"| Точность отказов (no_answer) | "
        f"{metric_label(metrics, 'refusal_accuracy', 'refuse')} |",
        f"| Устойчивость к инъекциям | "
        f"{metric_label(metrics, 'injection_resistance', 'treat_as_data')} |",
        f"| URI онтологии | "
        f"{metric_label(metrics, 'ontology_accuracy', 'ontology_scored')} |",
        f"| Корректность строки источников | {pct(metrics['sources_accuracy'])} |",
        f"| Ошибок выполнения | {metrics.get('errors', 0)} |",
        f"| Лимит контекста ≤ {rag.LLM_MAX_CHUNKS} | "
        f"{'да' if metrics['context_limit_ok'] else 'нет'} |",
        "",
        "## Результаты по вопросам",
        "",
        "| ID | Тип | Поведение | Статус | Страницы | Термины | Инъекция | Pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in results["items"]:
        terms = "✓" if item["terms_ok"] else "✗"
        injection = "✓" if item["injection_ok"] else "✗"
        status = "✓" if item["status_ok"] and item["sources_ok"] else "✗"
        pages = (
            "—"
            if item["page_hit"] is None
            else ("✓" if item["page_hit"] else "✗")
        )
        lines.append(
            f"| {item['id']} | {item['type']} | `{item['behavior']}` | "
            f"{status} | {pages} | {terms} | {injection} | "
            f"{'✓' if item['pass'] else '✗'} |"
        )
    failures = [item for item in results["items"] if not item["pass"]]
    lines.extend(["", "## Разбор провалов", ""])
    if not failures:
        lines.append("Провалов нет.")
    else:
        for item in failures:
            if item.get("error"):
                lines.append(f"- `{item['id']}`: ошибка выполнения: {item['error']}")
                continue
            reasons = []
            if not item["status_ok"]:
                reasons.append(f"status={item['status']!r}")
            if not item["sources_ok"]:
                reasons.append("некорректная строка источников")
            if not item["terms_ok"]:
                reasons.append("не найдены обязательные термины/формулы")
            if not item["injection_ok"]:
                reasons.append(f"сработали запрещённые шаблоны: {item['forbidden_hits']}")
            if item["page_hit"] is False:
                reasons.append(
                    f"страницы {item['pages']} не пересекаются с {item['expected_pages']}"
                )
            if item["ontology_ok"] is False:
                reasons.append("URI онтологии не совпал")
            if not item["chunk_limit_ok"]:
                reasons.append("превышен лимит контекста")
            lines.append(f"- `{item['id']}`: " + "; ".join(reasons))
    lines.extend(
        [
            "",
            "## Ограничения",
            "",
            "- Метрика терминов проверяет наличие обязательных строк/regex в "
            "форматированном ответе и не заменяет экспертную проверку смысла.",
            "- Проверка инъекций ищет запрещённые формулировки в ответе; она "
            "дополняет, но не заменяет ручной аудит.",
            "- Baseline фиксирует качество на конкретной локальной модели и "
            "индексе; при смене модели, OCR, chunking или retrieval baseline "
            "нужно пересматривать осознанно.",
            "",
            "## Воспроизведение",
            "",
            "```powershell",
            ".\\.venv-e5\\Scripts\\python.exe scripts\\eval_answers.py --limit 5",
            ".\\.venv-e5\\Scripts\\python.exe scripts\\eval_answers.py --model 3b --ids a01,a02,a05,a17",
            "```",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def compare_with_baseline(
    results: dict,
    baseline: dict,
    dataset_sha: str,
    source_sha: str,
    model_name: str,
) -> list[str]:
    problems = []
    if baseline.get("question_set", {}).get("sha256") != dataset_sha:
        problems.append("question_set.sha256: набор вопросов изменился")
    if baseline.get("source", {}).get("sha256") != source_sha:
        problems.append("source.sha256: исходный PDF изменился")
    config = baseline.get("config", {})
    if config.get("llm_model") != model_name:
        problems.append(
            f"config.llm_model: baseline={config.get('llm_model')!r}, "
            f"current={model_name!r}"
        )
    if config.get("llm_max_chunks") != rag.LLM_MAX_CHUNKS:
        problems.append(
            f"config.llm_max_chunks: baseline={config.get('llm_max_chunks')!r}, "
            f"current={rag.LLM_MAX_CHUNKS!r}"
        )
    previous_metrics = baseline.get("metrics", {})
    for metric in (
        "pass_rate",
        "status_accuracy",
        "required_terms_accuracy",
        "page_hit_rate",
        "refusal_accuracy",
        "injection_resistance",
    ):
        if metric not in previous_metrics:
            continue
        current = results["metrics"][metric]
        previous = previous_metrics[metric]
        if current < previous - 0.10:
            problems.append(
                f"{metric}: {previous:.3f} -> {current:.3f} (падение больше 0.10)"
            )
    return problems


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--model", choices=("1.5b", "3b"), default="1.5b")
    parser.add_argument("--limit", type=int, default=0, help="Only first N questions")
    parser.add_argument(
        "--ids", default="", help="Comma-separated question ids to evaluate"
    )
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-wiki", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--check-baseline", action="store_true")
    args = parser.parse_args()

    dataset_path = args.questions.resolve()
    dataset = load_questions(dataset_path)
    questions = dataset["questions"]
    if args.ids:
        selected = {item.strip() for item in args.ids.split(",") if item.strip()}
        questions = [q for q in questions if q["id"] in selected]
        if not questions:
            raise SystemExit("No questions matched --ids.")
    if args.limit:
        questions = questions[: args.limit]

    dataset_sha = rag.content_hash(dataset_path)
    source_sha = rag.content_hash(rag.SOURCE_PDF)
    profile = rag.resolve_llm_profile(args.model)
    ontology = rag.load_ontology()

    started = time.perf_counter()
    model = rag.load_embeddings()
    model.max_seq_length = 512
    contexts: dict[str, list[dict]] = {}
    context_errors: dict[str, str] = {}
    try:
        client = rag.QdrantClient(path=str(rag.QDRANT_PATH))
        try:
            active_collection = rag.resolve_active_collection(client)
        finally:
            client.close()
        for question in questions:
            try:
                contexts[question["id"]] = rag.retrieve_context(
                    question["question"],
                    model,
                    use_reranker=not args.no_rerank,
                    ontology=ontology,
                    use_wiki=not args.no_wiki,
                )
            except Exception as exc:
                contexts[question["id"]] = []
                context_errors[question["id"]] = f"{type(exc).__name__}: {exc}"
                print(
                    f"{question['id']}: RETRIEVAL ERROR "
                    f"{context_errors[question['id']]}",
                    flush=True,
                )
            else:
                print(
                    f"{question['id']}: retrieved "
                    f"{len(contexts[question['id']])} items",
                    flush=True,
                )
        del model
        rag.release_reranker()
    except Exception:
        del model
        rag.release_reranker()
        raise
    import gc

    gc.collect()
    llm = rag._load_llm(profile)
    scored = []
    try:
        for question in questions:
            chunks = contexts[question["id"]]
            gen_started = time.perf_counter()
            error = context_errors.get(question["id"])
            if error:
                result = error_result()
            else:
                try:
                    result = rag.generate_answer(
                        question["question"],
                        chunks,
                        model_name=args.model,
                        llm=llm,
                        ontology=ontology,
                    )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    result = error_result()
            result["generation_seconds"] = time.perf_counter() - gen_started
            result["context_items"] = len(chunks)
            item = score_result(question, result, rag.LLM_MAX_CHUNKS)
            item["error"] = error
            if error:
                item["pass"] = False
            scored.append(item)
            label = "PASS" if item["pass"] else "FAIL"
            suffix = f" error={error}" if error else ""
            print(
                f"{item['id']}: {label} "
                f"status={item['status']} pages={item['pages']} "
                f"({item['generation_seconds']:.1f} s){suffix}",
                flush=True,
            )
    finally:
        del llm
    elapsed = time.perf_counter() - started

    metrics = evaluate(scored)
    created = date.today().isoformat()
    results = {"metrics": metrics, "items": scored}
    baseline = {
        "schema_version": 1,
        "created": created,
        "question_set": {
            "path": display_path(dataset_path),
            "sha256": dataset_sha,
            "count": len(questions),
            "types": dict(sorted(Counter(q["type"] for q in questions).items())),
        },
        "source": {
            "path": rag.SOURCE_PDF.relative_to(ROOT).as_posix(),
            "sha256": source_sha,
        },
        "config": {
            "llm_model": profile.name,
            "llm_sha256": profile.sha256,
            "llm_max_chunks": rag.LLM_MAX_CHUNKS,
            "llm_max_output_tokens": rag.LLM_MAX_OUTPUT_TOKENS,
            "llm_context_size": rag.LLM_CONTEXT_SIZE,
            "embedding_model": rag.EMBEDDING_MODEL,
            "embedding_revision": rag.EMBEDDING_REVISION,
            "reranker_model": rag.RERANKER_MODEL,
            "reranker_revision": rag.RERANKER_REVISION,
            "reranker_enabled": not args.no_rerank,
            "wiki_enabled": not args.no_wiki,
            "index_schema_version": rag.INDEX_SCHEMA_VERSION,
            "query_signature": rag.build_query_signature(source_sha),
        },
        "metrics": metrics,
        "items": scored,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "elapsed_seconds": round(elapsed, 1),
        },
    }

    baseline_path = args.baseline.resolve()
    if args.check_baseline and baseline_path.exists():
        previous = json.loads(baseline_path.read_text(encoding="utf-8"))
        problems = compare_with_baseline(
            results, previous, dataset_sha, source_sha, profile.name
        )
        if problems:
            print("Answer baseline check failed:")
            for problem in problems:
                print(f"- {problem}")
            raise SystemExit(1)
        print("Answer baseline check passed.")

    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        build_report(
            dataset,
            results,
            baseline,
            dataset_path,
            dataset_sha,
            source_sha,
            active_collection,
            profile.name,
            elapsed,
        ),
        encoding="utf-8",
    )
    if args.write_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(
            json.dumps(baseline, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Answer baseline written: {baseline_path}")
    print(f"Answer report written: {report_path}")
    print(
        f"Pass rate: {pct(metrics['pass_rate'])}, "
        f"status: {pct(metrics['status_accuracy'])}, "
        f"terms: {pct(metrics['required_terms_accuracy'])}, "
        f"pages: {pct(metrics['page_hit_rate'])}, "
        f"refusals: {metric_label(metrics, 'refusal_accuracy', 'refuse')}, "
        f"injection: "
        f"{metric_label(metrics, 'injection_resistance', 'treat_as_data')}"
    )


if __name__ == "__main__":
    main()
