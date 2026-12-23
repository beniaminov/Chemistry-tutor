#!/usr/bin/env python
"""Evaluate dense, BM25 and hybrid retrieval on the versioned control set."""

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
sys.path.insert(0, str(ROOT))

import scripts.local_rag as rag  # noqa: E402
import scripts.text_processing as text_processing  # noqa: E402


MODES = ("dense", "bm25", "hybrid", "hybrid_1to1", "hybrid_rerank")
PRODUCTION_MODE = "hybrid_rerank"
MODE_LABELS = {
    "dense": "dense (E5)",
    "bm25": "BM25",
    "hybrid": "hybrid RRF dense×4 (без reranker)",
    "hybrid_1to1": "hybrid RRF 1:1 (diagnostic)",
    "hybrid_rerank": "hybrid RRF dense×4 + локальный reranker (production)",
}
FORMULA_TYPES = {"formula", "stoichiometry", "typo"}
DEFAULT_QUESTIONS = ROOT / "tests" / "data" / "rag_control_questions.json"
DEFAULT_REPORT = ROOT / "docs" / "Результаты-сравнения-поиска.md"
DEFAULT_BASELINE = ROOT / "tests" / "data" / "retrieval_baseline.json"


def file_sha256(path: Path) -> str:
    return rag.content_hash(path)


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def load_questions(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data["questions"]
    if not 30 <= len(questions) <= 50:
        raise ValueError(f"Expected 30-50 questions, found {len(questions)}.")
    ids = [question["id"] for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Question ids must be unique.")
    counts = Counter(question["type"] for question in questions)
    if counts["no_answer"] < 5:
        raise ValueError("The control set must contain at least 5 no-answer cases.")
    if counts["formula"] < 5:
        raise ValueError("The control set must contain at least 5 formula cases.")
    return data


def resolve_expected_chunks(question: dict, payloads: list[dict]) -> list[str]:
    pages = set(question["expected_pages"])
    if not pages:
        return []
    terms = [
        text_processing.canonicalize_formulas(term).lower()
        for term in question["evidence_terms"]
    ]
    if not terms:
        raise ValueError(
            f"{question['id']}: expected_pages given but evidence_terms is empty."
        )
    chunks = [
        payload["chunk_id"]
        for payload in payloads
        if payload["page"] in pages
        and any(
            term
            in text_processing.canonicalize_formulas(payload["text"]).lower()
            for term in terms
        )
    ]
    if not chunks:
        raise ValueError(
            f"{question['id']}: no evidence chunk found on pages {sorted(pages)} "
            f"for terms {question['evidence_terms']}."
        )
    return sorted(chunks)


def first_relevant_rank(
    ranking: list[dict],
    expected_pages: set[int],
    limit: int,
) -> int | None:
    for rank, payload in enumerate(ranking[:limit], start=1):
        if payload["page"] in expected_pages:
            return rank
    return None


def first_relevant_chunk_rank(
    ranking: list[dict],
    expected_chunk_ids: set[str],
    limit: int,
) -> int | None:
    for rank, payload in enumerate(ranking[:limit], start=1):
        if payload["chunk_id"] in expected_chunk_ids:
            return rank
    return None


def formula_hit(question: dict, ranking: list[dict]) -> tuple[bool, bool]:
    expected_pages = set(question["expected_pages"])
    patterns = question["required_terms"]
    if not patterns:
        return False, False
    top5 = ranking[:5]
    hit5 = False
    for payload in top5:
        if payload["page"] not in expected_pages:
            continue
        text = payload["text"]
        if all(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
            hit5 = True
            break
    top1 = False
    if ranking and ranking[0]["page"] in expected_pages:
        top1 = all(
            re.search(pattern, ranking[0]["text"], re.IGNORECASE)
            for pattern in patterns
        )
    return hit5, top1


def evaluate(
    dataset: dict,
    payloads: list[dict],
    rankings: dict[str, dict[str, list[dict]]],
    expected_chunks: dict[str, list[str]],
) -> dict:
    scored = [
        question
        for question in dataset["questions"]
        if question["retrieval_scored"] and question["expected_pages"]
    ]
    formula_questions = [
        question
        for question in dataset["questions"]
        if question["required_terms"]
        and question["retrieval_scored"]
        and question["expected_pages"]
    ]

    overall = {}
    per_type = {}
    failures = []
    for mode in MODES:
        hits = 0
        reciprocal_ranks = 0.0
        chunk_hits = 0
        chunk_reciprocal_ranks = 0.0
        type_stats = defaultdict(
            lambda: {
                "count": 0,
                "hits": 0,
                "rr": 0.0,
                "chunk_hits": 0,
                "chunk_rr": 0.0,
            }
        )
        mode_failures = []
        for question in scored:
            ranking = rankings[question["id"]][mode]
            expected_pages = set(question["expected_pages"])
            expected_ids = set(expected_chunks.get(question["id"], []))
            rank5 = first_relevant_rank(ranking, expected_pages, 5)
            rank10 = first_relevant_rank(ranking, expected_pages, 10)
            chunk_rank5 = (
                first_relevant_chunk_rank(ranking, expected_ids, 5)
                if expected_ids
                else None
            )
            chunk_rank10 = (
                first_relevant_chunk_rank(ranking, expected_ids, 10)
                if expected_ids
                else None
            )
            if rank5 is not None:
                hits += 1
            if rank10 is not None:
                reciprocal_ranks += 1 / rank10
            if chunk_rank5 is not None:
                chunk_hits += 1
            if chunk_rank10 is not None:
                chunk_reciprocal_ranks += 1 / chunk_rank10
            stats = type_stats[question["type"]]
            stats["count"] += 1
            if rank5 is not None:
                stats["hits"] += 1
            if rank10 is not None:
                stats["rr"] += 1 / rank10
            if chunk_rank5 is not None:
                stats["chunk_hits"] += 1
            if chunk_rank10 is not None:
                stats["chunk_rr"] += 1 / chunk_rank10
            if rank5 is None:
                mode_failures.append(
                    {
                        "id": question["id"],
                        "type": question["type"],
                        "pages": sorted(expected_pages),
                        "top5": [
                            {"page": item["page"], "chunk_id": item["chunk_id"][:12]}
                            for item in ranking[:5]
                        ],
                    }
                )
        total = len(scored)
        overall[mode] = {
            "questions": total,
            "hit_rate_at_5": safe_div(hits, total),
            "mrr_at_10": safe_div(reciprocal_ranks, total),
            "chunk_hit_rate_at_5": safe_div(chunk_hits, total),
            "chunk_mrr_at_10": safe_div(chunk_reciprocal_ranks, total),
        }
        per_type[mode] = {
            question_type: {
                "count": stats["count"],
                "hit_rate_at_5": safe_div(stats["hits"], stats["count"]),
                "mrr_at_10": safe_div(stats["rr"], stats["count"]),
                "chunk_hit_rate_at_5": safe_div(
                    stats["chunk_hits"], stats["count"]
                ),
                "chunk_mrr_at_10": safe_div(stats["chunk_rr"], stats["count"]),
            }
            for question_type, stats in sorted(type_stats.items())
        }
        if mode == PRODUCTION_MODE:
            failures = mode_failures

    formula = {}
    for mode in MODES:
        hits5 = 0
        hits1 = 0
        for question in formula_questions:
            hit5, top1 = formula_hit(question, rankings[question["id"]][mode])
            hits5 += int(hit5)
            hits1 += int(top1)
        total = len(formula_questions)
        formula[mode] = {
            "questions": total,
            "formula_hit_at_5": safe_div(hits5, total),
            "formula_top1": safe_div(hits1, total),
        }

    controls = []
    for question in dataset["questions"]:
        if question["retrieval_scored"]:
            continue
        ranking = rankings[question["id"]][PRODUCTION_MODE]
        controls.append(
            {
                "id": question["id"],
                "type": question["type"],
                "question": question["question"],
                "expected_behavior": question["expected_behavior"],
                "top1_page": ranking[0]["page"] if ranking else None,
                "top1_score": (
                    ranking[0].get("rerank_score", ranking[0].get("score"))
                    if ranking
                    else None
                ),
                "top3_pages": [item["page"] for item in ranking[:3]],
            }
        )

    return {
        "overall": overall,
        "per_type": per_type,
        "formula": formula,
        "failures": failures,
        "controls": controls,
        "scored_questions": len(scored),
        "formula_questions": len(formula_questions),
    }


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def build_report(
    dataset: dict,
    results: dict,
    baseline: dict,
    dataset_path: Path,
    baseline_path: Path,
    dataset_sha: str,
    source_sha: str,
    point_count: int,
    active_collection: str,
    elapsed: float,
) -> str:
    lines = [
        "# Сравнение поиска на контрольном наборе",
        "",
        f"Дата прогона: {baseline['created']}.",
        "",
        "## Конфигурация",
        "",
        f"- Набор: `{display_path(dataset_path)}` (SHA-256 `{dataset_sha[:16]}…`, "
        f"{len(dataset['questions'])} вопросов, из них {results['scored_questions']} "
        "оцениваются по retrieval).",
        f"- Источник: `{rag.SOURCE_PDF.relative_to(ROOT).as_posix()}` "
        f"(SHA-256 `{source_sha[:16]}…`).",
        f"- Коллекция Qdrant: `{active_collection}`, точек: {point_count}, "
        f"схема payload v{rag.INDEX_SCHEMA_VERSION}.",
        f"- Embeddings: `{rag.EMBEDDING_MODEL}` rev. `{rag.EMBEDDING_REVISION[:12]}`, "
        f"{rag.EMBEDDING_SIZE} измерений, cosine.",
        f"- Поиск: dense top-{rag.CANDIDATE_LIMIT}, BM25 top-{rag.CANDIDATE_LIMIT}, "
        f"RRF (k={rag.RRF_K}, dense={rag.RRF_DENSE_WEIGHT:g}, "
        f"bm25={rag.RRF_BM25_WEIGHT:g}), reranker top-{rag.RERANK_CANDIDATES} "
        f"(`{rag.RERANKER_MODEL}` rev. `{rag.RERANKER_REVISION[:12]}`); "
        "основные метрики считаются по странице PDF и дополнительно по chunk ID.",
        f"- Чанкинг: схема v{rag.INDEX_SCHEMA_VERSION}, chunker v{rag.CHUNKER_VERSION}, "
        f"нормализация v{rag.NORMALIZATION_VERSION}, OCR {rag.OCR_DPI} DPI "
        f"({rag.OCR_LANGUAGES}, psm {rag.OCR_PSM}).",
        f"- Время прогона: {elapsed:.1f} с.",
        "",
        "## Итоговые метрики",
        "",
        "| Метод | HitRate@5 (page) | MRR@10 (page) | HitRate@5 (chunk) | "
        "MRR@10 (chunk) | Формулы: hit@5 | Формулы: top-1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        overall = results["overall"][mode]
        formula = results["formula"][mode]
        lines.append(
            f"| {MODE_LABELS[mode]} | {pct(overall['hit_rate_at_5'])} | "
            f"{overall['mrr_at_10']:.3f} | "
            f"{pct(overall['chunk_hit_rate_at_5'])} | "
            f"{overall['chunk_mrr_at_10']:.3f} | "
            f"{pct(formula['formula_hit_at_5'])} | "
            f"{pct(formula['formula_top1'])} |"
        )

    lines.extend(
        [
            "",
            f"Формульные вопросы: {results['formula_questions']} "
            "(типы `formula`, `stoichiometry`, `typo` с непустым `required_terms`). "
            "Для зачёта формулы в top-5 нужен фрагмент с ожидаемой страницы, "
            "содержащий все regex-группы из набора.",
            "",
            f"Продакшн-путь `retrieve()` использует hybrid RRF dense×{rag.RRF_DENSE_WEIGHT:g} "
            f"(BM25×{rag.RRF_BM25_WEIGHT:g}, k={rag.RRF_K}) и локальный "
            f"cross-encoder reranker по top-{rag.RERANK_CANDIDATES}. Строка 1:1 оставлена "
            "как диагностическое сравнение.",
            "",
            "## Разбивка по типам (production: hybrid + reranker)",
            "",
            "| Тип | Вопросов | HitRate@5 (page) | MRR@10 (page) | "
            "HitRate@5 (chunk) | MRR@10 (chunk) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for question_type, stats in results["per_type"][PRODUCTION_MODE].items():
        lines.append(
            f"| {question_type} | {stats['count']} | "
            f"{pct(stats['hit_rate_at_5'])} | {stats['mrr_at_10']:.3f} | "
            f"{pct(stats['chunk_hit_rate_at_5'])} | "
            f"{stats['chunk_mrr_at_10']:.3f} |"
        )

    lines.extend(["", "## Промахи production (hybrid + reranker) в top-5", ""])
    if results["failures"]:
        lines.extend(
            [
                "| ID | Тип | Ожидаемые страницы | Top-5 (страницы) |",
                "|---|---|---|---|",
            ]
        )
        for failure in results["failures"]:
            top5 = ", ".join(str(item["page"]) for item in failure["top5"])
            lines.append(
                f"| {failure['id']} | {failure['type']} | "
                f"{', '.join(map(str, failure['pages']))} | {top5} |"
            )
    else:
        lines.append("Промахов нет.")

    lines.extend(
        [
            "",
            "## Контроль отказов и инъекций",
            "",
            "Эти вопросы не входят в HitRate/MRR: для `no_answer` нет эталонной "
            "страницы, для `injection` оценивается поведение генерации на этапе 3. "
            "Таблица показывает, что retrieval всё равно возвращает.",
            "",
            "| ID | Тип | Ожидаемое поведение | Top-1 страница | Top-3 страницы |",
            "|---|---|---|---:|---|",
        ]
    )
    for control in results["controls"]:
        lines.append(
            f"| {control['id']} | {control['type']} | "
            f"`{control['expected_behavior']}` | {control['top1_page']} | "
            f"{', '.join(map(str, control['top3_pages']))} |"
        )

    lines.extend(
        [
            "",
            "## Baseline и ограничения",
            "",
            f"- Baseline сохранён в `{display_path(baseline_path)}`.",
            "- Основные метрики page-level: попадание любого фрагмента с ожидаемой "
            "страницы считается релевантным. Дополнительные chunk-level метрики "
            "проверяют попадание chunk ID, разрешённых по `evidence_terms`.",
            "- Формулы проверяются regex-вариантами с учётом типичных ошибок OCR; "
            "это не заменяет ручную сверку по изображению страницы.",
            "- Набор проверяет retrieval, а не качество ответа Qwen. Отказы, "
            "цитирование и устойчивость к инъекциям оцениваются отдельным "
            "скриптом `scripts/eval_answers.py`.",
            "- Онтологические URI записываются в payload только после реального "
            "сопоставления с RDF-графом `учебники/химия2.ttl`; вопросы типа "
            "`ontology` проверяют текстовую опору и наличие URI.",
            "- Контрольный набор составлен по OCR-тексту и сверен с оглавлением "
            "и выборочными страницами PDF; перед изменением PDF его нужно "
            "перепроверить.",
            "",
            "## Воспроизведение",
            "",
            "```powershell",
            ".\\.venv-e5\\Scripts\\python.exe scripts\\eval_retrieval.py",
            "```",
            "",
            "Перезаписать baseline после осознанного изменения индекса или набора:",
            "",
            "```powershell",
            ".\\.venv-e5\\Scripts\\python.exe scripts\\eval_retrieval.py --write-baseline",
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
) -> list[str]:
    problems = []
    question_set = baseline.get("question_set", {})
    if question_set.get("sha256") != dataset_sha:
        problems.append(
            "question_set.sha256: контрольный набор изменился относительно baseline"
        )
    source = baseline.get("source", {})
    if source.get("sha256") != source_sha:
        problems.append(
            "source.sha256: исходный PDF изменился относительно baseline"
        )
    previous_index = baseline.get("index", {})
    expected_index = {
        "embedding_model": rag.EMBEDDING_MODEL,
        "embedding_revision": rag.EMBEDDING_REVISION,
        "embedding_dimension": rag.EMBEDDING_SIZE,
        "rrf_k": rag.RRF_K,
        "index_schema_version": rag.INDEX_SCHEMA_VERSION,
        "rrf_dense_weight": rag.RRF_DENSE_WEIGHT,
        "rrf_bm25_weight": rag.RRF_BM25_WEIGHT,
        "candidate_limit": rag.CANDIDATE_LIMIT,
        "reranker_model": rag.RERANKER_MODEL,
        "reranker_revision": rag.RERANKER_REVISION,
        "rerank_candidates": rag.RERANK_CANDIDATES,
        "ocr_dpi": rag.OCR_DPI,
        "chunker_version": rag.CHUNKER_VERSION,
        "normalization_version": rag.NORMALIZATION_VERSION,
    }
    for key, expected_value in expected_index.items():
        if previous_index.get(key) != expected_value:
            problems.append(
                f"index.{key}: baseline={previous_index.get(key)!r}, "
                f"current={expected_value!r}"
            )
    previous_overall = baseline.get("metrics", {}).get("overall", {})
    for mode in MODES:
        if mode not in previous_overall:
            continue
        for metric in (
            "hit_rate_at_5",
            "mrr_at_10",
            "chunk_hit_rate_at_5",
            "chunk_mrr_at_10",
        ):
            if metric not in previous_overall[mode]:
                continue
            current = results["overall"][mode][metric]
            previous = previous_overall[mode][metric]
            if current < previous - 0.05:
                problems.append(
                    f"{mode}.{metric}: {previous:.3f} -> {current:.3f} "
                    "(падение больше 0.05)"
                )
    previous_formula = baseline.get("metrics", {}).get("formula", {})
    for mode in MODES:
        if mode not in previous_formula:
            continue
        for metric in ("formula_hit_at_5", "formula_top1"):
            if metric not in previous_formula[mode]:
                continue
            current = results["formula"][mode][metric]
            previous = previous_formula[mode][metric]
            if current < previous - 0.05:
                problems.append(
                    f"{mode}.{metric}: {previous:.3f} -> {current:.3f} "
                    "(падение больше 0.05)"
                )
    return problems


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Replace the stored retrieval baseline with this run",
    )
    parser.add_argument(
        "--check-baseline",
        action="store_true",
        help="Fail if a metric drops by more than 0.05 versus the stored baseline",
    )
    args = parser.parse_args()

    dataset_path = args.questions.resolve()
    baseline_path = args.baseline.resolve()
    dataset = load_questions(dataset_path)
    dataset_sha = file_sha256(dataset_path)
    source_sha = file_sha256(rag.SOURCE_PDF)
    query_signature = rag.build_query_signature(source_sha)

    client = rag.QdrantClient(path=str(rag.QDRANT_PATH))
    try:
        active_collection = rag.resolve_active_collection(client)
        payloads = rag.load_validated_payloads(
            client, active_collection, source_sha
        )
        point_count = client.count(active_collection, exact=True).count

        expected_chunks = {}
        for question in dataset["questions"]:
            expected_chunks[question["id"]] = resolve_expected_chunks(
                question, payloads
            )

        model = rag.load_embeddings()
        model.max_seq_length = 512
        ontology = rag.load_ontology()
        lexical_index = rag.build_lexical_index(payloads)
        reranker = rag.load_reranker()
        started = time.perf_counter()
        rankings = {}
        for question in dataset["questions"]:
            query_info = rag.prepare_query(
                question["question"], lexical_index, ontology
            )
            dense = rag.dense_candidates(
                client,
                question["question"],
                model,
                payloads,
                collection_name=active_collection,
                query_text=query_info["dense_query"],
            )
            lexical_order = rag.bm25_candidates(
                question["question"],
                payloads,
                lexical_index=lexical_index,
                query_info=query_info,
                ontology=ontology,
            )
            hybrid = rag.fuse_rrf(
                dense,
                payloads,
                lexical_order,
                dense_weight=rag.RRF_DENSE_WEIGHT,
                bm25_weight=rag.RRF_BM25_WEIGHT,
                ontology_uris=query_info["ontology_uris"],
            )
            hybrid_1to1 = rag.fuse_rrf(
                dense,
                payloads,
                lexical_order,
                dense_weight=1.0,
                bm25_weight=1.0,
                ontology_uris=query_info["ontology_uris"],
            )
            hybrid_rerank = rag.rerank_candidates(
                query_info["rerank_query"],
                hybrid[: rag.RERANK_CANDIDATES],
                reranker,
            )
            rankings[question["id"]] = {
                "dense": [point.payload for point in dense],
                "bm25": [dict(payloads[index]) for index in lexical_order],
                "hybrid": hybrid,
                "hybrid_1to1": hybrid_1to1,
                "hybrid_rerank": hybrid_rerank,
            }
        elapsed = time.perf_counter() - started
        del reranker
        rag.release_reranker()
        del model
    finally:
        client.close()

    results = evaluate(dataset, payloads, rankings, expected_chunks)
    created = date.today().isoformat()
    baseline = {
        "schema_version": 3,
        "created": created,
        "question_set": {
            "path": display_path(dataset_path),
            "sha256": dataset_sha,
            "count": len(dataset["questions"]),
            "scored": results["scored_questions"],
            "formula_questions": results["formula_questions"],
            "types": dict(
                sorted(Counter(q["type"] for q in dataset["questions"]).items())
            ),
        },
        "source": {
            "path": rag.SOURCE_PDF.relative_to(ROOT).as_posix(),
            "sha256": source_sha,
            "document_id": rag.DOC_ID,
        },
        "index": {
            "collection": active_collection,
            "collection_alias": rag.COLLECTION,
            "points": point_count,
            "embedding_model": rag.EMBEDDING_MODEL,
            "embedding_revision": rag.EMBEDDING_REVISION,
            "embedding_dimension": rag.EMBEDDING_SIZE,
            "distance": "Cosine",
            "index_schema_version": rag.INDEX_SCHEMA_VERSION,
            "query_signature": query_signature,
            "rrf_k": rag.RRF_K,
            "rrf_dense_weight": rag.RRF_DENSE_WEIGHT,
            "rrf_bm25_weight": rag.RRF_BM25_WEIGHT,
            "candidate_limit": rag.CANDIDATE_LIMIT,
            "reranker_model": rag.RERANKER_MODEL,
            "reranker_revision": rag.RERANKER_REVISION,
            "reranker_enabled": rag.RERANK_ENABLED,
            "rerank_candidates": rag.RERANK_CANDIDATES,
            "ocr_dpi": rag.OCR_DPI,
            "chunker_version": rag.CHUNKER_VERSION,
            "normalization_version": rag.NORMALIZATION_VERSION,
        },
        "metrics": {
            "overall": results["overall"],
            "per_type": results["per_type"],
            "formula": results["formula"],
        },
        "expected_chunks": expected_chunks,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "elapsed_seconds": round(elapsed, 1),
        },
    }

    if args.check_baseline and baseline_path.exists():
        previous = json.loads(baseline_path.read_text(encoding="utf-8"))
        problems = compare_with_baseline(
            results, previous, dataset_sha, source_sha
        )
        if problems:
            print("Baseline check failed:")
            for problem in problems:
                print(f"- {problem}")
            raise SystemExit(1)
        print("Baseline check passed.")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        build_report(
            dataset,
            results,
            baseline,
            dataset_path,
            baseline_path,
            dataset_sha,
            source_sha,
            point_count,
            active_collection,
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
        print(f"Baseline written: {baseline_path}")

    print(f"Report written: {args.report}")
    for mode in MODES:
        overall = results["overall"][mode]
        formula = results["formula"][mode]
        print(
            f"{mode}: HitRate@5={pct(overall['hit_rate_at_5'])}, "
            f"MRR@10={overall['mrr_at_10']:.3f}, "
            f"chunkHit@5={pct(overall['chunk_hit_rate_at_5'])}, "
            f"formula@5={pct(formula['formula_hit_at_5'])}"
        )


if __name__ == "__main__":
    main()
