#!/usr/bin/env python
"""Local web interface: student chat plus admin wiki/ontology/materials UI."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, quote, unquote, urlsplit

from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ZOMMER_PDF = ROOT / "учебники" / "K_Zommer_Akkumulyator_Znany_Po_Khimii.pdf"

from scripts import auth  # noqa: E402
from scripts import external_llm  # noqa: E402
from scripts import fast_path  # noqa: E402
from scripts import jobs as jobs_module  # noqa: E402
from scripts import local_rag as rag  # noqa: E402
from scripts import ontology as ontology_module  # noqa: E402
from scripts import ontology_admin  # noqa: E402
from scripts import wiki  # noqa: E402

COOKIE_NAME = "chem_session"
MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_metadata(path: Path, *, with_hash: bool = True) -> dict:
    if not path.is_file():
        return {"exists": False, "name": path.name, "path": str(path)}
    stat = path.stat()
    info = {
        "exists": True,
        "name": path.name,
        "path": str(path),
        "size": stat.st_size,
        "modified_at": datetime.fromtimestamp(
            stat.st_mtime, timezone.utc
        ).isoformat(timespec="seconds"),
    }
    if with_hash:
        info["sha256"] = file_sha256(path)
    return info


def parse_multipart(content_type: str, body: bytes) -> tuple[dict, dict]:
    header = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n"
    ).encode("utf-8")
    message = BytesParser(policy=email_policy).parsebytes(header + body)
    fields: dict[str, str] = {}
    files: dict[str, dict] = {}
    if not message.is_multipart():
        return fields, files
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[name] = {"filename": filename, "data": payload}
        elif name:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def raw_wiki_relation_rows(fields: dict) -> list[dict]:
    """Extract indexed relation rows from form fields without validation."""
    rows: list[tuple[int, str, str]] = []
    for key in fields:
        match = re.fullmatch(r"relation_predicate_(\d+)", str(key))
        if not match:
            continue
        index = int(match.group(1))
        predicate = str(fields.get(key, "")).strip()
        target = str(fields.get(f"relation_target_{index}", "")).strip()
        rows.append((index, predicate, target))
    rows.sort(key=lambda item: item[0])
    return [
        {"predicate": predicate, "target": target}
        for _index, predicate, target in rows
    ]


def parse_wiki_relation_rows(fields: dict) -> list[dict]:
    """Build wiki relation objects from indexed edit-form row fields."""
    relations: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for row in raw_wiki_relation_rows(fields):
        predicate = row["predicate"]
        target = row["target"]
        if not predicate and not target:
            continue
        if not predicate or not target:
            raise wiki.WikiValidationError(
                "Для связи укажите имя связи и выберите Wiki-карточку."
            )
        key = (predicate, target)
        if key in seen:
            continue
        seen.add(key)
        relations.append(
            {
                "predicate": predicate,
                "target": target,
                "target_type": "wiki",
            }
        )
    return relations


def wiki_relation_rows(relations: object) -> list[dict]:
    """Convert stored wiki relations to rows for the edit form."""
    if not isinstance(relations, list):
        return []
    rows: list[dict] = []
    for relation in relations:
        if not isinstance(relation, dict):
            continue
        if relation.get("target_type") != "wiki":
            continue
        rows.append(
            {
                "predicate": str(relation.get("predicate", "")),
                "target": str(relation.get("target", "")),
            }
        )
    return rows


def _is_page_number(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


_FAST_PATH_METRICS = {
    "attempted": 0,
    "answered": 0,
    "fallback_none": 0,
    "fallback_error": 0,
}


def fast_path_metrics() -> dict:
    """Return a snapshot of fast-path routing counters."""
    return dict(_FAST_PATH_METRICS)


def _question_requests_ontology(question: str | None) -> bool:
    low = (question or "").lower()
    return any(marker in low for marker in ("онтолог", "uri", "понят"))


def build_web_sources(result: dict, chunks: list[dict]) -> list[dict]:
    sources: list[dict] = []
    seen: set[tuple] = set()

    def add(page: object, text: str, source_type: str) -> None:
        if not _is_page_number(page) or not text:
            return
        key = (source_type, page, text)
        if key in seen:
            return
        seen.add(key)
        sources.append(
            {
                "page": page,
                "text": text,
                "source_type": source_type,
            }
        )

    for quote_item in result.get("quotes", []) or []:
        source_type = str(quote_item.get("source_type") or "textbook")
        add(
            quote_item.get("page"),
            str(quote_item.get("text", "")).strip(),
            "zommer" if source_type == "zommer" else "textbook",
        )
    for quote_item in result.get("zommer_quotes", []) or []:
        add(
            quote_item.get("page"),
            str(quote_item.get("text", "")).strip(),
            "zommer",
        )
    return sources


def _ontology_links_for_text(
    text: str,
    allowed_uris: list[str],
    ontology=None,
) -> list[dict]:
    """Return query-relevant ontology links found in one evidence sentence."""
    if not text or not allowed_uris or ontology is None:
        return []
    allowed = set(allowed_uris)
    entries: dict[str, dict] = {}
    try:
        matches = ontology.match_text(text, max_matches=12)
    except Exception:  # noqa: BLE001 - links must not break an answer
        matches = []
    for match in matches:
        uri = getattr(match, "uri", "")
        if uri not in allowed or uri in entries:
            continue
        label = getattr(match, "label", "") or uri
        entry = ontology.by_uri.get(uri)
        if entry is not None and entry.labels:
            label = entry.labels[0]
        entries[uri] = {
            "uri": uri,
            "label": label,
            "url": "/ontology?uri=" + quote(uri),
        }
    return list(entries.values())


def _statement_page_url(source_type: str, page: int) -> str:
    prefix = "/zommer/page/" if source_type == "zommer" else "/textbook/page/"
    return f"{prefix}{page}"


def enrich_answer_links(
    result: dict,
    ontology=None,
    *,
    question: str | None = None,
) -> dict:
    """Attach browser-openable URLs for textbook/Zommer pages and ontology."""
    enriched = dict(result)
    if question is not None:
        enriched["ontology_relevant"] = _question_requests_ontology(question)
    else:
        enriched.setdefault(
            "ontology_relevant",
            bool(result.get("ontology_uris")),
        )
    pages = [
        page
        for page in result.get("pages", []) or []
        if _is_page_number(page)
    ]
    enriched["page_links"] = [
        {"page": page, "url": f"/textbook/page/{page}", "label": f"с. {page}"}
        for page in pages
    ]
    quotes: list[dict] = []
    for quote_item in result.get("quotes", []) or []:
        item = dict(quote_item)
        page = item.get("page")
        item["source_type"] = (
            "zommer" if item.get("source_type") == "zommer" else "textbook"
        )
        if _is_page_number(page):
            item["url"] = _statement_page_url(item["source_type"], page)
        quotes.append(item)
    enriched["quotes"] = quotes

    zommer_quotes: list[dict] = []
    for quote_item in result.get("zommer_quotes", []) or []:
        item = dict(quote_item)
        page = item.get("page")
        item["source_type"] = "zommer"
        if _is_page_number(page):
            item["url"] = f"/zommer/page/{page}"
        zommer_quotes.append(item)
    enriched["zommer_quotes"] = zommer_quotes
    zommer_pages: list[int] = []
    for page in list(result.get("zommer_pages", []) or []) + [
        item.get("page") for item in zommer_quotes
    ]:
        if _is_page_number(page) and page not in zommer_pages:
            zommer_pages.append(page)
    enriched["zommer_pages"] = zommer_pages
    enriched["zommer_page_links"] = [
        {"page": page, "url": f"/zommer/page/{page}", "label": f"с. {page}"}
        for page in zommer_pages
    ]

    allowed_uris = [
        uri
        for uri in result.get("ontology_uris", []) or []
        if isinstance(uri, str) and uri
    ]
    statements: list[dict] = []
    for source_type, items in (("textbook", quotes), ("zommer", zommer_quotes)):
        for quote_item in items:
            text = str(quote_item.get("text", "")).strip()
            page = quote_item.get("page")
            valid_page = _is_page_number(page)
            page_links = (
                [
                    {
                        "page": page,
                        "url": _statement_page_url(source_type, page),
                        "label": f"с. {page}",
                    }
                ]
                if valid_page
                else []
            )
            statements.append(
                {
                    "text": text,
                    "page": page if valid_page else None,
                    "source_type": source_type,
                    "page_links": page_links,
                    "ontology_links": _ontology_links_for_text(
                        text, allowed_uris, ontology
                    ),
                }
            )
    enriched["statements"] = statements

    related_quotes: list[dict] = []
    for quote_item in result.get("related_quotes", []) or []:
        item = dict(quote_item)
        page = item.get("page")
        if _is_page_number(page):
            item["url"] = f"/textbook/page/{page}"
        related_quotes.append(item)
    enriched["related_quotes"] = related_quotes
    related_page_links: list[dict] = []
    seen_related_pages: set[int] = set()
    for quote_item in related_quotes:
        page = quote_item.get("page")
        if _is_page_number(page) and page not in seen_related_pages:
            seen_related_pages.add(page)
            related_page_links.append(
                {
                    "page": page,
                    "url": f"/textbook/page/{page}",
                    "label": f"с. {page}",
                }
            )
    enriched["related_page_links"] = related_page_links
    short_answer = str(result.get("short_answer") or "").strip()
    if not short_answer and result.get("status") == "answered":
        short_answer = rag._short_answer(
            str(result.get("answer") or result.get("definition") or "")
        )
    enriched["short_answer"] = short_answer
    sources = [dict(item) for item in result.get("sources", []) or []]
    if not sources:
        for source_type, items in (("textbook", quotes), ("zommer", zommer_quotes)):
            for quote_item in items:
                page = quote_item.get("page")
                text = str(quote_item.get("text", "")).strip()
                if _is_page_number(page) and text:
                    sources.append(
                        {
                            "page": page,
                            "text": text,
                            "source_type": source_type,
                        }
                    )
    for item in sources:
        page = item.get("page")
        source_type = (
            "zommer" if item.get("source_type") == "zommer" else "textbook"
        )
        item["source_type"] = source_type
        if _is_page_number(page):
            item["url"] = _statement_page_url(source_type, page)
    enriched["sources"] = sources
    ontology_links: list[dict] = []
    for uri in result.get("ontology_uris", []) or []:
        label = uri
        if ontology is not None:
            entry = ontology.by_uri.get(uri)
            if entry is not None:
                label = entry.labels[0] if entry.labels else entry.local_name
        ontology_links.append(
            {
                "uri": uri,
                "label": label,
                "url": "/ontology?uri=" + quote(uri),
            }
        )
    enriched["ontology_links"] = ontology_links
    return enriched


_TEXTBOOK_PAGE_CACHE: dict[tuple, tuple[bytes, int]] = {}


def render_textbook_page(
    pdf_path: Path, page_number: int, dpi: int = 150
) -> tuple[bytes, int] | None:
    """Render one 1-based PDF page to PNG bytes for the browser viewer."""
    if not pdf_path.is_file():
        return None
    try:
        stat = pdf_path.stat()
        key = (
            str(pdf_path.resolve()),
            stat.st_mtime_ns,
            stat.st_size,
            page_number,
            dpi,
        )
        cached = _TEXTBOOK_PAGE_CACHE.get(key)
        if cached is not None:
            return cached
        import pymupdf

        doc = pymupdf.open(str(pdf_path))
        try:
            if page_number < 1 or page_number > doc.page_count:
                return None
            pixmap = doc[page_number - 1].get_pixmap(dpi=dpi)
            data = pixmap.tobytes("png")
            page_count = doc.page_count
        finally:
            doc.close()
    except Exception:  # noqa: BLE001 - corrupt or unavailable PDF must not crash
        return None
    if len(_TEXTBOOK_PAGE_CACHE) >= 24:
        _TEXTBOOK_PAGE_CACHE.clear()
    _TEXTBOOK_PAGE_CACHE[key] = (data, page_count)
    return data, page_count


def zommer_printed_to_pdf_page(page_number: int) -> int | None:
    """Map the printed Zommer page number to the scanned PDF page number.

    Printed pages 1-7 match PDF pages 1-7; printed page 8 is absent; from
    printed page 9 onward the PDF page is one less than the printed number.
    """
    if not isinstance(page_number, int) or isinstance(page_number, bool):
        return None
    if page_number < 1:
        return None
    if page_number <= 7:
        return page_number
    if page_number == 8:
        return None
    return page_number - 1


def render_zommer_page(
    pdf_path: Path, page_number: int, dpi: int = 150
) -> tuple[bytes, int] | None:
    """Render one printed Zommer page to PNG bytes for the browser viewer."""
    pdf_page = zommer_printed_to_pdf_page(page_number)
    if pdf_page is None:
        return None
    return render_textbook_page(pdf_path, pdf_page, dpi)


def local_rag_question(question: str, *, config: WebConfig | None = None) -> dict:
    """Production RAG call: fast-path first, otherwise local retrieval plus LLM."""
    started = time.perf_counter()
    config = config or WebConfig()
    fast_error: Exception | None = None
    _FAST_PATH_METRICS["attempted"] += 1
    try:
        fast_result = fast_path.try_fast_answer(
            question,
            wiki_path=config.wiki_path,
            ontology_path=config.ontology_path,
        )
    except Exception as exc:  # noqa: BLE001 - fast-path failure must fall back to RAG
        fast_result = None
        fast_error = exc
    if fast_result is not None:
        _FAST_PATH_METRICS["answered"] += 1
        fast_result.setdefault("related_quotes", [])
        fast_result.setdefault("short_answer", "")
        fast_result.setdefault("backend", "fast_path")
        fast_result.setdefault("llm_backend", "none")
        fast_result.setdefault("fallback", False)
        fast_result["sources"] = build_web_sources(fast_result, [])
        fast_result["elapsed_seconds"] = round(
            time.perf_counter() - started, 3
        )
        return fast_result
    if fast_error is not None:
        _FAST_PATH_METRICS["fallback_error"] += 1
        try:
            jobs_module.append_error_log(
                "fast_path",
                f"{type(fast_error).__name__}: {fast_error}",
                details={"fallback": "rag"},
                path=config.error_log_path,
            )
        except OSError:
            pass
    else:
        _FAST_PATH_METRICS["fallback_none"] += 1
    model = rag.load_embeddings()
    model.max_seq_length = 512
    chunks = rag.retrieve_context(
        question,
        model,
        use_reranker=True,
        use_wiki=True,
        rerank_limit=rag.PRODUCTION_RERANK_CANDIDATES,
    )
    llm = None
    llm_error = ""
    if config.external_client_factory is not None:
        try:
            llm = config.external_client_factory()
        except external_llm.ExternalLLMError as exc:
            llm_error = str(exc)
    else:
        external_config = external_llm.resolve_config(config.external_llm_path)
        if external_config.get("configured"):
            try:
                llm = external_llm.build_client(
                    external_config, prefer_local_bridge=True
                )
            except external_llm.ExternalLLMError as exc:
                llm_error = str(exc)
        else:
            llm_error = "Внешняя LLM не настроена или отсутствуют необходимые параметры."
    if not chunks:
        result = {
            "status": "insufficient_context",
            "definition": "",
            "answer": rag.REFUSAL_TEXT,
            "explanation": "",
            "pages": [],
            "quotes": [],
            "related_quotes": [],
            "short_answer": "",
            "ontology_uris": [],
            "formatted": rag.REFUSAL_TEXT,
        }
    else:
        result = rag.generate_answer(
            question,
            chunks[: rag.LLM_MAX_CHUNKS],
            llm=llm,
            allow_local_llm=False,
            llm_error=llm_error,
        )
    result.setdefault("related_quotes", [])
    result.setdefault("short_answer", "")
    result.setdefault("backend", "none")
    result.setdefault("fallback", False)
    if fast_error is not None:
        result["fast_path_fallback"] = True
        result["fast_path_error_type"] = type(fast_error).__name__
    result["sources"] = build_web_sources(result, chunks)
    result["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    return result


@dataclass
class WebConfig:
    root: Path = field(default_factory=lambda: ROOT)
    templates_dir: Path = field(default_factory=lambda: ROOT / "templates")
    static_dir: Path = field(default_factory=lambda: ROOT / "static")
    users_path: Path = field(default_factory=lambda: auth.USERS_PATH)
    secret_path: Path = field(default_factory=lambda: auth.SECRET_PATH)
    wiki_path: Path = field(default_factory=lambda: wiki.WIKI_PATH)
    wiki_audit_path: Path = field(default_factory=lambda: wiki.WIKI_AUDIT_PATH)
    ontology_path: Path = field(default_factory=lambda: ontology_module.ONTOLOGY_PATH)
    ontology_versions_dir: Path = field(
        default_factory=lambda: ontology_admin.VERSIONS_DIR
    )
    ontology_audit_path: Path = field(
        default_factory=lambda: ontology_admin.ONTOLOGY_AUDIT_PATH
    )
    admin_audit_path: Path = field(
        default_factory=lambda: ROOT / "data" / "admin_audit.jsonl"
    )
    error_log_path: Path = field(default_factory=lambda: jobs_module.ERROR_LOG_PATH)
    qdrant_path: Path = field(default_factory=lambda: rag.QDRANT_PATH)
    active_collection_file: Path = field(
        default_factory=lambda: rag.ACTIVE_COLLECTION_FILE
    )
    source_pdf: Path = field(default_factory=lambda: rag.SOURCE_PDF)
    zommer_pdf: Path = field(default_factory=lambda: ZOMMER_PDF)
    external_llm_path: Path = field(
        default_factory=lambda: external_llm.SETTINGS_PATH
    )
    answer_fn: Callable[[str], dict] | None = None
    external_client_factory: Callable[[], object] | None = None
    reindex_command: list[str] | None = None
    status_fn: Callable[[], dict] | None = None
    payloads_fn: Callable[[], list[dict]] | None = None


class WebApp:
    def __init__(self, config: WebConfig | None = None):
        self.config = config or WebConfig()
        self.sessions = auth.SessionManager(self.config.secret_path)
        self.jobs = jobs_module.JobManager()
        self.answer_lock = threading.Lock()
        self.templates = Environment(
            loader=FileSystemLoader(str(self.config.templates_dir)),
            autoescape=select_autoescape(["html", "xml"]),
        )
        self.templates.globals.update(
            app_name="Репетитор по химии",
            refusal_text=rag.REFUSAL_TEXT,
        )

    # ------------------------------------------------------------------ data
    def log_error(
        self, source: str, message: str, details: dict | None = None
    ) -> None:
        try:
            jobs_module.append_error_log(
                source,
                message,
                details=details,
                path=self.config.error_log_path,
            )
        except OSError:
            pass

    def append_admin_audit(
        self, action: str, actor: str, details: dict | None = None
    ) -> None:
        path = self.config.admin_audit_path
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": utc_now(),
            "action": action,
            "actor": actor,
            "details": details or {},
        }
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_admin_audit(self, limit: int = 200) -> list[dict]:
        path = self.config.admin_audit_path
        if not path.is_file():
            return []
        entries: list[dict] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                entries.append(item)
        return entries[-limit:]

    def read_manifest(self) -> dict | None:
        path = self.config.active_collection_file
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def load_payloads(self) -> list[dict]:
        if self.config.payloads_fn is not None:
            return list(self.config.payloads_fn())
        qdrant_path = self.config.qdrant_path
        if not qdrant_path.exists():
            return []
        client = rag.QdrantClient(path=str(qdrant_path))
        try:
            manifest = self.read_manifest()
            if manifest and manifest.get("collection"):
                collection = manifest["collection"]
            else:
                collection = rag.resolve_active_collection(client)
            if not client.collection_exists(collection):
                return []
            payloads: list[dict] = []
            offset = None
            while True:
                records, offset = client.scroll(
                    collection_name=collection,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    if isinstance(record.payload, dict):
                        payloads.append(record.payload)
                if offset is None:
                    break
            return payloads
        finally:
            client.close()

    def provenance_context(self, payloads: list[dict]) -> dict:
        manifest = self.read_manifest() or {}
        source_sha = ""
        if self.config.source_pdf.is_file():
            source_sha = file_sha256(self.config.source_pdf)
        else:
            source_sha = manifest.get("source_sha256", "")
        ontology_sha = ""
        if self.config.ontology_path.is_file():
            ontology_sha = ontology_module.ontology_sha256(self.config.ontology_path)
        collection = manifest.get("collection", "")
        index_signature = manifest.get("index_signature", "")
        if payloads:
            if not index_signature:
                index_signature = payloads[0].get("index_signature", "")
            if not source_sha:
                source_sha = payloads[0].get("source_sha256", "")
        return wiki.build_provenance_context(
            source_pdf_sha256=source_sha,
            ontology_sha256=ontology_sha,
            collection=collection,
            index_signature=index_signature,
        )

    def load_ontology(self):
        return ontology_module.load_ontology(self.config.ontology_path)

    def load_cards(self) -> list[dict]:
        if not self.config.wiki_path.is_file():
            return []
        return wiki.load_wiki_cards(self.config.wiki_path)

    def wiki_state(self) -> dict:
        cards = self.load_cards()
        payloads: list[dict] = []
        payload_error = ""
        try:
            payloads = self.load_payloads()
        except Exception as exc:  # noqa: BLE001 - UI should report storage issues
            payload_error = str(exc)
        ontology = self.load_ontology()
        context = self.provenance_context(payloads)
        problems = wiki.validate_cards_against_payloads(cards, payloads, ontology)
        stale = (
            wiki.stale_report(cards, payloads, ontology, context)
            if payloads
            else {}
        )
        return {
            "cards": cards,
            "payloads": payloads,
            "ontology": ontology,
            "context": context,
            "problems": problems,
            "stale": stale,
            "payload_error": payload_error,
        }

    def index_status(self) -> dict:
        if self.config.status_fn is not None:
            return self.config.status_fn()
        source = file_metadata(self.config.source_pdf)
        source["allowlisted"] = self.config.source_pdf.name == rag.SOURCE_PDF.name
        try:
            ontology_meta = ontology_module.ontology_metadata(
                self.config.ontology_path
            )
        except Exception as exc:  # noqa: BLE001
            ontology_meta = {
                "problems": [str(exc)],
                "entries": 0,
                "triples": 0,
                "sha256": "",
            }
        manifest = self.read_manifest()
        payloads: list[dict] = []
        payload_error = ""
        try:
            payloads = self.load_payloads()
        except Exception as exc:  # noqa: BLE001
            payload_error = str(exc)
        linked = sum(1 for payload in payloads if payload.get("ontology_uris"))
        cards = self.load_cards()
        stale: dict[str, list[str]] = {}
        if payloads:
            try:
                stale = wiki.stale_report(
                    cards,
                    payloads,
                    self.load_ontology(),
                    self.provenance_context(payloads),
                )
            except Exception as exc:  # noqa: BLE001
                payload_error = payload_error or str(exc)
        return {
            "source": source,
            "ontology": ontology_meta,
            "manifest": manifest,
            "index": {
                "available": bool(payloads),
                "collection": (manifest or {}).get("collection", ""),
                "points": len(payloads),
                "ontology_linked": linked,
                "error": payload_error,
            },
            "wiki": {
                "total": len(cards),
                "verified": sum(1 for card in cards if card.get("status") == "verified"),
                "draft": sum(1 for card in cards if card.get("status") == "draft"),
                "stale": len(stale),
            },
            "stale": stale,
            "jobs": self.jobs.list(limit=10),
            "errors": jobs_module.read_error_log(
                limit=10, path=self.config.error_log_path
            ),
        }

    def ask(self, question: str) -> dict:
        with self.answer_lock:
            if self.config.answer_fn is not None:
                result = self.config.answer_fn(question)
            else:
                result = local_rag_question(question, config=self.config)
            llm_error = str(result.get("llm_error") or "").strip()
            if llm_error:
                self.log_error(
                    "external_llm",
                    llm_error,
                    {
                        "provider": result.get("llm_backend", ""),
                        "model": result.get("llm_model", ""),
                    },
                )
            try:
                ontology = self.load_ontology()
            except Exception:  # noqa: BLE001 - links must still work without RDF
                ontology = None
            return enrich_answer_links(result, ontology, question=question)

    def start_reindex(self, actor: str) -> dict:
        active = next(
            (
                job
                for job in self.jobs.list(limit=20)
                if job.get("name") == "reindex"
                and job.get("status") in {"queued", "running"}
            ),
            None,
        )
        if active is not None:
            raise RuntimeError("Переиндексация уже выполняется.")
        command = self.config.reindex_command or [
            sys.executable,
            str(self.config.root / "scripts" / "local_rag.py"),
            "index",
            "--rebuild",
        ]

        def run(log) -> dict:
            try:
                return jobs_module.subprocess_job(command, cwd=self.config.root)(log)
            except Exception as exc:
                self.log_error(
                    "reindex",
                    str(exc),
                    {"command": command[1:] if len(command) > 1 else command},
                )
                raise

        job = self.jobs.start(
            "reindex",
            run,
            description="Полная переиндексация разрешённого учебника",
        )
        self.append_admin_audit(
            "reindex_started", actor, {"job_id": job["id"], "command": command}
        )
        return job

    def upload_material(
        self, filename: str, data: bytes, actor: str
    ) -> dict:
        clean_name = Path(filename or "").name
        if clean_name != self.config.source_pdf.name:
            raise ValueError(
                "Разрешена загрузка только утверждённого учебника "
                f"«{self.config.source_pdf.name}»; остальные PDF не индексируются."
            )
        if not data.startswith(b"%PDF"):
            raise ValueError("Файл не является PDF (отсутствует сигнатура %PDF).")
        if not data:
            raise ValueError("Файл пустой.")
        target = self.config.source_pdf
        target.parent.mkdir(parents=True, exist_ok=True)
        backup_path = ""
        if target.is_file():
            backups_dir = self.config.root / ".local-data" / "backups"
            backups_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = backups_dir / f"{target.stem}_{stamp}{target.suffix}"
            backup.write_bytes(target.read_bytes())
            backup_path = str(backup)
        temporary = target.with_name(target.name + ".upload.tmp")
        try:
            temporary.write_bytes(data)
            temporary.replace(target)
        finally:
            if temporary.exists():
                temporary.unlink()
        metadata = file_metadata(target)
        self.append_admin_audit(
            "material_uploaded",
            actor,
            {
                "filename": clean_name,
                "size": len(data),
                "sha256": metadata.get("sha256", ""),
                "backup": backup_path,
            },
        )
        return metadata

    def render(self, template_name: str, context: dict, status: int = 200):
        return self.templates.get_template(template_name).render(**context), status


class WebRequestHandler(BaseHTTPRequestHandler):
    server_version = "ChemistryTutorLocal/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> WebApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Keep stdout quiet; admin errors are persisted to the local error log.
        return

    # -------------------------------------------------------------- plumbing
    def _set_cookie(self, token: str, *, max_age: int = 8 * 60 * 60) -> None:
        self._cookie = (
            f"{COOKIE_NAME}={token}; Path=/; HttpOnly; SameSite=Lax; "
            f"Max-Age={max_age}"
        )

    def _read_session(self) -> dict | None:
        cookie_header = self.headers.get("Cookie", "")
        if not cookie_header:
            return None
        cookie = SimpleCookie()
        try:
            cookie.load(cookie_header)
        except Exception:  # noqa: BLE001
            return None
        morsel = cookie.get(COOKIE_NAME)
        if morsel is None:
            return None
        return self.app.sessions.read_session(morsel.value)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self'; script-src 'self'; "
            "img-src 'self' data:; base-uri 'self'; form-action 'self'",
        )
        cookie = getattr(self, "_cookie", None)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_html(
        self, template_name: str, context: dict, status: int = 200
    ) -> None:
        body, _status = self.app.render(template_name, context, status)
        self._send_bytes(status, body.encode("utf-8"), "text/html; charset=utf-8")

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _redirect(self, location: str, status: int = 303) -> None:
        self._send_bytes(status, b"", "text/plain; charset=utf-8", {"Location": location})

    def _read_body(self, limit: int) -> bytes | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > limit:
            self.close_connection = True
            self._send_json({"error": "Слишком большой запрос."}, 413)
            return None
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _parse_form(self, body: bytes) -> tuple[dict, dict]:
        content_type = self.headers.get("Content-Type", "")
        if content_type.startswith("application/json"):
            try:
                data = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return {}, {}
            return data if isinstance(data, dict) else {}, {}
        if content_type.startswith("multipart/form-data"):
            return parse_multipart(content_type, body)
        parsed = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
        return {key: values[-1] if values else "" for key, values in parsed.items()}, {}

    def _csrf_ok(self, session: dict | None, fields: dict | None = None) -> bool:
        if not session or not session.get("c"):
            return False
        supplied = (fields or {}).get("csrf_token") or self.headers.get(
            "X-CSRF-Token", ""
        )
        return bool(supplied) and auth.hmac.compare_digest(
            str(supplied), str(session["c"])
        )

    def _base_context(
        self,
        session: dict | None,
        *,
        active: str = "",
        notice: str = "",
        error: str = "",
        **extra,
    ) -> dict:
        user = self.app.sessions.session_user(session)
        csrf = session.get("c", "") if session else ""
        context = {
            "user": user,
            "is_authenticated": bool(user),
            "is_editor": auth.has_role(user, "editor"),
            "is_admin": auth.has_role(user, "admin"),
            "csrf_token": csrf,
            "active": active,
            "notice": notice,
            "error": error,
        }
        context.update(extra)
        return context

    def _require_role(
        self, session: dict | None, required: str
    ) -> bool:
        user = self.app.sessions.session_user(session)
        if not auth.has_role(user, required):
            self._send_html(
                "error.html",
                self._base_context(
                    session,
                    error="Недостаточно прав. Войдите под подходящей учётной записью.",
                    status_code=403,
                ),
                403,
            )
            return False
        return True

    # --------------------------------------------------------------- GET
    def do_GET(self) -> None:  # noqa: N802
        self._cookie = None
        try:
            self._handle_get()
        except Exception as exc:  # noqa: BLE001 - top-level safety net
            self.app.log_error("http_get", f"{type(exc).__name__}: {exc}")
            if not getattr(self, "_headers_buffer", None):
                try:
                    self._send_json({"error": "Внутренняя ошибка сервера."}, 500)
                except Exception:  # noqa: BLE001
                    pass

    def _handle_get(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        segments = [unquote(part) for part in path.split("/") if part]
        session = self._read_session()
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return
        if session is None:
            anonymous_token = self.app.sessions.create_anonymous_session()
            self._set_cookie(anonymous_token, max_age=24 * 60 * 60)
            session = self.app.sessions.read_session(anonymous_token)
        notice = (query.get("notice") or [""])[0]
        error = (query.get("error") or [""])[0]

        if path == "/healthz":
            self._send_json({"status": "ok"})
            return
        if len(segments) == 3 and segments[:2] == ["textbook", "page"]:
            raw_page = segments[2]
            is_image = raw_page.endswith(".png")
            number_text = raw_page[:-4] if is_image else raw_page
            rendered = None
            if number_text.isdigit():
                rendered = render_textbook_page(
                    self.app.config.source_pdf, int(number_text)
                )
            if rendered is None:
                if is_image:
                    self._send_json({"error": "Страница не найдена."}, 404)
                else:
                    self._send_html(
                        "error.html",
                        self._base_context(
                            session,
                            error="Страница учебника не найдена.",
                            status_code=404,
                        ),
                        404,
                    )
                return
            data, page_count = rendered
            page_number = int(number_text)
            if is_image:
                self._send_bytes(
                    200,
                    data,
                    "image/png",
                    {"Cache-Control": "public, max-age=3600"},
                )
            else:
                self._send_html(
                    "textbook_page.html",
                    self._base_context(
                        session,
                        active="chat",
                        page=page_number,
                        page_count=page_count,
                    ),
                )
            return
        if len(segments) == 3 and segments[:2] == ["zommer", "page"]:
            raw_page = segments[2]
            is_image = raw_page.endswith(".png")
            number_text = raw_page[:-4] if is_image else raw_page
            rendered = None
            if number_text.isdigit():
                rendered = render_zommer_page(
                    self.app.config.zommer_pdf, int(number_text)
                )
            if rendered is None:
                if is_image:
                    self._send_json({"error": "Страница не найдена."}, 404)
                else:
                    self._send_html(
                        "error.html",
                        self._base_context(
                            session,
                            error="Страница книги Зоммера не найдена.",
                            status_code=404,
                        ),
                        404,
                    )
                return
            data, page_count = rendered
            page_number = int(number_text)
            if is_image:
                self._send_bytes(
                    200,
                    data,
                    "image/png",
                    {"Cache-Control": "public, max-age=3600"},
                )
            else:
                max_printed = page_count + 1
                prev_page = (
                    7
                    if page_number == 9
                    else (page_number - 1 if page_number > 1 else None)
                )
                next_page = (
                    9
                    if page_number == 7
                    else (
                        page_number + 1
                        if page_number < max_printed
                        else None
                    )
                )
                self._send_html(
                    "zommer_page.html",
                    self._base_context(
                        session,
                        active="chat",
                        page=page_number,
                        pdf_page=zommer_printed_to_pdf_page(page_number),
                        page_count=page_count,
                        prev_page=prev_page,
                        next_page=next_page,
                    ),
                )
            return
        if segments == ["ontology"]:
            uri = (query.get("uri") or [""])[0].strip()
            ontology = None
            selected = None
            if uri:
                try:
                    ontology = self.app.load_ontology()
                    selected = ontology_module.entry_details(
                        uri, self.app.config.ontology_path
                    )
                except Exception:  # noqa: BLE001 - show a clean 404 below
                    selected = None
            if selected is None:
                self._send_html(
                    "error.html",
                    self._base_context(
                        session,
                        error="Понятие онтологии не найдено.",
                        status_code=404,
                    ),
                    404,
                )
                return
            relations = []
            for relation in selected.get("relations", []):
                item = dict(relation)
                target = item.get("target")
                if (
                    item.get("is_uri")
                    and ontology is not None
                    and target in ontology.by_uri
                ):
                    item["url"] = "/ontology?uri=" + quote(target)
                relations.append(item)
            selected = {
                **selected,
                "relations": relations,
                "rule_uses_links": [
                    {"uri": uri, "label": uri.rsplit("#", 1)[-1]}
                    for uri in selected.get("rule_uses_property", [])
                ],
                "rule_yields_links": [
                    {"uri": uri, "label": uri.rsplit("#", 1)[-1]}
                    for uri in selected.get("rule_yields_class", [])
                ],
            }
            self._send_html(
                "ontology_entry.html",
                self._base_context(session, active="", selected=selected),
            )
            return
        if not segments:
            self._send_html(
                "chat.html",
                self._base_context(session, active="chat", notice=notice, error=error),
            )
            return
        if segments == ["login"]:
            if self.app.sessions.is_authenticated(session):
                self._redirect("/admin")
                return
            self._send_html(
                "login.html",
                self._base_context(session, active="login", notice=notice, error=error),
            )
            return
        if segments == ["admin"]:
            if not self._require_role(session, "editor"):
                return
            self._send_html(
                "admin_dashboard.html",
                self._base_context(
                    session,
                    active="admin",
                    notice=notice,
                    error=error,
                    status=self.app.index_status(),
                ),
            )
            return
        if segments == ["admin", "materials"]:
            if not self._require_role(session, "admin"):
                return
            status = self.app.index_status()
            job_id = (query.get("job") or [""])[0]
            self._send_html(
                "admin_materials.html",
                self._base_context(
                    session,
                    active="materials",
                    notice=notice,
                    error=error,
                    status=status,
                    selected_job=self.app.jobs.get(job_id) if job_id else None,
                    errors=jobs_module.read_error_log(
                        limit=30, path=self.app.config.error_log_path
                    ),
                ),
            )
            return
        if segments == ["admin", "jobs"]:
            if not self._require_role(session, "editor"):
                return
            self._send_html(
                "admin_jobs.html",
                self._base_context(
                    session,
                    active="jobs",
                    notice=notice,
                    error=error,
                    jobs=self.app.jobs.list(limit=50),
                ),
            )
            return
        if len(segments) == 3 and segments[:2] == ["admin", "jobs"]:
            if not self._require_role(session, "editor"):
                return
            job = self.app.jobs.get(segments[2])
            if job is None:
                self._send_json({"error": "Задача не найдена."}, 404)
                return
            self._send_json(job)
            return
        if segments == ["admin", "wiki"]:
            if not self._require_role(session, "editor"):
                return
            state = self.app.wiki_state()
            search_query = (query.get("q") or [""])[0].strip()
            total_cards = len(state["cards"])
            if search_query:
                state = {
                    **state,
                    "cards": wiki.filter_cards(state["cards"], search_query),
                }
            state = {
                **state,
                "search_query": search_query,
                "total_cards": total_cards,
            }
            self._send_html(
                "admin_wiki_list.html",
                self._base_context(
                    session,
                    active="wiki",
                    notice=notice,
                    error=error,
                    state=state,
                ),
            )
            return
        if len(segments) == 3 and segments[:2] == ["admin", "wiki"]:
            if not self._require_role(session, "editor"):
                return
            self._wiki_edit_page(session, segments[2], notice, error)
            return
        if segments == ["admin", "ontology"]:
            if not self._require_role(session, "admin"):
                return
            self._ontology_page(session, query, notice, error)
            return
        if segments == ["admin", "llm"]:
            if not self._require_role(session, "admin"):
                return
            current = external_llm.resolve_config(self.app.config.external_llm_path)
            self._send_html(
                "admin_llm.html",
                self._base_context(
                    session,
                    active="llm",
                    notice=notice,
                    error=error,
                    providers=external_llm.catalog(),
                    current=external_llm.public_config(current),
                    connection=external_llm.describe_connection(current),
                ),
            )
            return
        if segments == ["admin", "audit"]:
            if not self._require_role(session, "editor"):
                return
            wiki_audit = wiki.read_audit(
                limit=100, audit_path=self.app.config.wiki_audit_path
            )
            ontology_audit = ontology_admin.read_audit(
                limit=100, audit_path=self.app.config.ontology_audit_path
            )
            admin_audit = self.app.read_admin_audit(limit=100)
            combined = sorted(
                [
                    {**item, "kind": "wiki"} for item in wiki_audit
                ]
                + [{**item, "kind": "ontology"} for item in ontology_audit]
                + [{**item, "kind": "admin"} for item in admin_audit],
                key=lambda item: item.get("timestamp", ""),
                reverse=True,
            )
            self._send_html(
                "admin_audit.html",
                self._base_context(
                    session,
                    active="audit",
                    notice=notice,
                    error=error,
                    entries=combined[:150],
                ),
            )
            return
        self._send_html(
            "error.html",
            self._base_context(
                session,
                error="Страница не найдена.",
                status_code=404,
            ),
            404,
        )

    def _serve_static(self, relative: str) -> None:
        static_dir = self.app.config.static_dir.resolve()
        try:
            target = (static_dir / relative).resolve()
            target.relative_to(static_dir)
        except (ValueError, OSError):
            self._send_json({"error": "Not found"}, 404)
            return
        if not target.is_file():
            self._send_json({"error": "Not found"}, 404)
            return
        content_types = {
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".ico": "image/x-icon",
        }
        content_type = content_types.get(target.suffix.lower(), "application/octet-stream")
        self._send_bytes(
            200,
            target.read_bytes(),
            content_type,
            {"Cache-Control": "public, max-age=300"},
        )

    def _wiki_edit_page(
        self, session: dict | None, card_id: str, notice: str, error: str,
        *, form_values: dict | None = None, status: int = 200,
        relation_rows: list[dict] | None = None,
    ) -> None:
        state = self.app.wiki_state()
        card = next(
            (item for item in state["cards"] if item["id"] == card_id), None
        )
        if card is None:
            self._send_html(
                "error.html",
                self._base_context(
                    session, error="Wiki-карточка не найдена.", status_code=404
                ),
                404,
            )
            return
        if form_values is not None:
            card = {**card, **form_values}
        if relation_rows is None:
            relation_rows = wiki_relation_rows(card.get("relations", []))
        if not relation_rows:
            relation_rows = [{"predicate": "", "target": ""}]
        relation_targets = sorted(
            (
                item
                for item in state["cards"]
                if item.get("id") and item.get("id") != card_id
            ),
            key=lambda item: (
                str(item.get("title", "")).lower(),
                str(item.get("id", "")),
            ),
        )
        targets_by_id = {str(item["id"]): item for item in relation_targets}
        relation_rows = [
            {
                **row,
                "target_title": str(
                    targets_by_id.get(str(row.get("target", "")), {}).get(
                        "title", ""
                    )
                ),
            }
            for row in relation_rows
        ]
        relation_names = wiki.load_relation_names(self.app.config.wiki_path)
        for row in relation_rows:
            predicate = str(row.get("predicate", "")).strip()
            if predicate and predicate not in relation_names:
                relation_names.append(predicate)
        audit_entries = [
            entry
            for entry in wiki.read_audit(
                limit=500, audit_path=self.app.config.wiki_audit_path
            )
            if entry.get("card_id") == card_id
        ][-30:]
        ontology_entries = sorted(
            state["ontology"].entries,
            key=lambda entry: (entry.labels[0] if entry.labels else entry.local_name).lower(),
        )
        self._send_html(
            "admin_wiki_edit.html",
            self._base_context(
                session,
                active="wiki",
                notice=notice,
                error=error,
                card=card,
                stale=state["stale"].get(card_id, []),
                audit_entries=audit_entries,
                ontology_entries=ontology_entries,
                relation_rows=relation_rows,
                relation_targets=relation_targets,
                relation_names=relation_names,
                card_types=wiki.ALLOWED_CARD_TYPES,
                relations_json=json.dumps(
                    card.get("relations", []), ensure_ascii=False, indent=2
                ),
                aliases_text="\n".join(card.get("aliases", [])),
                pages_text=", ".join(str(page) for page in card.get("source_pages", [])),
                uris_text="\n".join(card.get("ontology_uris", [])),
                examples_text="\n".join(card.get("examples", [])),
            ),
            status,
        )

    def _ontology_page(
        self, session: dict | None, query: dict, notice: str, error: str,
        *, text_override: str | None = None, status: int = 200,
    ) -> None:
        ontology_path = self.app.config.ontology_path
        metadata = ontology_module.ontology_metadata(ontology_path)
        ontology = self.app.load_ontology()
        selected_uri = (query.get("uri") or [""])[0]
        selected = (
            ontology_module.entry_details(selected_uri, ontology_path)
            if selected_uri
            else None
        )
        if selected is not None:
            selected = {
                **selected,
                "rule_uses_links": [
                    {"uri": uri, "label": uri.rsplit("#", 1)[-1]}
                    for uri in selected.get("rule_uses_property", [])
                ],
                "rule_yields_links": [
                    {"uri": uri, "label": uri.rsplit("#", 1)[-1]}
                    for uri in selected.get("rule_yields_class", [])
                ],
            }
        entries = sorted(
            ontology.entries,
            key=lambda entry: (
                entry.labels[0] if entry.labels else entry.local_name
            ).lower(),
        )
        versions = list(
            reversed(
                ontology_admin.read_versions(self.app.config.ontology_versions_dir)
            )
        )
        audit_entries = ontology_admin.read_audit(
            limit=50, audit_path=self.app.config.ontology_audit_path
        )
        try:
            ttl_text = (
                text_override
                if text_override is not None
                else ontology_path.read_text(encoding="utf-8")
            )
        except OSError:
            ttl_text = ""
        cards = self.app.load_cards()
        linked_cards = [
            card
            for card in cards
            if selected_uri and selected_uri in card.get("ontology_uris", [])
        ]
        self._send_html(
            "admin_ontology.html",
            self._base_context(
                session,
                active="ontology",
                notice=notice,
                error=error,
                metadata=metadata,
                entries=entries,
                selected=selected,
                selected_uri=selected_uri,
                linked_cards=linked_cards,
                versions=versions,
                audit_entries=audit_entries,
                ttl_text=ttl_text,
            ),
            status,
        )

    # --------------------------------------------------------------- POST
    def do_POST(self) -> None:  # noqa: N802
        self._cookie = None
        try:
            self._handle_post()
        except Exception as exc:  # noqa: BLE001
            self.app.log_error(
                "http_post",
                f"{type(exc).__name__}: {exc}",
                {"path": urlsplit(self.path).path},
            )
            if not getattr(self, "_headers_buffer", None):
                try:
                    self._send_json({"error": "Внутренняя ошибка сервера."}, 500)
                except Exception:  # noqa: BLE001
                    pass

    def _handle_post(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        segments = [unquote(part) for part in path.split("/") if part]
        session = self._read_session()
        is_upload = path == "/admin/materials/upload"
        body = self._read_body(MAX_UPLOAD_BYTES if is_upload else MAX_BODY_BYTES)
        if body is None:
            return
        fields, files = self._parse_form(body)
        if not self._csrf_ok(session, fields):
            if path.startswith("/api/"):
                self._send_json({"error": "Недействительный CSRF-токен."}, 403)
            else:
                self._send_html(
                    "error.html",
                    self._base_context(
                        session,
                        error="Недействительный CSRF-токен. Обновите страницу.",
                        status_code=403,
                    ),
                    403,
                )
            return

        if path == "/login":
            username = str(fields.get("username", "")).strip()
            password = str(fields.get("password", ""))
            user = auth.authenticate(
                username, password, path=self.app.config.users_path
            )
            if user is None:
                self._send_html(
                    "login.html",
                    self._base_context(
                        session,
                        active="login",
                        error="Неверный логин или пароль.",
                    ),
                    401,
                )
                return
            token = self.app.sessions.create_session(user)
            self._set_cookie(token)
            self._redirect("/admin")
            return
        if path == "/logout":
            self._set_cookie(
                self.app.sessions.create_anonymous_session(), max_age=24 * 60 * 60
            )
            self._redirect("/")
            return
        if path == "/api/ask":
            question = str(fields.get("question", "")).strip()
            if not question:
                self._send_json({"error": "Введите вопрос."}, 400)
                return
            if len(question) > rag.MAX_QUESTION_CHARS:
                self._send_json(
                    {"error": "Вопрос превышает допустимую длину."}, 400
                )
                return
            try:
                result = self.app.ask(question)
            except Exception as exc:  # noqa: BLE001
                self.app.log_error(
                    "chat",
                    f"{type(exc).__name__}: {exc}",
                    {"question_length": len(question)},
                )
                self._send_json(
                    {
                        "error": (
                            "Не удалось получить ответ. "
                            "Попробуйте позже или проверьте журнал ошибок."
                        )
                    },
                    500,
                )
                return
            self._send_json(result)
            return

        # Admin endpoints below require an authenticated role.
        user = self.app.sessions.session_user(session)
        if path.startswith("/admin/"):
            required = "admin" if (
                path.startswith("/admin/materials")
                or path.startswith("/admin/ontology")
                or path.startswith("/admin/llm")
            ) else "editor"
            if not auth.has_role(user, required):
                self._send_html(
                    "error.html",
                    self._base_context(
                        session,
                        error="Недостаточно прав для этого действия.",
                        status_code=403,
                    ),
                    403,
                )
                return
        else:
            self._send_html(
                "error.html",
                self._base_context(session, error="Страница не найдена.", status_code=404),
                404,
            )
            return
        actor = user["username"] if user else "unknown"

        if path == "/admin/materials/upload":
            uploaded = files.get("file")
            if not uploaded:
                self._redirect(
                    "/admin/materials?error="
                    + quote("Выберите PDF-файл утверждённого учебника.")
                )
                return
            try:
                metadata = self.app.upload_material(
                    uploaded["filename"], uploaded["data"], actor
                )
            except ValueError as exc:
                self._redirect("/admin/materials?error=" + quote(str(exc)))
                return
            self._redirect(
                "/admin/materials?notice="
                + quote(
                    f"Файл загружен (SHA-256 {metadata['sha256'][:12]}…). "
                    "Запустите переиндексацию для обновления корпуса."
                )
            )
            return
        if path == "/admin/materials/reindex":
            try:
                job = self.app.start_reindex(actor)
            except RuntimeError as exc:
                self._redirect("/admin/materials?error=" + quote(str(exc)))
                return
            self._redirect(
                "/admin/materials?job="
                + quote(job["id"])
                + "&notice="
                + quote("Переиндексация запущена в фоне.")
            )
            return
        if path == "/admin/llm":
            provider_id = str(fields.get("provider", "")).strip()
            choice = str(fields.get("model_choice", "")).strip()
            custom_model = str(fields.get("custom_model", "")).strip()
            if custom_model:
                model_id = custom_model
            elif "|" in choice:
                provider_id, model_id = choice.split("|", 1)
            else:
                model_id = ""
            if external_llm.provider_by_id(provider_id) is None:
                self._redirect(
                    "/admin/llm?error=" + quote("Выберите провайдера из списка.")
                )
                return
            if not external_llm.valid_model_id(model_id):
                self._redirect(
                    "/admin/llm?error="
                    + quote(
                        "Выберите модель из списка или укажите корректный ID модели."
                    )
                )
                return
            try:
                timeout = float(str(fields.get("timeout_seconds", "")).strip())
            except ValueError:
                timeout = 0.0
            if not (
                external_llm.MIN_TIMEOUT_SECONDS
                <= timeout
                <= external_llm.MAX_TIMEOUT_SECONDS
            ):
                self._redirect(
                    "/admin/llm?error="
                    + quote("Таймаут должен быть числом от 5 до 60 секунд.")
                )
                return
            base_url = str(fields.get("base_url", "")).strip()
            existing = external_llm.load_settings(self.app.config.external_llm_path)
            api_key = str(fields.get("api_key", "")).strip()
            key_cleared = False
            if fields.get("clear_key") in {"1", "on", "true", "True"}:
                api_key = ""
                key_cleared = True
            elif not api_key:
                if existing.get("provider") == provider_id:
                    api_key = str(existing.get("api_key") or "")
                else:
                    key_cleared = bool(existing.get("api_key"))
            external_llm.write_settings(
                self.app.config.external_llm_path,
                {
                    "provider": provider_id,
                    "model": model_id,
                    "api_key": api_key,
                    "base_url": base_url,
                    "timeout_seconds": timeout,
                },
            )
            self.app.append_admin_audit(
                "llm_settings_update",
                actor,
                {
                    "provider": provider_id,
                    "model": model_id,
                    "api_key_masked": external_llm.mask_api_key(api_key),
                    "base_url": base_url,
                    "timeout_seconds": timeout,
                    "key_cleared": key_cleared,
                },
            )
            message = "Настройки внешней LLM сохранены."
            if key_cleared and not fields.get("clear_key") and api_key == "":
                message += (
                    " Провайдер изменён: прежний API-ключ очищен. "
                    "Введите ключ нового провайдера."
                )
            if not api_key:
                if provider_id == "opencode" and external_llm.opencode_bridge_ready():
                    message = (
                        "Настройки сохранены. Установленный OpenCode CLI "
                        "будет использоваться как локальный мост; авторизация "
                        "и доступность модели проверяются при запросе."
                    )
                else:
                    message = (
                        "Настройки сохранены, но API-ключ не указан — "
                        "внешняя LLM отключена."
                    )
            self._redirect("/admin/llm?notice=" + quote(message))
            return
        if path == "/admin/llm/test":
            config = external_llm.resolve_config(self.app.config.external_llm_path)
            if not config.get("configured"):
                self._redirect(
                    "/admin/llm?error="
                    + quote("Сначала сохраните провайдера, модель и API-ключ.")
                )
                return
            details = {
                "provider": config.get("provider"),
                "model": config.get("model"),
            }
            try:
                client = external_llm.build_client(
                    config,
                    timeout_seconds=min(
                        float(config.get("timeout_seconds", 10.0)), 10.0
                    ),
                    prefer_local_bridge=True,
                )
                reply = client.check_connection()
            except external_llm.ExternalLLMError as exc:
                message = str(exc)
                self.app.log_error("external_llm", message, details)
                self.app.append_admin_audit(
                    "llm_connection_test",
                    actor,
                    {**details, "success": False},
                )
                self._redirect(
                    "/admin/llm?error="
                    + quote(f"Проверка не удалась: {message}")
                )
                return
            self.app.append_admin_audit(
                "llm_connection_test",
                actor,
                {**details, "success": True},
            )
            self._redirect(
                "/admin/llm?notice="
                + quote(f"Соединение работает, ответ модели: {reply}")
            )
            return
        if path == "/admin/wiki/draft":
            term = str(fields.get("term", "")).strip()
            card_id = str(fields.get("card_id", "")).strip() or None
            aliases = [
                part.strip()
                for part in re.split(r"[,\n]", str(fields.get("aliases", "")))
                if part.strip()
            ]
            topic = str(fields.get("topic", "")).strip()
            replace = fields.get("replace") in {"1", "on", "true", "True"}
            try:
                state_payloads = self.app.load_payloads()
                if not state_payloads:
                    raise wiki.WikiValidationError(
                        "Активный индекс недоступен; сначала выполните индексацию."
                    )
                card = wiki.generate_draft_card(
                    term,
                    state_payloads,
                    self.app.load_ontology(),
                    card_id=card_id,
                    aliases=aliases or None,
                    topic=topic,
                    actor=actor,
                    context=self.app.provenance_context(state_payloads),
                    ontology_path=self.app.config.ontology_path,
                    path=self.app.config.wiki_path,
                    audit_path=self.app.config.wiki_audit_path,
                    replace=replace,
                )
            except wiki.WikiValidationError as exc:
                self._redirect("/admin/wiki?error=" + quote(str(exc)))
                return
            self._redirect(
                "/admin/wiki/"
                + quote(card["id"])
                + "?notice="
                + quote("Черновик создан из активного индекса; проверьте цитату и опубликуйте.")
            )
            return
        if len(segments) >= 3 and segments[:2] == ["admin", "wiki"]:
            card_id = segments[2]
            action = segments[3] if len(segments) > 3 else "save"
            if action == "verify":
                try:
                    payloads = self.app.load_payloads()
                    if not payloads:
                        raise wiki.WikiValidationError(
                            "Активный индекс недоступен; публикация невозможна."
                        )
                    context = self.app.provenance_context(payloads)
                    manifest = self.app.read_manifest() or {}
                    current_source = (
                        file_sha256(self.app.config.source_pdf)
                        if self.app.config.source_pdf.is_file()
                        else ""
                    )
                    if (
                        current_source
                        and manifest.get("source_sha256")
                        and current_source != manifest["source_sha256"]
                    ):
                        raise wiki.WikiValidationError(
                            "PDF-источник изменён после индексации; переиндексируйте корпус."
                        )
                    card = wiki.verify_card(
                        card_id,
                        actor,
                        path=self.app.config.wiki_path,
                        payloads=payloads,
                        ontology=self.app.load_ontology(),
                        ontology_path=self.app.config.ontology_path,
                        context=context,
                        actor=actor,
                        audit_path=self.app.config.wiki_audit_path,
                    )
                except wiki.WikiValidationError as exc:
                    self._redirect(
                        f"/admin/wiki/{quote(card_id)}?error=" + quote(str(exc))
                    )
                    return
                self._redirect(
                    f"/admin/wiki/{quote(card_id)}?notice="
                    + quote(f"Карточка опубликована ({card['verified_at']}).")
                )
                return
            if action == "unpublish":
                try:
                    wiki.unpublish_card(
                        card_id,
                        actor,
                        str(fields.get("reason", "")),
                        path=self.app.config.wiki_path,
                        audit_path=self.app.config.wiki_audit_path,
                    )
                except wiki.WikiValidationError as exc:
                    self._redirect(
                        f"/admin/wiki/{quote(card_id)}?error=" + quote(str(exc))
                    )
                    return
                self._redirect(
                    f"/admin/wiki/{quote(card_id)}?notice="
                    + quote("Карточка снята с публикации и возвращена в черновики.")
                )
                return
            if action == "recheck":
                try:
                    payloads = self.app.load_payloads()
                    if not payloads:
                        raise wiki.WikiValidationError(
                            "Активный индекс недоступен; проверка невозможна."
                        )
                    wiki.recheck_card(
                        card_id,
                        actor,
                        payloads,
                        self.app.load_ontology(),
                        self.app.provenance_context(payloads),
                        ontology_path=self.app.config.ontology_path,
                        path=self.app.config.wiki_path,
                        audit_path=self.app.config.wiki_audit_path,
                    )
                except wiki.WikiValidationError as exc:
                    self._redirect(
                        f"/admin/wiki/{quote(card_id)}?error=" + quote(str(exc))
                    )
                    return
                self._redirect(
                    f"/admin/wiki/{quote(card_id)}?notice="
                    + quote("Цитата и URI подтверждены; снимок происхождения обновлён.")
                )
                return
            if action != "save":
                self._redirect(
                    f"/admin/wiki/{quote(card_id)}?error="
                    + quote("Неизвестное действие.")
                )
                return
            # Save card edits.
            try:
                pages = [
                    int(part)
                    for part in re.split(r"[,\s]+", str(fields.get("source_pages", "")).strip())
                    if part
                ]
            except ValueError:
                self._redirect(
                    f"/admin/wiki/{quote(card_id)}?error="
                    + quote("Номера страниц должны быть целыми положительными числами.")
                )
                return
            aliases = [
                part.strip()
                for part in re.split(r"[,\n]", str(fields.get("aliases", "")))
                if part.strip()
            ]
            uris = [
                line.strip()
                for line in str(fields.get("ontology_uris", "")).splitlines()
                if line.strip()
            ]
            examples = [
                line.strip()
                for line in str(fields.get("examples", "")).splitlines()
                if line.strip()
            ]
            uses_relation_rows = (
                str(fields.get("relation_rows_present", "")).strip() == "1"
                or any(
                    re.fullmatch(r"relation_predicate_\d+", str(key))
                    for key in fields
                )
            )
            submitted_relation_rows: list[dict] | None = None
            updates = {
                "title": str(fields.get("title", "")).strip(),
                "type": str(fields.get("type", "")).strip() or wiki.DEFAULT_CARD_TYPE,
                "aliases": aliases,
                "definition": str(fields.get("definition", "")).strip(),
                "source_pages": pages,
                "quote": str(fields.get("quote", "")).strip(),
                "ontology_uris": uris,
                "notes": str(fields.get("notes", "")).strip(),
                "topic": str(fields.get("topic", "")).strip(),
                "examples": examples,
            }
            try:
                if uses_relation_rows:
                    submitted_relation_rows = raw_wiki_relation_rows(fields)
                    parsed_rows = parse_wiki_relation_rows(fields)
                    current = self._find_card(card_id)
                    current_relations = current.get("relations", [])
                    preserved_relations = (
                        [
                            relation
                            for relation in current_relations
                            if isinstance(relation, dict)
                            and relation.get("target_type") != "wiki"
                        ]
                        if isinstance(current_relations, list)
                        else []
                    )
                    relations = preserved_relations + parsed_rows
                    submitted_relation_rows = parsed_rows or [
                        {"predicate": "", "target": ""}
                    ]
                else:
                    relations_text = str(fields.get("relations_json", "")).strip()
                    try:
                        relations = (
                            json.loads(relations_text) if relations_text else []
                        )
                    except json.JSONDecodeError as exc:
                        raise wiki.WikiValidationError(
                            f"relations JSON содержит ошибку: {exc}"
                        ) from exc
                    if not isinstance(relations, list):
                        raise wiki.WikiValidationError(
                            "relations должен быть JSON-массивом."
                        )
                    submitted_relation_rows = wiki_relation_rows(relations)
            except wiki.WikiValidationError as exc:
                self._wiki_edit_page(
                    session,
                    card_id,
                    "",
                    str(exc),
                    form_values=updates,
                    relation_rows=submitted_relation_rows,
                    status=400,
                )
                return
            updates["relations"] = relations
            try:
                card = wiki.update_card(
                    card_id,
                    updates,
                    actor,
                    ontology=self.app.load_ontology(),
                    ontology_path=self.app.config.ontology_path,
                    path=self.app.config.wiki_path,
                    audit_path=self.app.config.wiki_audit_path,
                )
            except wiki.WikiValidationError as exc:
                self._wiki_edit_page(
                    session,
                    card_id,
                    "",
                    str(exc),
                    form_values=updates,
                    relation_rows=submitted_relation_rows,
                    status=400,
                )
                return
            notice = "Изменения сохранены."
            if card.get("status") == "draft":
                notice += " Карточка в статусе draft требует повторной проверки."
            self._redirect(
                f"/admin/wiki/{quote(card_id)}?notice=" + quote(notice)
            )
            return
        if path == "/admin/ontology/save":
            text = str(fields.get("text", ""))
            note = str(fields.get("note", "")).strip()
            try:
                result = ontology_admin.save_ontology_text(
                    text,
                    actor,
                    note=note,
                    path=self.app.config.ontology_path,
                    versions_dir=self.app.config.ontology_versions_dir,
                    audit_path=self.app.config.ontology_audit_path,
                )
            except ontology_admin.OntologyValidationError as exc:
                self._ontology_page(
                    session,
                    {},
                    "",
                    str(exc),
                    text_override=text,
                    status=400,
                )
                return
            self._redirect(
                "/admin/ontology?notice="
                + quote(
                    f"Онтология сохранена (версия {result['version_id']}). "
                    "Проверьте устаревшие wiki-ссылки."
                )
            )
            return
        if path == "/admin/ontology/restore":
            version_id = str(fields.get("version_id", "")).strip()
            note = str(fields.get("note", "")).strip()
            try:
                result = ontology_admin.restore_ontology_version(
                    version_id,
                    actor,
                    note=note,
                    path=self.app.config.ontology_path,
                    versions_dir=self.app.config.ontology_versions_dir,
                    audit_path=self.app.config.ontology_audit_path,
                )
            except ontology_admin.OntologyValidationError as exc:
                self._redirect("/admin/ontology?error=" + quote(str(exc)))
                return
            self._redirect(
                "/admin/ontology?notice="
                + quote(f"Восстановлена версия {version_id}.")
            )
            return
        self._send_html(
            "error.html",
            self._base_context(session, error="Страница не найдена.", status_code=404),
            404,
        )

    def _find_card(self, card_id: str) -> dict:
        card = next(
            (item for item in self.app.load_cards() if item["id"] == card_id), None
        )
        if card is None:
            return {"id": card_id}
        return card


class ChemistryServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, app: WebApp):
        super().__init__(server_address, handler_class)
        self.app = app


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    config: WebConfig | None = None,
) -> ChemistryServer:
    app = WebApp(config)
    return ChemistryServer((host, port), WebRequestHandler, app)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Только loopback по умолчанию")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Не предзагружать E5 и reranker при старте сервера",
    )
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            "Предупреждение: сервер предназначен для локального запуска. "
            "Не публикуйте его в недоверенной сети.",
            file=sys.stderr,
        )
    if not args.no_warmup:
        print("Загрузка локальных моделей поиска (E5 и reranker)…")
        try:
            rag.warmup_models()
        except Exception as exc:  # noqa: BLE001 - server can still start
            print(
                f"Предупреждение: не удалось предзагрузить модели поиска: {exc}",
                file=sys.stderr,
            )
    server = create_server(args.host, args.port)
    print(f"Локальный сайт: http://{args.host}:{args.port}/")
    print("Админ-панель: /admin (создайте пользователя через scripts/auth.py).")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
