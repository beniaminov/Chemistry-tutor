"""Tests for Stage 4 (wiki/ontology) and Stage 5 (local web UI)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import scripts.auth as auth
import scripts.jobs as jobs_module
import scripts.local_rag as rag
import scripts.ontology as ontology_module
import scripts.ontology_admin as ontology_admin
import scripts.web_app as web_app
import scripts.wiki as wiki

ROOT = Path(__file__).resolve().parents[1]
ATOM_URI = "http://example.org/chemistry#Atom"
MOLECULE_URI = "http://example.org/chemistry#Molecule"
ATOM_QUOTE = (
    "Атом — это наименьшая электронейтральная частица вещества, "
    "состоящая из ядра и электронной оболочки."
)
MOLECULE_QUOTE = (
    "Молекулы — это мельчайшие частицы вещества, определяющие его химические свойства."
)
SOURCE_SHA = "a" * 64
INDEX_SIGNATURE = "b" * 64
QUERY_SIGNATURE = "c" * 64
COLLECTION = "chemistry_test_collection"


def make_payloads(source_sha: str = SOURCE_SHA, index_signature: str = INDEX_SIGNATURE):
    return [
        rag.make_payload(
            ATOM_QUOTE,
            133,
            0,
            source_sha,
            QUERY_SIGNATURE,
            index_signature,
            "test-ocr",
            ontology_uris=[ATOM_URI],
        ),
        rag.make_payload(
            MOLECULE_QUOTE,
            33,
            0,
            source_sha,
            QUERY_SIGNATURE,
            index_signature,
            "test-ocr",
            ontology_uris=[MOLECULE_URI],
        ),
    ]


def context_for(ontology_path: Path | None = None) -> dict:
    return wiki.build_provenance_context(
        source_pdf_sha256=SOURCE_SHA,
        ontology_sha256=ontology_module.ontology_sha256(ontology_path),
        collection=COLLECTION,
        index_signature=INDEX_SIGNATURE,
    )


class WikiStage4Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.cards_path = self.dir / "wiki_cards.json"
        self.audit_path = self.dir / "wiki_audit.jsonl"
        wiki.save_wiki_cards([], self.cards_path)
        self.payloads = make_payloads()
        self.ontology = ontology_module.load_ontology()
        self.context = context_for()

    def tearDown(self):
        self.temp.cleanup()

    def test_draft_is_sourced_and_not_matched_until_verified(self):
        card = wiki.generate_draft_card(
            "Молекула",
            self.payloads,
            self.ontology,
            card_id="molecule",
            actor="tester",
            context=self.context,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        self.assertEqual(card["status"], "draft")
        self.assertEqual(card["quote"], MOLECULE_QUOTE)
        self.assertEqual(card["source_pages"], [33])
        self.assertIn(MOLECULE_URI, card["ontology_uris"])
        self.assertEqual(card["provenance"]["source_pdf_sha256"], SOURCE_SHA)
        self.assertEqual(card["ontology_links"][0]["uri"], MOLECULE_URI)
        with patch.object(wiki, "WIKI_PATH", self.cards_path):
            self.assertEqual(
                wiki.match_verified_cards("Что такое молекула?", self.ontology), []
            )
        audit = wiki.read_audit(audit_path=self.audit_path)
        self.assertEqual(audit[-1]["action"], "draft_generated")
        self.assertEqual(audit[-1]["card_id"], "molecule")

    def test_verify_requires_payload_quote_and_records_audit(self):
        wiki.generate_draft_card(
            "Атом",
            self.payloads,
            self.ontology,
            card_id="atom",
            actor="tester",
            context=self.context,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        verified = wiki.verify_card(
            "atom",
            "editor1",
            self.cards_path,
            payloads=self.payloads,
            ontology=self.ontology,
            context=self.context,
            actor="admin1",
            audit_path=self.audit_path,
        )
        self.assertEqual(verified["status"], "verified")
        self.assertEqual(verified["verified_by"], "editor1")
        self.assertEqual(verified["provenance"]["collection"], COLLECTION)
        self.assertTrue(verified["ontology_links"][0]["ontology_sha256"])
        with patch.object(wiki, "WIKI_PATH", self.cards_path):
            matches = wiki.match_verified_cards("Что такое атом?", self.ontology)
            self.assertEqual(matches[0]["id"], "atom")
        self.assertEqual(
            wiki.read_audit(audit_path=self.audit_path)[-1]["action"], "verified"
        )

    def test_verify_rejects_quote_absent_from_active_index(self):
        wiki.generate_draft_card(
            "Атом",
            self.payloads,
            self.ontology,
            card_id="atom",
            actor="tester",
            context=self.context,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        wiki.update_card(
            "atom",
            {"quote": "Такой цитаты нет в учебнике."},
            "tester",
            ontology=self.ontology,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        with self.assertRaises(wiki.WikiValidationError):
            wiki.verify_card(
                "atom",
                "editor1",
                self.cards_path,
                payloads=self.payloads,
                ontology=self.ontology,
                context=self.context,
                audit_path=self.audit_path,
            )
        card = wiki.load_wiki_cards(self.cards_path)[0]
        self.assertEqual(card["status"], "draft")

    def test_edit_verified_card_reverts_to_draft_and_unpublish_audits(self):
        wiki.generate_draft_card(
            "Атом",
            self.payloads,
            self.ontology,
            card_id="atom",
            actor="tester",
            context=self.context,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        wiki.verify_card(
            "atom",
            "editor1",
            self.cards_path,
            payloads=self.payloads,
            ontology=self.ontology,
            context=self.context,
            audit_path=self.audit_path,
        )
        edited = wiki.update_card(
            "atom",
            {"definition": "Атом — это частица."},
            "editor1",
            ontology=self.ontology,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        self.assertEqual(edited["status"], "draft")
        self.assertNotIn("provenance", edited)
        updated_audit = wiki.read_audit(audit_path=self.audit_path)[-1]
        self.assertEqual(updated_audit["action"], "updated")
        self.assertIn("status_reverted_to_draft", updated_audit["details"]["changed_fields"])

        wiki.verify_card(
            "atom",
            "editor1",
            self.cards_path,
            payloads=self.payloads,
            ontology=self.ontology,
            context=self.context,
            audit_path=self.audit_path,
        )
        unpublished = wiki.unpublish_card(
            "atom", "editor1", "нужна сверка", path=self.cards_path, audit_path=self.audit_path
        )
        self.assertEqual(unpublished["status"], "draft")
        self.assertEqual(wiki.read_audit(audit_path=self.audit_path)[-1]["action"], "unpublished")

    def test_stale_detection_and_recheck(self):
        wiki.generate_draft_card(
            "Атом",
            self.payloads,
            self.ontology,
            card_id="atom",
            actor="tester",
            context=self.context,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        wiki.verify_card(
            "atom",
            "editor1",
            self.cards_path,
            payloads=self.payloads,
            ontology=self.ontology,
            context=self.context,
            audit_path=self.audit_path,
        )
        cards = wiki.load_wiki_cards(self.cards_path)
        self.assertEqual(wiki.stale_report(cards, self.payloads, self.ontology, self.context), {})

        changed_context = {
            **self.context,
            "ontology_sha256": "d" * 64,
            "collection": "other_collection",
            "index_signature": "e" * 64,
        }
        report = wiki.stale_report(cards, self.payloads, self.ontology, changed_context)
        self.assertIn("atom", report)
        self.assertTrue(any("ontology changed" in issue for issue in report["atom"]))
        self.assertTrue(any("active Qdrant collection changed" in issue for issue in report["atom"]))

        rechecked = wiki.recheck_card(
            "atom",
            "editor1",
            self.payloads,
            self.ontology,
            changed_context,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        self.assertEqual(rechecked["provenance"]["collection"], "other_collection")
        self.assertEqual(
            wiki.stale_report([rechecked], self.payloads, self.ontology, changed_context), {}
        )
        self.assertEqual(wiki.read_audit(audit_path=self.audit_path)[-1]["action"], "rechecked")

    def test_stale_detects_missing_provenance_and_unknown_relation(self):
        legacy = {
            "id": "legacy",
            "title": "Атом",
            "aliases": ["атом"],
            "definition": ATOM_QUOTE,
            "source_pages": [133],
            "quote": ATOM_QUOTE,
            "ontology_uris": [ATOM_URI],
            "status": "verified",
            "verified_by": "old",
            "verified_at": "2026-01-01",
            "relations": [
                {
                    "predicate": "related",
                    "target": "http://example.org/chemistry#NoSuchConcept",
                    "target_type": "ontology",
                }
            ],
        }
        issues = wiki.stale_issues(legacy, self.payloads, self.ontology, self.context)
        self.assertTrue(any("provenance snapshot missing" in issue for issue in issues))
        self.assertTrue(any("ontology link provenance missing" in issue for issue in issues))
        self.assertTrue(any("relation target URI absent" in issue for issue in issues))

    def test_patched_default_path_does_not_write_real_audit(self):
        with patch.object(wiki, "WIKI_PATH", self.cards_path):
            wiki.generate_draft_card(
                "Молекула",
                self.payloads,
                self.ontology,
                card_id="molecule",
                actor="tester",
                context=self.context,
                path=self.cards_path,
            )
        self.assertTrue((self.dir / "wiki_audit.jsonl").is_file())
        audit = wiki.read_audit(audit_path=self.dir / "wiki_audit.jsonl")
        self.assertEqual(audit[-1]["action"], "draft_generated")

    def test_replace_protection_for_verified_card(self):
        wiki.generate_draft_card(
            "Атом",
            self.payloads,
            self.ontology,
            card_id="atom",
            actor="tester",
            context=self.context,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        wiki.verify_card(
            "atom",
            "editor1",
            self.cards_path,
            payloads=self.payloads,
            ontology=self.ontology,
            context=self.context,
            audit_path=self.audit_path,
        )
        with self.assertRaises(wiki.WikiValidationError):
            wiki.generate_draft_card(
                "Атом",
                self.payloads,
                self.ontology,
                card_id="atom",
                actor="tester",
                context=self.context,
                path=self.cards_path,
                audit_path=self.audit_path,
            )
        replaced = wiki.generate_draft_card(
            "Атом",
            self.payloads,
            self.ontology,
            card_id="atom",
            actor="tester",
            context=self.context,
            path=self.cards_path,
            audit_path=self.audit_path,
            replace=True,
        )
        self.assertEqual(replaced["status"], "draft")

    def test_card_types_validation_legacy_and_rag_filtering(self):
        legacy = {
            "id": "legacy-atom",
            "title": "Атом",
            "aliases": ["атом"],
            "definition": ATOM_QUOTE,
            "source_pages": [133],
            "quote": ATOM_QUOTE,
            "ontology_uris": [ATOM_URI],
            "status": "verified",
            "verified_by": "old",
            "verified_at": "2026-01-01",
        }
        question = {**legacy, "id": "question-atom", "type": "вопрос"}
        answer = {**legacy, "id": "answer-atom", "type": "ответ"}
        invalid = {**legacy, "id": "bad-type", "type": "реферат"}

        self.assertEqual(wiki.card_type(legacy), "понятие")
        self.assertEqual(wiki.card_type(question), "вопрос")
        self.assertEqual(wiki.card_type(answer), "ответ")
        self.assertEqual(
            wiki.validate_card(invalid, self.ontology),
            ["bad-type: unsupported type 'реферат'"],
        )
        for card in (legacy, question, answer):
            self.assertEqual(wiki.validate_card(card, self.ontology), [])

        wiki.save_wiki_cards([legacy, question, answer], self.cards_path)
        with patch.object(wiki, "WIKI_PATH", self.cards_path):
            matches = wiki.match_verified_cards("Что такое атом?", self.ontology)
            self.assertEqual([card["id"] for card in matches], ["legacy-atom"])

        edited = wiki.update_card(
            "legacy-atom",
            {"type": "понятие"},
            "tester",
            ontology=self.ontology,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        self.assertNotIn("type", edited)
        self.assertEqual(edited["status"], "verified")

        changed = wiki.update_card(
            "legacy-atom",
            {"type": "вопрос"},
            "tester",
            ontology=self.ontology,
            path=self.cards_path,
            audit_path=self.audit_path,
        )
        self.assertEqual(changed["type"], "вопрос")
        self.assertEqual(changed["status"], "draft")


class OntologyAdminTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.ttl_path = self.dir / "химия2.ttl"
        shutil.copyfile(ontology_module.ONTOLOGY_PATH, self.ttl_path)
        self.versions = self.dir / "versions"
        self.audit_path = self.dir / "ontology_audit.jsonl"
        self.original_text = self.ttl_path.read_text(encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_save_validates_versions_and_restores(self):
        snapshot = ontology_admin.snapshot_current(
            "tester",
            path=self.ttl_path,
            versions_dir=self.versions,
            audit_path=self.audit_path,
        )
        self.assertTrue(snapshot["version_id"])
        modified = self.original_text.replace(
            'rdfs:label "Атом"@ru ;', 'rdfs:label "Атом (тест)"@ru ;', 1
        )
        self.assertNotEqual(modified, self.original_text)
        result = ontology_admin.save_ontology_text(
            modified,
            "admin1",
            note="test edit",
            path=self.ttl_path,
            versions_dir=self.versions,
            audit_path=self.audit_path,
        )
        self.assertTrue(result["changed"])
        self.assertIn("Атом (тест)", self.ttl_path.read_text(encoding="utf-8"))
        history = ontology_admin.read_versions(self.versions)
        self.assertGreaterEqual(len(history), 2)
        self.assertEqual(ontology_admin.read_audit(audit_path=self.audit_path)[-1]["action"], "updated")

        ontology_module.clear_cache()
        index = ontology_module.load_ontology(self.ttl_path)
        self.assertIn(ATOM_URI, index.by_uri)

        restored = ontology_admin.restore_ontology_version(
            snapshot["version_id"],
            "admin1",
            path=self.ttl_path,
            versions_dir=self.versions,
            audit_path=self.audit_path,
        )
        self.assertEqual(restored["after_sha256"], snapshot["sha256"])
        self.assertEqual(self.ttl_path.read_text(encoding="utf-8"), self.original_text)
        self.assertEqual(ontology_admin.read_audit(audit_path=self.audit_path)[-1]["action"], "restored")

    def test_invalid_turtle_is_rejected_without_changing_file(self):
        before = self.ttl_path.read_text(encoding="utf-8")
        with self.assertRaises(ontology_admin.OntologyValidationError):
            ontology_admin.save_ontology_text(
                "this is not turtle",
                "admin1",
                path=self.ttl_path,
                versions_dir=self.versions,
                audit_path=self.audit_path,
            )
        self.assertEqual(self.ttl_path.read_text(encoding="utf-8"), before)
        self.assertFalse(ontology_admin.read_versions(self.versions))

    def test_entry_details_exposes_rdf_relations(self):
        details = ontology_module.entry_details(ATOM_URI, self.ttl_path)
        self.assertIsNotNone(details)
        self.assertEqual(details["uri"], ATOM_URI)
        self.assertTrue(details["relations"])
        self.assertTrue(any(rel["direction"] in {"in", "out"} for rel in details["relations"]))
        self.assertEqual(details["textbook_page"], 133)
        self.assertEqual(details["zommer_page"], 28)
        self.assertTrue(details["textbook_quote"])
        self.assertTrue(details["zommer_quote"])
        self.assertFalse(details["is_rule"])

    def test_inference_rules_reference_books(self):
        ontology_module.clear_cache()
        index = ontology_module.load_ontology(self.ttl_path)
        metadata = ontology_module.ontology_metadata(self.ttl_path)
        self.assertEqual(metadata["rule_count"], 5)
        self.assertEqual(metadata["problems"], [])
        self.assertEqual(len(index.rules), 5)
        for rule in index.rules:
            entry = index.by_uri[rule.uri]
            self.assertTrue(entry.is_rule)
            self.assertTrue(
                (entry.textbook_page and entry.textbook_quote)
                or (entry.zommer_page and entry.zommer_quote)
            )
            self.assertTrue(entry.textbook_page and entry.textbook_quote)
            self.assertTrue(entry.zommer_page and entry.zommer_quote)
            self.assertTrue(rule.rule_premise)
            self.assertTrue(rule.rule_conclusion)
            details = ontology_module.entry_details(rule.uri, self.ttl_path)
            self.assertTrue(details["is_rule"])
            self.assertEqual(details["textbook_page"], entry.textbook_page)
            self.assertEqual(details["zommer_page"], entry.zommer_page)
            self.assertTrue(details["rule_uses_property"])
            self.assertTrue(details["rule_yields_class"])

    def test_inference_rule_accepts_single_book_evidence(self):
        text = self.original_text
        start = text.index(":RuleOxidationStateSum rdf:type")
        end = text.index("\n\n", start)
        block = text[start:end]

        def without_annotations(*markers: str) -> str:
            lines = [
                line
                for line in block.splitlines()
                if not any(marker in line for marker in markers)
            ]
            self.assertLess(len(lines), len(block.splitlines()))
            lines[-1] = re.sub(r";\s*$", " .", lines[-1])
            return text[:start] + "\n".join(lines) + text[end:]

        self.ttl_path.write_text(
            without_annotations(":textbookPage", ":textbookQuote"),
            encoding="utf-8",
        )
        ontology_module.clear_cache()
        self.assertEqual(
            ontology_module.validate_ontology_file(self.ttl_path), []
        )
        details = ontology_module.entry_details(
            "http://example.org/chemistry#RuleOxidationStateSum",
            self.ttl_path,
        )
        self.assertEqual(details["zommer_page"], 60)
        self.assertTrue(details["zommer_quote"])
        self.assertIsNone(details["textbook_page"])
        self.assertEqual(details["textbook_quote"], "")

        self.ttl_path.write_text(
            without_annotations(
                ":textbookPage",
                ":textbookQuote",
                ":zommerPage",
                ":zommerQuote",
            ),
            encoding="utf-8",
        )
        ontology_module.clear_cache()
        problems = ontology_module.validate_ontology_file(self.ttl_path)
        self.assertTrue(
            any(
                "no textbook or Zommer page/quote evidence" in problem
                for problem in problems
            )
        )


class AuthTests(unittest.TestCase):
    def test_password_hash_and_rbac(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            users_path = Path(temp_dir) / "users.json"
            user = auth.create_user(
                "admin1", "password123", "admin", path=users_path
            )
            self.assertEqual(user["role"], "admin")
            stored = json.loads(users_path.read_text(encoding="utf-8"))
            self.assertNotIn("password123", json.dumps(stored))
            self.assertIsNotNone(auth.authenticate("admin1", "password123", users_path))
            self.assertIsNone(auth.authenticate("admin1", "wrongpass", users_path))
            self.assertTrue(auth.has_role(user, "editor"))
            self.assertTrue(auth.has_role(user, "admin"))
            student = auth.create_user("student1", "password123", "student", path=users_path)
            self.assertTrue(auth.has_role(student, "student"))
            self.assertFalse(auth.has_role(student, "editor"))
            self.assertFalse(auth.has_role(student, "admin"))
            auth.set_password("student1", "newpassword", users_path)
            self.assertIsNotNone(auth.authenticate("student1", "newpassword", users_path))
            auth.delete_user("student1", users_path)
            self.assertIsNone(auth.authenticate("student1", "newpassword", users_path))

    def test_read_password_falls_back_to_visible_input(self):
        with patch.object(auth.sys.stdin, "isatty", return_value=False), patch(
            "builtins.input", return_value="secret123"
        ) as fake_input:
            self.assertEqual(auth.read_password("Пароль: "), "secret123")
            fake_input.assert_called_once()

        with patch.object(auth.sys.stdin, "isatty", return_value=True), patch.object(
            auth.getpass, "getpass", side_effect=OSError("no console")
        ), patch("builtins.input", return_value="secret123"):
            self.assertEqual(auth.read_password("Пароль: "), "secret123")

        with patch("builtins.input", return_value="secret123"):
            self.assertEqual(
                auth.read_password("Пароль: ", visible=True), "secret123"
            )

    def test_auth_cli_accepts_password_flag(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            users_path = Path(temp_dir) / "users.json"
            with patch.object(auth, "USERS_PATH", users_path), patch.object(
                sys,
                "argv",
                [
                    "auth.py",
                    "add-user",
                    "admin",
                    "--role",
                    "admin",
                    "--password",
                    "password123",
                ],
            ):
                auth.main()
            self.assertIsNotNone(
                auth.authenticate("admin", "password123", users_path)
            )

    def test_signed_sessions_reject_tampering(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = auth.SessionManager(Path(temp_dir) / "secret.key")
            user = {"username": "admin1", "display_name": "Админ", "role": "admin"}
            token = manager.create_session(user)
            session = manager.read_session(token)
            self.assertEqual(session["u"], "admin1")
            self.assertTrue(manager.is_authenticated(session))
            self.assertEqual(manager.session_user(session)["role"], "admin")
            self.assertIsNone(manager.read_session(token + "x"))
            self.assertIsNone(manager.read_session("not-a-token"))


class JobManagerTests(unittest.TestCase):
    def test_job_runs_and_captures_output_and_errors(self):
        manager = jobs_module.JobManager()
        job = manager.start("ok", lambda log: (log("line1"), {"ok": True})[1])
        deadline = time.time() + 5
        while time.time() < deadline:
            current = manager.get(job["id"])
            if current["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.02)
        current = manager.get(job["id"])
        self.assertEqual(current["status"], "succeeded")
        self.assertEqual(current["result"], {"ok": True})
        self.assertIn("line1", current["output"])

        failed = manager.start("bad", lambda log: (_ for _ in ()).throw(RuntimeError("boom")))
        deadline = time.time() + 5
        while time.time() < deadline:
            current = manager.get(failed["id"])
            if current["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.02)
        current = manager.get(failed["id"])
        self.assertEqual(current["status"], "failed")
        self.assertIn("boom", current["error"])


def csrf_from(html: str) -> str:
    match = re.search(r'name="csrf_token" value="([^"]+)"', html)
    if match:
        return match.group(1)
    match = re.search(r'data-csrf="([^"]+)"', html)
    if not match:
        raise AssertionError("CSRF token not found in HTML")
    return match.group(1)


class WebStage5Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.ttl_path = self.dir / "химия2.ttl"
        shutil.copyfile(ontology_module.ONTOLOGY_PATH, self.ttl_path)
        self.source_pdf = self.dir / rag.SOURCE_PDF.name
        self.source_pdf.write_bytes(b"%PDF-1.4\n% test source\n")
        self.source_sha = hashlib.sha256(self.source_pdf.read_bytes()).hexdigest()
        self.payloads = make_payloads(self.source_sha)
        self.manifest_path = self.dir / "active_collection.json"
        self.manifest_path.write_text(
            json.dumps(
                {
                    "collection": COLLECTION,
                    "index_signature": INDEX_SIGNATURE,
                    "query_signature": QUERY_SIGNATURE,
                    "source_sha256": self.source_sha,
                    "updated_at": "2026-12-22T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        self.cards_path = self.dir / "wiki_cards.json"
        wiki.save_wiki_cards([], self.cards_path)
        self.config = web_app.WebConfig(
            root=self.dir,
            templates_dir=ROOT / "templates",
            static_dir=ROOT / "static",
            users_path=self.dir / "users.json",
            secret_path=self.dir / "web_secret.key",
            wiki_path=self.cards_path,
            wiki_audit_path=self.dir / "wiki_audit.jsonl",
            ontology_path=self.ttl_path,
            ontology_versions_dir=self.dir / "ontology_versions",
            ontology_audit_path=self.dir / "ontology_audit.jsonl",
            admin_audit_path=self.dir / "admin_audit.jsonl",
            error_log_path=self.dir / "error_log.jsonl",
            external_llm_path=self.dir / "external_llm.json",
            qdrant_path=self.dir / "qdrant",
            active_collection_file=self.manifest_path,
            source_pdf=self.source_pdf,
            answer_fn=lambda question: {
                "status": "answered",
                "definition": "Ответ на вопрос.",
                "answer": f"Ответ: {question}",
                "explanation": "",
                "pages": [133],
                "quotes": [{"text": ATOM_QUOTE, "page": 133}],
                "sources": [{"text": ATOM_QUOTE, "page": 133}],
                "ontology_uris": [ATOM_URI],
                "formatted": "Ответ.",
                "elapsed_seconds": 0.1,
            },
            reindex_command=[
                sys.executable,
                "-c",
                "import time; print('reindex start'); time.sleep(0.05); print('reindex done')",
            ],
            payloads_fn=lambda: list(self.payloads),
        )
        auth.create_user("admin1", "adminpass123", "admin", path=self.config.users_path)
        auth.create_user("editor1", "editorpass123", "editor", path=self.config.users_path)
        auth.create_user("student1", "studentpass123", "student", path=self.config.users_path)
        self.server = web_app.create_server("127.0.0.1", 0, self.config)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, follow_redirects=False, timeout=10)

    def login(self, client: httpx.Client, username: str, password: str) -> str:
        response = client.get("/login")
        self.assertEqual(response.status_code, 200)
        csrf = csrf_from(response.text)
        response = client.post(
            "/login",
            data={"csrf_token": csrf, "username": username, "password": password},
        )
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/admin")
        # A successful login issues a fresh session with a new CSRF token.
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        return csrf_from(response.text)

    def test_chat_healthz_static_and_csrf(self):
        with self.client() as client:
            response = client.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Вопрос по химии", response.text)
            self.assertIn("Content-Security-Policy", response.headers)
            csrf = csrf_from(response.text)
            response = client.get("/static/app.js")
            self.assertEqual(response.status_code, 200)
            response = client.get("/healthz")
            self.assertEqual(response.json(), {"status": "ok"})

            response = client.post("/api/ask", json={"question": "Что такое атом?"})
            self.assertEqual(response.status_code, 403)
            response = client.post(
                "/api/ask",
                json={"question": "Что такое атом?"},
                headers={"X-CSRF-Token": csrf},
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["status"], "answered")
            self.assertIn("Что такое атом?", data["answer"])
            self.assertEqual(data["pages"], [133])

            response = client.post(
                "/api/ask",
                json={"question": ""},
                headers={"X-CSRF-Token": csrf},
            )
            self.assertEqual(response.status_code, 400)

    def test_login_logout_and_rbac(self):
        with self.client() as client:
            response = client.get("/admin")
            self.assertEqual(response.status_code, 403)

            csrf = self.login(client, "editor1", "editorpass123")
            response = client.get("/admin")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Панель администратора", response.text)
            response = client.get("/admin/materials")
            self.assertEqual(response.status_code, 403)
            response = client.get("/admin/ontology")
            self.assertEqual(response.status_code, 403)
            response = client.get("/admin/wiki")
            self.assertEqual(response.status_code, 200)

            response = client.post("/logout", data={"csrf_token": csrf})
            self.assertEqual(response.status_code, 303)
            response = client.get("/admin")
            self.assertEqual(response.status_code, 403)

            response = client.get("/login")
            csrf = csrf_from(response.text)
            response = client.post(
                "/login",
                data={"csrf_token": csrf, "username": "editor1", "password": "wrong"},
            )
            self.assertEqual(response.status_code, 401)

        with self.client() as client:
            self.login(client, "student1", "studentpass123")
            response = client.get("/admin")
            self.assertEqual(response.status_code, 403)

    def test_materials_upload_and_background_reindex(self):
        with self.client() as client:
            csrf = self.login(client, "admin1", "adminpass123")
            response = client.get("/admin/materials")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Материалы и индексация", response.text)

            response = client.post(
                "/admin/materials/upload",
                data={"csrf_token": csrf},
                files={"file": ("other.pdf", b"%PDF-1.4\nother", "application/pdf")},
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("error=", response.headers["location"])
            self.assertEqual(self.source_pdf.read_bytes(), b"%PDF-1.4\n% test source\n")

            new_bytes = b"%PDF-1.4\n% updated source\n"
            response = client.post(
                "/admin/materials/upload",
                data={"csrf_token": csrf},
                files={
                    "file": (
                        self.source_pdf.name,
                        new_bytes,
                        "application/pdf",
                    )
                },
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("notice=", response.headers["location"])
            self.assertEqual(self.source_pdf.read_bytes(), new_bytes)
            backups = list((self.dir / ".local-data" / "backups").glob("*.pdf"))
            self.assertEqual(len(backups), 1)

            response = client.post("/admin/materials/reindex", data={"csrf_token": csrf})
            self.assertEqual(response.status_code, 303)
            location = response.headers["location"]
            match = re.search(r"job=([a-f0-9]+)", location)
            self.assertIsNotNone(match)
            job_id = match.group(1)
            job = None
            deadline = time.time() + 10
            while time.time() < deadline:
                response = client.get(f"/admin/jobs/{job_id}")
                self.assertEqual(response.status_code, 200)
                job = response.json()
                if job["status"] in {"succeeded", "failed"}:
                    break
                time.sleep(0.05)
            self.assertIsNotNone(job)
            self.assertEqual(job["status"], "succeeded")
            self.assertIn("reindex done", "\n".join(job["output"]))
            audit_lines = self.config.admin_audit_path.read_text(
                encoding="utf-8"
            ).splitlines()
            audit = [json.loads(line) for line in audit_lines]
            self.assertTrue(any(item["action"] == "reindex_started" for item in audit))

    def test_wiki_save_unchanged_verified_card_stays_verified(self):
        ontology = ontology_module.load_ontology(self.ttl_path)
        draft = wiki.generate_draft_card(
            "Атом",
            self.payloads,
            ontology,
            card_id="atom",
            actor="editor1",
            ontology_path=self.ttl_path,
            path=self.cards_path,
            audit_path=self.config.wiki_audit_path,
        )
        for field in ("topic", "examples", "relations"):
            if not draft.get(field):
                draft.pop(field, None)
        wiki.save_wiki_cards([draft], self.cards_path)
        verified = wiki.verify_card(
            "atom",
            "editor1",
            self.cards_path,
            payloads=self.payloads,
            ontology=ontology,
            ontology_path=self.ttl_path,
            context=context_for(self.ttl_path),
            actor="editor1",
            audit_path=self.config.wiki_audit_path,
        )
        before = json.loads(json.dumps(verified))
        with self.client() as client:
            csrf = self.login(client, "editor1", "editorpass123")
            form = {
                "csrf_token": csrf,
                "title": draft["title"],
                "topic": "",
                "aliases": "\n".join(draft.get("aliases", [])),
                "definition": draft["definition"],
                "quote": draft["quote"],
                "source_pages": ", ".join(
                    str(page) for page in draft["source_pages"]
                ),
                "ontology_uris": "\n".join(draft.get("ontology_uris", [])),
                "examples": "",
                "relations_json": json.dumps(
                    draft.get("relations", []), ensure_ascii=False
                ),
                "notes": draft.get("notes", ""),
            }
            response = client.post("/admin/wiki/atom", data=form)
            self.assertEqual(response.status_code, 303)
            card = wiki.load_wiki_cards(self.cards_path)[0]
            self.assertEqual(card["status"], "verified")
            self.assertEqual(card["provenance"], before["provenance"])
            self.assertEqual(card["ontology_links"], before["ontology_links"])
            self.assertNotIn("topic", card)
            self.assertNotIn("examples", card)
            self.assertNotIn("relations", card)

            response = client.post(
                "/admin/wiki/atom", data={**form, "notes": "Только заметка"}
            )
            self.assertEqual(response.status_code, 303)
            card = wiki.load_wiki_cards(self.cards_path)[0]
            self.assertEqual(card["status"], "verified")
            self.assertEqual(card["notes"], "Только заметка")
            self.assertEqual(card["ontology_links"], before["ontology_links"])

    def test_wiki_workflow_draft_edit_verify_unpublish_recheck(self):
        with self.client() as client:
            csrf = self.login(client, "editor1", "editorpass123")
            response = client.post(
                "/admin/wiki/draft",
                data={"csrf_token": csrf, "term": "Молекула", "card_id": "molecule"},
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("/admin/wiki/molecule", response.headers["location"])
            response = client.get("/admin/wiki/molecule")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Черновик", response.text)
            self.assertIn(MOLECULE_QUOTE, response.text)

            response = client.post(
                "/admin/wiki/molecule",
                data={
                    "csrf_token": csrf,
                    "title": "Молекула",
                    "topic": "АТМ",
                    "aliases": "молекула, молекулы",
                    "definition": "Молекулы — это частицы вещества.",
                    "quote": MOLECULE_QUOTE,
                    "source_pages": "33",
                    "ontology_uris": MOLECULE_URI,
                    "examples": "",
                    "relations_json": "[]",
                    "notes": "проверено в тесте",
                },
            )
            self.assertEqual(response.status_code, 303)
            response = client.post(
                "/admin/wiki/molecule/verify", data={"csrf_token": csrf}
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("notice=", response.headers["location"])
            card = wiki.load_wiki_cards(self.cards_path)[0]
            self.assertEqual(card["status"], "verified")
            self.assertEqual(card["verified_by"], "editor1")
            self.assertIn("provenance", card)

            response = client.post(
                "/admin/wiki/molecule",
                data={
                    "csrf_token": csrf,
                    "title": "Молекула",
                    "topic": "",
                    "aliases": "молекула",
                    "definition": "Изменённое определение.",
                    "quote": MOLECULE_QUOTE,
                    "source_pages": "33",
                    "ontology_uris": MOLECULE_URI,
                    "examples": "",
                    "relations_json": "[]",
                    "notes": "",
                },
            )
            self.assertEqual(response.status_code, 303)
            card = wiki.load_wiki_cards(self.cards_path)[0]
            self.assertEqual(card["status"], "draft")

            response = client.post(
                "/admin/wiki/molecule/verify", data={"csrf_token": csrf}
            )
            self.assertEqual(response.status_code, 303)
            response = client.post(
                "/admin/wiki/molecule/recheck", data={"csrf_token": csrf}
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("notice=", response.headers["location"])
            response = client.post(
                "/admin/wiki/molecule/unpublish",
                data={"csrf_token": csrf, "reason": "тест"},
            )
            self.assertEqual(response.status_code, 303)
            card = wiki.load_wiki_cards(self.cards_path)[0]
            self.assertEqual(card["status"], "draft")

            response = client.get("/admin/wiki")
            self.assertEqual(response.status_code, 200)
            self.assertIn("molecule", response.text)
            response = client.get("/admin/audit")
            self.assertEqual(response.status_code, 200)
            self.assertIn("wiki", response.text)

    def test_wiki_list_search_filters_cards(self):
        with self.client() as client:
            csrf = self.login(client, "editor1", "editorpass123")
            for term, card_id in (("Атом", "atom"), ("Молекула", "molecule")):
                response = client.post(
                    "/admin/wiki/draft",
                    data={"csrf_token": csrf, "term": term, "card_id": card_id},
                )
                self.assertEqual(response.status_code, 303)

            response = client.get("/admin/wiki")
            self.assertEqual(response.status_code, 200)
            self.assertIn('name="q"', response.text)
            self.assertIn("/admin/wiki/atom", response.text)
            self.assertIn("/admin/wiki/molecule", response.text)

            response = client.get("/admin/wiki", params={"q": "молекула"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("Найдено: 1 из 2.", response.text)
            self.assertIn("/admin/wiki/molecule", response.text)
            self.assertNotIn("/admin/wiki/atom", response.text)
            self.assertIn('value="молекула"', response.text)

            response = client.get("/admin/wiki", params={"q": "мельчайшие"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("/admin/wiki/molecule", response.text)
            self.assertNotIn("/admin/wiki/atom", response.text)

            response = client.get("/admin/wiki", params={"q": "квантовая"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("карточек не найдено", response.text)

    def test_existing_wiki_cards_have_working_page_links(self):
        import pymupdf

        shutil.copyfile(ROOT / "data" / "wiki_cards.json", self.cards_path)
        cards = json.loads(self.cards_path.read_text(encoding="utf-8"))["cards"]
        max_page = max(
            page for card in cards for page in card.get("source_pages", [])
        )
        viewer_pdf = self.dir / "wiki-pages.pdf"
        doc = pymupdf.open()
        for _ in range(max_page):
            doc.new_page()
        doc.save(str(viewer_pdf))
        doc.close()
        original_pdf = self.config.source_pdf
        self.config.source_pdf = viewer_pdf
        try:
            with self.client() as client:
                self.login(client, "editor1", "editorpass123")
                response = client.get("/admin/wiki")
                self.assertEqual(response.status_code, 200)
                for card in cards:
                    for page in card["source_pages"]:
                        self.assertIn(f'href="/textbook/page/{page}"', response.text)
                        self.assertIn(f">{page}</a>", response.text)
                for card in cards:
                    response = client.get(f"/admin/wiki/{card['id']}")
                    self.assertEqual(response.status_code, 200)
                    for page in card["source_pages"]:
                        self.assertIn(f'href="/textbook/page/{page}"', response.text)
                        self.assertIn(f">{page}</a>", response.text)
                for page in sorted(
                    {
                        page
                        for card in cards
                        for page in card.get("source_pages", [])
                    }
                ):
                    response = client.get(f"/textbook/page/{page}")
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(f"Страница {page}", response.text)
        finally:
            self.config.source_pdf = original_pdf

    def test_new_wiki_card_has_working_page_links(self):
        import pymupdf

        viewer_pdf = self.dir / "new-card-pages.pdf"
        doc = pymupdf.open()
        for _ in range(35):
            doc.new_page()
        doc.save(str(viewer_pdf))
        doc.close()
        original_pdf = self.config.source_pdf
        self.config.source_pdf = viewer_pdf
        try:
            with self.client() as client:
                csrf = self.login(client, "editor1", "editorpass123")
                response = client.post(
                    "/admin/wiki/draft",
                    data={
                        "csrf_token": csrf,
                        "term": "Молекула",
                        "card_id": "molecule",
                    },
                )
                self.assertEqual(response.status_code, 303)
                response = client.get("/admin/wiki/molecule")
                self.assertEqual(response.status_code, 200)
                self.assertIn('href="/textbook/page/33"', response.text)
                self.assertIn(">33</a>", response.text)
                response = client.get("/admin/wiki")
                self.assertEqual(response.status_code, 200)
                self.assertIn('href="/textbook/page/33"', response.text)
                self.assertIn(">33</a>", response.text)
                response = client.get("/textbook/page/33")
                self.assertEqual(response.status_code, 200)
                self.assertIn("Страница 33", response.text)
        finally:
            self.config.source_pdf = original_pdf

    def test_ontology_linked_wiki_card_has_working_page_links(self):
        with self.client() as client:
            csrf = self.login(client, "admin1", "adminpass123")
            response = client.post(
                "/admin/wiki/draft",
                data={"csrf_token": csrf, "term": "Атом", "card_id": "atom"},
            )
            self.assertEqual(response.status_code, 303)
            response = client.get(
                "/admin/ontology", params={"uri": ATOM_URI}
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("/admin/wiki/atom", response.text)
            self.assertIn('href="/textbook/page/133"', response.text)
            self.assertIn(">133</a>", response.text)

    def test_wiki_edit_relation_rows_by_title_and_replenish_names(self):
        with self.client() as client:
            csrf = self.login(client, "editor1", "editorpass123")
            for term, card_id in (("Атом", "atom"), ("Молекула", "molecule")):
                response = client.post(
                    "/admin/wiki/draft",
                    data={"csrf_token": csrf, "term": term, "card_id": card_id},
                )
                self.assertEqual(response.status_code, 303)

            response = client.get("/admin/wiki/atom")
            self.assertEqual(response.status_code, 200)
            self.assertIn("data-add-relation", response.text)
            self.assertIn("relation-row-template", response.text)
            self.assertIn('name="relation_target_0"', response.text)
            self.assertIn('<option value="molecule"', response.text)
            self.assertIn(">Молекула</option>", response.text)

            form = {
                "csrf_token": csrf,
                "title": "Атом",
                "topic": "",
                "aliases": "атом",
                "definition": (
                    "Атом — это наименьшая электронейтральная частица "
                    "вещества, состоящая из ядра и электронной оболочки."
                ),
                "quote": ATOM_QUOTE,
                "source_pages": "133",
                "ontology_uris": ATOM_URI,
                "examples": "",
                "notes": "",
                "relation_rows_present": "1",
                "relation_predicate_0": "Связано с",
                "relation_target_0": "molecule",
                "relation_predicate_1": "",
                "relation_target_1": "",
            }
            response = client.post("/admin/wiki/atom", data=form)
            self.assertEqual(response.status_code, 303)
            atom = next(
                card
                for card in wiki.load_wiki_cards(self.cards_path)
                if card["id"] == "atom"
            )
            self.assertEqual(
                atom["relations"],
                [
                    {
                        "predicate": "Связано с",
                        "target": "molecule",
                        "target_type": "wiki",
                    }
                ],
            )
            response = client.get("/admin/wiki/atom")
            self.assertEqual(response.status_code, 200)
            self.assertIn('<option value="Связано с"></option>', response.text)
            self.assertIn('value="Связано с"', response.text)
            self.assertIn('value="molecule" selected', response.text)
            self.assertIn('data-ontology-uri-links', response.text)
            self.assertIn('href="/ontology?uri=', response.text)
            self.assertIn(">http://example.org/chemistry#Atom</a>", response.text)
            self.assertIn(
                '<a class="relation-target-link" data-relation-target-link '
                'href="/admin/wiki/molecule">Молекула</a>',
                response.text,
            )

            response = client.post(
                "/admin/wiki/atom/verify", data={"csrf_token": csrf}
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("notice=", response.headers["location"])
            atom = next(
                card
                for card in wiki.load_wiki_cards(self.cards_path)
                if card["id"] == "atom"
            )
            self.assertEqual(atom["status"], "verified")
            self.assertEqual(
                atom["relations"],
                [
                    {
                        "predicate": "Связано с",
                        "target": "molecule",
                        "target_type": "wiki",
                    }
                ],
            )

            response = client.post(
                "/admin/wiki/atom/recheck", data={"csrf_token": csrf}
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("notice=", response.headers["location"])

            response = client.post(
                "/admin/wiki/atom",
                data={
                    **form,
                    "relation_predicate_0": "Новая связь",
                    "relation_target_0": "",
                },
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn("укажите имя связи", response.text)
            self.assertIn('value="Новая связь"', response.text)

    def test_wiki_card_type_form_list_and_question_answer_links(self):
        with self.client() as client:
            csrf = self.login(client, "editor1", "editorpass123")
            for term, card_id in (("Атом", "atom"), ("Молекула", "molecule")):
                response = client.post(
                    "/admin/wiki/draft",
                    data={"csrf_token": csrf, "term": term, "card_id": card_id},
                )
                self.assertEqual(response.status_code, 303)

            response = client.get("/admin/wiki/atom")
            self.assertEqual(response.status_code, 200)
            self.assertIn('name="type"', response.text)
            for option in ("понятие", "вопрос", "ответ"):
                self.assertIn(f'<option value="{option}"', response.text)
            response = client.get("/admin/wiki")
            self.assertEqual(response.status_code, 200)
            self.assertIn("<th>Тип</th>", response.text)
            self.assertIn(">понятие</span>", response.text)

            def form_for(card_id: str, **overrides: str) -> dict:
                card = next(
                    item
                    for item in wiki.load_wiki_cards(self.cards_path)
                    if item["id"] == card_id
                )
                form = {
                    "csrf_token": csrf,
                    "title": card["title"],
                    "type": card.get("type", "понятие"),
                    "topic": card.get("topic", ""),
                    "aliases": "\n".join(card.get("aliases", [])),
                    "definition": card["definition"],
                    "quote": card["quote"],
                    "source_pages": ", ".join(
                        str(page) for page in card["source_pages"]
                    ),
                    "ontology_uris": "\n".join(card.get("ontology_uris", [])),
                    "examples": "",
                    "notes": card.get("notes", ""),
                    "relation_rows_present": "1",
                    "relation_predicate_0": "",
                    "relation_target_0": "",
                }
                form.update(overrides)
                return form

            response = client.post(
                "/admin/wiki/atom",
                data=form_for(
                    "atom",
                    type="вопрос",
                    relation_predicate_0="ответ",
                    relation_target_0="molecule",
                ),
            )
            self.assertEqual(response.status_code, 303)
            response = client.post(
                "/admin/wiki/molecule",
                data=form_for(
                    "molecule",
                    type="ответ",
                    relation_predicate_0="вопрос",
                    relation_target_0="atom",
                ),
            )
            self.assertEqual(response.status_code, 303)
            for card_id in ("atom", "molecule"):
                response = client.post(
                    f"/admin/wiki/{card_id}/verify", data={"csrf_token": csrf}
                )
                self.assertEqual(response.status_code, 303)
                self.assertIn("notice=", response.headers["location"])

            cards = {
                card["id"]: card for card in wiki.load_wiki_cards(self.cards_path)
            }
            self.assertEqual(cards["atom"]["type"], "вопрос")
            self.assertEqual(cards["molecule"]["type"], "ответ")
            self.assertEqual(
                cards["atom"]["relations"],
                [
                    {
                        "predicate": "ответ",
                        "target": "molecule",
                        "target_type": "wiki",
                    }
                ],
            )
            self.assertEqual(
                cards["molecule"]["relations"],
                [
                    {
                        "predicate": "вопрос",
                        "target": "atom",
                        "target_type": "wiki",
                    }
                ],
            )
            self.assertEqual(cards["atom"]["status"], "verified")
            self.assertEqual(cards["molecule"]["status"], "verified")
            relation_names = wiki.load_relation_names(self.cards_path)
            self.assertIn("ответ", relation_names)
            self.assertIn("вопрос", relation_names)

            response = client.get("/admin/wiki")
            self.assertEqual(response.status_code, 200)
            self.assertIn(">вопрос</span>", response.text)
            self.assertIn(">ответ</span>", response.text)
            response = client.get("/admin/wiki/atom")
            self.assertEqual(response.status_code, 200)
            self.assertIn('<option value="вопрос" selected>', response.text)

    def test_ontology_page_save_and_restore(self):
        with self.client() as client:
            csrf = self.login(client, "admin1", "adminpass123")
            response = client.get(f"/admin/ontology?uri={ATOM_URI}")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Онтология", response.text)
            self.assertIn("Атом", response.text)
            response = client.get("/admin/ontology")
            self.assertEqual(response.status_code, 200)

            original = self.ttl_path.read_text(encoding="utf-8")
            response = client.post(
                "/admin/ontology/save",
                data={"csrf_token": csrf, "text": "not turtle", "note": "bad"},
            )
            self.assertEqual(response.status_code, 400)
            self.assertEqual(self.ttl_path.read_text(encoding="utf-8"), original)

            modified = original.replace(
                'rdfs:label "Атом"@ru ;', 'rdfs:label "Атом веб"@ru ;', 1
            )
            response = client.post(
                "/admin/ontology/save",
                data={"csrf_token": csrf, "text": modified, "note": "web edit"},
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("notice=", response.headers["location"])
            self.assertIn("Атом веб", self.ttl_path.read_text(encoding="utf-8"))
            versions = ontology_admin.read_versions(self.config.ontology_versions_dir)
            self.assertGreaterEqual(len(versions), 2)
            original_version = versions[0]

            response = client.post(
                "/admin/ontology/restore",
                data={
                    "csrf_token": csrf,
                    "version_id": original_version["version_id"],
                    "note": "rollback",
                },
            )
            self.assertEqual(response.status_code, 303)
            self.assertEqual(self.ttl_path.read_text(encoding="utf-8"), original)
            response = client.get("/admin/ontology")
            self.assertEqual(response.status_code, 200)
            self.assertIn("Аудит онтологии", response.text)

    def test_answer_links_open_in_browser(self):
        import pymupdf

        viewer_pdf = self.dir / "viewer.pdf"
        doc = pymupdf.open()
        for _ in range(133):
            doc.new_page()
        doc.save(str(viewer_pdf))
        doc.close()
        original_pdf = self.config.source_pdf
        self.config.source_pdf = viewer_pdf
        try:
            with self.client() as client:
                response = client.get("/")
                csrf = csrf_from(response.text)
                response = client.post(
                    "/api/ask",
                    json={"question": "Что такое атом?"},
                    headers={"X-CSRF-Token": csrf},
                )
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data["page_links"][0]["url"], "/textbook/page/133")
                self.assertEqual(data["quotes"][0]["url"], "/textbook/page/133")
                self.assertEqual(data["sources"][0]["url"], "/textbook/page/133")
                self.assertEqual(data["short_answer"], "Ответ: Что такое атом?")
                statement = data["statements"][0]
                self.assertEqual(statement["text"], ATOM_QUOTE)
                self.assertEqual(
                    statement["page_links"][0]["url"], "/textbook/page/133"
                )
                self.assertEqual(statement["ontology_links"][0]["uri"], ATOM_URI)
                self.assertEqual(
                    statement["ontology_links"][0]["label"], "Атом"
                )
                self.assertEqual(data["related_quotes"], [])
                self.assertEqual(data["related_page_links"], [])
                ontology_url = data["ontology_links"][0]["url"]
                self.assertTrue(ontology_url.startswith("/ontology?uri="))
                self.assertEqual(data["ontology_links"][0]["label"], "Атом")

                page_response = client.get("/textbook/page/133")
                self.assertEqual(page_response.status_code, 200)
                self.assertIn("Страница 133", page_response.text)
                self.assertIn("/textbook/page/133.png", page_response.text)

                image_response = client.get("/textbook/page/133.png")
                self.assertEqual(image_response.status_code, 200)
                self.assertEqual(image_response.headers["content-type"], "image/png")
                self.assertTrue(image_response.content.startswith(b"\x89PNG"))

                ontology_response = client.get(ontology_url)
                self.assertEqual(ontology_response.status_code, 200)
                self.assertIn("Атом", ontology_response.text)
                self.assertIn(ATOM_URI, ontology_response.text)

                self.assertEqual(client.get("/textbook/page/9999").status_code, 404)
                self.assertEqual(
                    client.get(
                        "/ontology?uri=http://example.org/chemistry#Missing"
                    ).status_code,
                    404,
                )
                app_js = client.get("/static/app.js").text
                self.assertIn("/textbook/page/", app_js)
                self.assertIn("/zommer/page/", app_js)
                self.assertIn("/ontology?uri=", app_js)
                chat_html = client.get("/").text
                self.assertIn("answer-short-block", chat_html)
                self.assertIn("answer-statements-block", chat_html)
                self.assertIn("answer-related-block", chat_html)
                self.assertIn("answer-derivation-block", chat_html)
                self.assertIn("answer-derivation-steps", chat_html)
                self.assertIn("renderDerivation", app_js)
                self.assertIn("derivation-step", app_js)
                self.assertIn("derivation-source", app_js)
        finally:
            self.config.source_pdf = original_pdf

    def test_enrich_answer_links_adds_related_quotes_and_filters_ontology(self):
        ontology = ontology_module.load_ontology()
        zommer_quote = "Атомы — частицы, из которых построены молекулы."
        enriched = web_app.enrich_answer_links(
            {
                "status": "answered",
                "definition": "",
                "answer": ATOM_QUOTE,
                "explanation": "",
                "pages": [133],
                "quotes": [{"text": ATOM_QUOTE, "page": 133}],
                "zommer_quotes": [{"text": zommer_quote, "page": 28}],
                "zommer_pages": [28],
                "related_quotes": [{"text": MOLECULE_QUOTE, "page": 33}],
                "ontology_uris": [ATOM_URI],
                "formatted": ATOM_QUOTE,
            },
            ontology,
        )
        self.assertEqual(enriched["short_answer"], ATOM_QUOTE)
        self.assertEqual(
            enriched["statements"][0]["page_links"][0]["url"],
            "/textbook/page/133",
        )
        self.assertEqual(
            enriched["statements"][0]["page_links"][0]["label"], "с. 133"
        )
        self.assertEqual(
            enriched["statements"][0]["ontology_links"][0]["uri"], ATOM_URI
        )
        self.assertEqual(
            enriched["statements"][1]["source_type"], "zommer"
        )
        self.assertEqual(
            enriched["statements"][1]["page_links"][0]["url"],
            "/zommer/page/28",
        )
        self.assertEqual(
            enriched["zommer_quotes"][0]["url"], "/zommer/page/28"
        )
        self.assertEqual(
            enriched["zommer_page_links"],
            [{"page": 28, "url": "/zommer/page/28", "label": "с. 28"}],
        )
        self.assertTrue(
            any(
                item["source_type"] == "zommer"
                and item["url"] == "/zommer/page/28"
                for item in enriched["sources"]
            )
        )
        self.assertEqual(
            enriched["related_quotes"][0]["url"], "/textbook/page/33"
        )
        self.assertEqual(
            enriched["related_page_links"],
            [{"page": 33, "url": "/textbook/page/33", "label": "с. 33"}],
        )
        filtered = web_app.enrich_answer_links(
            {
                "status": "answered",
                "definition": "",
                "answer": ATOM_QUOTE,
                "explanation": "",
                "pages": [133],
                "quotes": [{"text": ATOM_QUOTE, "page": 133}],
                "ontology_uris": [],
            },
            ontology,
        )
        self.assertEqual(
            filtered["statements"][0]["ontology_links"], []
        )

    def test_zommer_page_route_mapping_and_rule_ontology_page(self):
        import pymupdf

        zommer_pdf = self.dir / "zommer.pdf"
        doc = pymupdf.open()
        for _ in range(32):
            doc.new_page()
        doc.save(str(zommer_pdf))
        doc.close()
        original_zommer = self.config.zommer_pdf
        self.config.zommer_pdf = zommer_pdf
        try:
            with self.client() as client:
                response = client.get("/zommer/page/1")
                self.assertEqual(response.status_code, 200)
                self.assertIn("Книга Зоммера, страница 1", response.text)
                self.assertIn("PDF-страница 1", response.text)
                self.assertIn("/zommer/page/1.png", response.text)
                self.assertIn("/zommer/page/2", response.text)

                response = client.get("/zommer/page/7")
                self.assertEqual(response.status_code, 200)
                self.assertIn("PDF-страница 7", response.text)
                self.assertIn('href="/zommer/page/9"', response.text)

                self.assertEqual(client.get("/zommer/page/8").status_code, 404)

                response = client.get("/zommer/page/9")
                self.assertEqual(response.status_code, 200)
                self.assertIn("PDF-страница 8", response.text)
                self.assertIn('href="/zommer/page/7"', response.text)

                response = client.get("/zommer/page/28")
                self.assertEqual(response.status_code, 200)
                self.assertIn("PDF-страница 27", response.text)
                self.assertIn("/zommer/page/28.png", response.text)

                image_response = client.get("/zommer/page/28.png")
                self.assertEqual(image_response.status_code, 200)
                self.assertEqual(
                    image_response.headers["content-type"], "image/png"
                )
                self.assertTrue(image_response.content.startswith(b"\x89PNG"))
                self.assertEqual(client.get("/zommer/page/34").status_code, 404)

                rule_uri = (
                    "http://example.org/chemistry#"
                    "RuleElectronegativityBondType"
                )
                response = client.get("/ontology", params={"uri": rule_uri})
                self.assertEqual(response.status_code, 200)
                self.assertIn("Правило вывода", response.text)
                self.assertIn("Посылка", response.text)
                self.assertIn("Δχ", response.text)
                self.assertIn("/zommer/page/57", response.text)
                self.assertIn("/textbook/page/158", response.text)
                self.assertIn(
                    "http://example.org/chemistry#AtomicBond", response.text
                )
        finally:
            self.config.zommer_pdf = original_zommer

    def test_admin_llm_rbac_csrf_and_masked_key(self):
        import scripts.external_llm as external_llm

        with self.client() as client:
            csrf = self.login(client, "editor1", "editorpass123")
            self.assertEqual(client.get("/admin/llm").status_code, 403)
            response = client.post(
                "/admin/llm",
                data={
                    "csrf_token": csrf,
                    "model_choice": "opencode|deepseek-v4.1-flash-free",
                    "api_key": "oc-editor-key-123456",
                    "timeout_seconds": "12",
                },
            )
            self.assertEqual(response.status_code, 403)

            response = client.post("/logout", data={"csrf_token": csrf})
            self.assertEqual(response.status_code, 303)
            csrf = self.login(client, "admin1", "adminpass123")
            response = client.get("/admin/llm")
            self.assertEqual(response.status_code, 200)
            self.assertIn("DeepSeek V4.1 Flash 1214 Free", response.text)
            self.assertIn("opencode|deepseek-v4.1-flash-free", response.text)
            self.assertIn("по умолчанию", response.text)

            response = client.post(
                "/admin/llm",
                data={
                    "csrf_token": "wrong",
                    "model_choice": "opencode|deepseek-v4.1-flash-free",
                    "api_key": "oc-secret-key-123456",
                    "timeout_seconds": "12",
                },
            )
            self.assertEqual(response.status_code, 403)

            response = client.post(
                "/admin/llm",
                data={
                    "csrf_token": csrf,
                    "model_choice": "opencode|deepseek-v4.1-flash-free",
                    "api_key": "oc-secret-key-123456",
                    "timeout_seconds": "12",
                },
            )
            self.assertEqual(response.status_code, 303)
            self.assertTrue(response.headers["location"].startswith("/admin/llm?notice="))
            settings = external_llm.load_settings(self.config.external_llm_path)
            self.assertEqual(settings["provider"], "opencode")
            self.assertEqual(settings["model"], "deepseek-v4.1-flash-free")
            self.assertEqual(settings["api_key"], "oc-secret-key-123456")

            response = client.get("/admin/llm")
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("oc-secret-key-123456", response.text)
            self.assertIn("oc-…3456", response.text)
            audit_text = self.config.admin_audit_path.read_text(encoding="utf-8")
            self.assertIn("llm_settings_update", audit_text)
            self.assertNotIn("oc-secret-key-123456", audit_text)

            response = client.post(
                "/admin/llm",
                data={
                    "csrf_token": csrf,
                    "model_choice": "groq|llama-3.3-70b-versatile",
                    "api_key": "",
                    "timeout_seconds": "10",
                },
            )
            self.assertEqual(response.status_code, 303)
            settings = external_llm.load_settings(self.config.external_llm_path)
            self.assertEqual(settings["provider"], "groq")
            self.assertEqual(settings["model"], "llama-3.3-70b-versatile")
            self.assertEqual(settings["api_key"], "")
            self.assertEqual(settings["timeout_seconds"], 10)

            response = client.post(
                "/admin/llm",
                data={
                    "csrf_token": csrf,
                    "model_choice": "groq|llama-3.3-70b-versatile",
                    "clear_key": "1",
                    "timeout_seconds": "10",
                },
            )
            self.assertEqual(response.status_code, 303)
            settings = external_llm.load_settings(self.config.external_llm_path)
            self.assertEqual(settings["api_key"], "")
            with patch.dict(
                os.environ,
                {
                    "CHEM_EXTERNAL_LLM_PROVIDER": "",
                    "CHEM_EXTERNAL_LLM_MODEL": "",
                    "CHEM_EXTERNAL_LLM_API_KEY": "",
                    "CHEM_EXTERNAL_LLM_BASE_URL": "",
                    "CHEM_EXTERNAL_LLM_TIMEOUT_SECONDS": "",
                    "OPENCODE_API_KEY": "",
                },
            ):
                self.assertFalse(
                    external_llm.resolve_config(
                        self.config.external_llm_path
                    )["configured"]
                )

            response = client.post(
                "/admin/llm",
                data={
                    "csrf_token": csrf,
                    "model_choice": "groq|llama-3.3-70b-versatile",
                    "api_key": "gsk-secret-key-123456",
                    "timeout_seconds": "0",
                },
            )
            self.assertEqual(response.status_code, 303)
            self.assertIn("error=", response.headers["location"])

    def test_admin_llm_test_connection_and_error_logging(self):
        import scripts.external_llm as external_llm

        class FakeClient:
            def __init__(self, reply=None, error=None):
                self.reply = reply
                self.error = error

            def check_connection(self):
                if self.error:
                    raise self.error
                return self.reply

        with self.client() as client:
            csrf = self.login(client, "admin1", "adminpass123")
            response = client.post(
                "/admin/llm",
                data={
                    "csrf_token": csrf,
                    "model_choice": "opencode|deepseek-v4.1-flash-free",
                    "api_key": "oc-secret-key-123456",
                    "timeout_seconds": "12",
                },
            )
            self.assertEqual(response.status_code, 303)

            with patch.object(
                web_app.external_llm,
                "build_client",
                return_value=FakeClient(reply="ок"),
            ):
                response = client.post(
                    "/admin/llm/test", data={"csrf_token": csrf}
                )
            self.assertEqual(response.status_code, 303)
            self.assertIn("notice=", response.headers["location"])
            self.assertIn("%D0%BE%D0%BA", response.headers["location"])

            with patch.object(
                web_app.external_llm,
                "build_client",
                return_value=FakeClient(
                    error=external_llm.ExternalLLMError(
                        "Внешняя LLM вернула HTTP 401: invalid key oc-…3456"
                    )
                ),
            ):
                response = client.post(
                    "/admin/llm/test", data={"csrf_token": csrf}
                )
            self.assertEqual(response.status_code, 303)
            self.assertIn("error=", response.headers["location"])
            self.assertNotIn("oc-secret-key-123456", response.headers["location"])
            audit_text = self.config.admin_audit_path.read_text(encoding="utf-8")
            self.assertIn("llm_connection_test", audit_text)
            errors = jobs_module.read_error_log(path=self.config.error_log_path)
            self.assertTrue(any(entry["source"] == "external_llm" for entry in errors))

    def test_error_log_is_written_for_chat_failures(self):
        self.config.answer_fn = lambda question: (_ for _ in ()).throw(RuntimeError("llm down"))
        with self.client() as client:
            response = client.get("/")
            csrf = csrf_from(response.text)
            response = client.post(
                "/api/ask",
                json={"question": "Что такое атом?"},
                headers={"X-CSRF-Token": csrf},
            )
            self.assertEqual(response.status_code, 500)
            self.assertIn("error", response.json())
        errors = jobs_module.read_error_log(path=self.config.error_log_path)
        self.assertTrue(errors)
        self.assertEqual(errors[-1]["source"], "chat")
        self.assertIn("llm down", errors[-1]["message"])


if __name__ == "__main__":
    unittest.main()
