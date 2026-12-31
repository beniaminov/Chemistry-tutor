"""Tests for the deterministic fast-path router and derivation format."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.derivation as derivation
import scripts.external_llm as external_llm
import scripts.fast_path as fast_path
import scripts.local_rag as rag
import scripts.ontology as ontology_module
import scripts.web_app as web_app
import scripts.wiki as wiki

ROOT = Path(__file__).resolve().parents[1]
WIKI_PATH = ROOT / "data" / "wiki_cards.json"
ONTOLOGY_PATH = ontology_module.ONTOLOGY_PATH
ATOM_URI = "http://example.org/chemistry#Atom"
H2SO4_URI = "http://example.org/chemistry#H2SO4"
CALCIUM_URI = "http://example.org/chemistry#Ca"
ATOM_DEFINITION = (
    "Атом — это наименьшая электронейтральная частица вещества, "
    "состоящая из ядра и электронной оболочки."
)
ENV_KEYS = [
    "CHEM_EXTERNAL_LLM_PROVIDER",
    "CHEM_EXTERNAL_LLM_MODEL",
    "CHEM_EXTERNAL_LLM_API_KEY",
    "CHEM_EXTERNAL_LLM_BASE_URL",
    "CHEM_EXTERNAL_LLM_TIMEOUT_SECONDS",
    "OPENCODE_API_KEY",
]


class DerivationContractTests(unittest.TestCase):
    def test_build_and_render_valid_derivation(self):
        derivation_obj = derivation.build_derivation(
            "unit_test",
            [
                derivation.make_step(
                    "quote",
                    "Цитата учебника подтверждает факт.",
                    derivation.textbook_source(
                        133,
                        ATOM_DEFINITION,
                        chunk_id="wiki:atom",
                        card_id="atom",
                    ),
                ),
                derivation.make_step(
                    "conclusion",
                    "Атом — электронейтральная частица.",
                    derivation.derivation_source([1]),
                    premises=[1],
                ),
            ],
            reason="Проверка контракта.",
        )
        self.assertEqual(derivation.validate_derivation(derivation_obj), [])
        self.assertEqual(derivation_obj["status"], "proven")
        self.assertEqual(derivation_obj["strength"], "strong")
        rendered = derivation.render_derivation(derivation_obj)
        self.assertIn("Обоснование ответа", rendered)
        self.assertIn("доказано", rendered)
        self.assertIn("учебник, с. 133", rendered)
        self.assertIn("Цитата учебника", rendered)

    def test_validate_rejects_missing_source_and_invalid_premises(self):
        valid = derivation.build_derivation(
            "unit_test",
            [
                derivation.make_step(
                    "ontology",
                    "Факт онтологии.",
                    derivation.ontology_source(ATOM_URI, label="Атом"),
                ),
                derivation.make_step(
                    "conclusion",
                    "Вывод.",
                    derivation.derivation_source([1]),
                    premises=[1],
                ),
            ],
        )
        missing_source = copy.deepcopy(valid)
        missing_source["steps"][0]["source"] = {}
        self.assertTrue(
            any(
                "source" in error
                for error in derivation.validate_derivation(missing_source)
            )
        )

        forward_premise = copy.deepcopy(valid)
        forward_premise["steps"][1]["premises"] = [2]
        self.assertTrue(
            any(
                "premise" in error
                for error in derivation.validate_derivation(forward_premise)
            )
        )

        missing_conclusion = copy.deepcopy(valid)
        missing_conclusion["steps"][1]["premises"] = []
        self.assertTrue(
            any(
                "earlier steps" in error
                for error in derivation.validate_derivation(missing_conclusion)
            )
        )

    def test_proven_derivation_rejects_hypotheses(self):
        with self.assertRaises(derivation.DerivationValidationError):
            derivation.build_derivation(
                "unit_test",
                [
                    derivation.make_step(
                        "hypothesis",
                        "Предположение.",
                        derivation.hypothesis_source("Нет подтверждения."),
                    ),
                    derivation.make_step(
                        "conclusion",
                        "Вывод.",
                        derivation.derivation_source([1]),
                        premises=[1],
                    ),
                ],
                status="proven",
            )

    def test_build_rejects_proven_conclusion_without_premises(self):
        with self.assertRaises(derivation.DerivationValidationError):
            derivation.build_derivation(
                "unit_test",
                [
                    derivation.make_step(
                        "conclusion",
                        "Вывод.",
                        derivation.derivation_source([1]),
                        premises=[],
                    )
                ],
                status="proven",
            )


class FastPathRouterTests(unittest.TestCase):
    def assert_proven(self, result: dict | None) -> dict:
        self.assertIsNotNone(result)
        derivation_obj = result.get("derivation")
        self.assertIsInstance(derivation_obj, dict)
        self.assertEqual(derivation.validate_derivation(derivation_obj), [])
        self.assertEqual(derivation_obj["status"], "proven")
        self.assertEqual(derivation_obj["strength"], "strong")
        self.assertEqual(derivation_obj["steps"][-1]["kind"], "conclusion")
        self.assertTrue(derivation_obj["steps"][-1]["premises"])
        return derivation_obj

    def test_equation_fast_path_uses_verified_wiki_quote(self):
        result = fast_path.try_fast_answer("Уравняйте схему P + O2 → P2O5.")
        self.assertIsNotNone(result)
        self.assertEqual(result["backend"], "fast_path")
        self.assertEqual(result["llm_backend"], "none")
        self.assertEqual(result["pages"], [51])
        self.assertIn("4P + 5O2 = 2P2O5", result["answer"])
        derivation_obj = self.assert_proven(result)
        self.assertEqual(
            [step["kind"] for step in derivation_obj["steps"]],
            ["quote", "rule", "computation", "conclusion"],
        )
        quote_source = derivation_obj["steps"][0]["source"]
        self.assertEqual(quote_source["type"], "textbook")
        self.assertEqual(quote_source["page"], 51)
        self.assertIn("card_id", quote_source)
        self.assertEqual(derivation_obj["steps"][1]["source"]["type"], "rule")
        self.assertEqual(
            derivation_obj["steps"][2]["source"]["type"], "computation"
        )

    def test_equation_fast_path_requires_a_verified_matching_quote(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            wiki_path = Path(temp_dir) / "wiki_cards.json"
            wiki.save_wiki_cards([], wiki_path)
            result = fast_path.try_fast_answer(
                "Уравняйте схему P + O2 → P2O5.", wiki_path=wiki_path
            )
        self.assertIsNone(result)

    def test_verified_definition_fast_path(self):
        result = fast_path.try_fast_answer("Что такое атом?")
        self.assertIsNotNone(result)
        self.assertEqual(result["pages"], [133])
        self.assertIn("электронейтральная частица", result["answer"])
        self.assertIn("Атом", result["definition"])
        self.assertIn(ATOM_URI, result["ontology_uris"])
        derivation_obj = self.assert_proven(result)
        kinds = [step["kind"] for step in derivation_obj["steps"]]
        self.assertEqual(kinds[0], "quote")
        self.assertEqual(kinds[-1], "conclusion")
        self.assertIn("ontology", kinds)
        quote_source = derivation_obj["steps"][0]["source"]
        self.assertEqual(quote_source["type"], "textbook")
        self.assertEqual(quote_source["page"], 133)
        self.assertTrue(quote_source["quote"])

    def test_verified_question_answer_fast_path(self):
        result = fast_path.try_fast_answer(
            "Укажите коэффициенты перед формулами фосфора и кислорода "
            "в уравнении реакции между этими веществами."
        )
        self.assertIsNotNone(result)
        self.assertIn("4 и 5", result["answer"])
        self.assertTrue(result["pages"])
        derivation_obj = self.assert_proven(result)
        self.assertEqual(
            [step["kind"] for step in derivation_obj["steps"]],
            ["quote", "conclusion"],
        )
        self.assertEqual(
            derivation_obj["steps"][0]["source"]["type"], "textbook"
        )

    def test_ontology_classification_with_subclass_chain(self):
        result = fast_path.try_fast_answer("К какому классу относится H2SO4?")
        self.assertIsNotNone(result)
        self.assertIn("Кислота", result["answer"])
        self.assertIn(H2SO4_URI, result["ontology_uris"])
        derivation_obj = self.assert_proven(result)
        ontology_steps = derivation_obj["steps"][:-1]
        self.assertTrue(ontology_steps)
        self.assertTrue(
            all(step["kind"] == "ontology" for step in ontology_steps)
        )
        self.assertEqual(ontology_steps[0]["source"]["predicate"], "rdf:type")
        self.assertTrue(
            any(
                step["source"].get("predicate") == "rdfs:subClassOf"
                for step in ontology_steps
            )
        )

    def test_ontology_yes_no_classification_and_disjoint_refusal(self):
        result = fast_path.try_fast_answer(
            "Является ли CO2 кислотным оксидом?"
        )
        self.assertIsNotNone(result)
        self.assertTrue(result["answer"].startswith("Да,"))
        self.assertIn("Кислотный оксид", result["answer"])
        self.assert_proven(result)

        for question in (
            "Является ли CO2 основным оксидом?",
            "CO2 — основный оксид?",
            "Является ли NaCl кислотой?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(fast_path.try_fast_answer(question))

    def test_ontology_composition_and_element_properties(self):
        composition = fast_path.try_fast_answer(
            "Из каких химических элементов состоит H2SO4?"
        )
        self.assertIsNotNone(composition)
        for element in ("Водород", "Кислород", "Сера"):
            self.assertIn(element, composition["answer"])
        composition_derivation = self.assert_proven(composition)
        composition_steps = composition_derivation["steps"][:-1]
        self.assertEqual(len(composition_steps), 3)
        self.assertTrue(
            all(
                step["source"]["predicate"] == "hasConstituentElement"
                for step in composition_steps
            )
        )

        cases = [
            ("Чему равен атомный номер кальция?", "20", "atomicNumber"),
            ("Какова валентность кислорода?", "равна 2", "valence"),
            ("В каком периоде находится кальций?", "4-м периоде", "belongsToPeriod"),
            (
                "В какой группе находится кальций?",
                "главной подгруппе II группы",
                "belongsToMainSubgroup",
            ),
        ]
        for question, expected_text, predicate in cases:
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                self.assertIsNotNone(result)
                self.assertIn(expected_text, result["answer"])
                derivation_obj = self.assert_proven(result)
                self.assertEqual(
                    derivation_obj["steps"][0]["source"]["predicate"],
                    predicate,
                )

        atomic_number = fast_path.try_fast_answer(
            "Чему равен атомный номер кальция?"
        )
        self.assertIsNotNone(atomic_number)
        self.assertIn(CALCIUM_URI, atomic_number["ontology_uris"])

    def test_ontology_formula_and_name_fast_path(self):
        formula = fast_path.try_fast_answer("Какая формула у воды?")
        self.assertIsNotNone(formula)
        self.assertIn("H2O", formula["answer"])
        self.assert_proven(formula)

        name = fast_path.try_fast_answer("Как называется вещество CO2?")
        self.assertIsNotNone(name)
        self.assertIn("Диоксид углерода", name["answer"])
        self.assert_proven(name)

    def test_unknown_ambiguous_and_unsupported_questions_fall_back(self):
        for question in (
            "Что такое абракадабра?",
            "К какому классу относится SO3?",
            "Какова валентность кислорода в воде?",
            "Опишите строение атома.",
        ):
            with self.subTest(question=question):
                self.assertIsNone(fast_path.try_fast_answer(question))


class FastPathWebTests(unittest.TestCase):
    def test_web_fast_path_skips_embeddings_retrieval_and_llm(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = web_app.WebConfig(
                wiki_path=WIKI_PATH,
                ontology_path=ONTOLOGY_PATH,
                external_llm_path=Path(temp_dir) / "missing.json",
            )
            with (
                patch.dict(os.environ, {key: "" for key in ENV_KEYS}),
                patch.object(
                    rag,
                    "load_embeddings",
                    side_effect=AssertionError("embeddings must not be loaded"),
                ),
                patch.object(
                    rag,
                    "retrieve_context",
                    side_effect=AssertionError("retrieval must not run"),
                ),
                patch.object(
                    external_llm,
                    "build_client",
                    side_effect=AssertionError("external LLM must not be built"),
                ),
            ):
                result = web_app.local_rag_question(
                    "Что такое атом?", config=config
                )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "fast_path")
        self.assertEqual(result["llm_backend"], "none")
        self.assertFalse(result["fallback"])
        self.assertEqual(result["sources"][0]["page"], 133)
        self.assertEqual(result["related_quotes"], [])
        self.assertIsInstance(result["elapsed_seconds"], float)
        self.assertGreaterEqual(result["elapsed_seconds"], 0.0)
        derivation_obj = result.get("derivation")
        self.assertIsInstance(derivation_obj, dict)
        self.assertEqual(derivation.validate_derivation(derivation_obj), [])
        self.assertEqual(derivation_obj["status"], "proven")

        enriched = web_app.enrich_answer_links(
            result, ontology_module.load_ontology(ONTOLOGY_PATH)
        )
        self.assertEqual(
            enriched["sources"][0]["url"], "/textbook/page/133"
        )
        self.assertEqual(enriched["derivation"]["status"], "proven")

    def test_web_falls_back_to_rag_when_fast_path_raises(self):
        chunks = [
            {
                "page": 1,
                "chunk_id": "chunk-1",
                "text": ATOM_DEFINITION,
                "dense_score": 0.9,
            }
        ]
        fake_model = type("FakeModel", (), {"max_seq_length": 0})()
        with tempfile.TemporaryDirectory() as temp_dir:
            config = web_app.WebConfig(
                external_llm_path=Path(temp_dir) / "missing.json"
            )
            with (
                patch.dict(os.environ, {key: "" for key in ENV_KEYS}),
                patch.object(
                    external_llm, "opencode_bridge_ready", return_value=False
                ),
                patch.object(
                    fast_path,
                    "try_fast_answer",
                    side_effect=RuntimeError("fast path failed"),
                ),
                patch.object(
                    rag, "load_embeddings", return_value=fake_model
                ) as load_embeddings,
                patch.object(rag, "retrieve_context", return_value=chunks),
                patch.object(
                    rag,
                    "_load_llm",
                    side_effect=AssertionError("local LLM must not be loaded"),
                ),
            ):
                result = web_app.local_rag_question(
                    "Опишите строение атома.", config=config
                )
        load_embeddings.assert_called_once()
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "deterministic")
        self.assertEqual(result["llm_backend"], "none")
        self.assertTrue(result["fallback"])
        self.assertIn("не настроена", result["llm_error"])
        self.assertIn(ATOM_DEFINITION, result["answer"])


if __name__ == "__main__":
    unittest.main()
