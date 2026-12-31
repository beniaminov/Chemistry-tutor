import json
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.chemical_reasoning as chemistry
import scripts.local_rag as rag
from scripts.derivation import validate_derivation


ROOT = Path(__file__).resolve().parents[1]
QUESTION_SET = ROOT / "tests" / "data" / "neurosymbolic_questions.json"


class ChemicalReasoningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control_set = json.loads(QUESTION_SET.read_text(encoding="utf-8"))

    def test_complex_debug_questions_match_expected_proofs(self):
        for item in self.control_set["questions"]:
            with self.subTest(question_id=item["id"]):
                quotes = []
                if item["source_quote"]:
                    quotes.append(
                        {
                            "text": item["source_quote"],
                            "page": item["source_page"],
                            "chunk_id": f"fixture:{item['id']}",
                        }
                    )
                result = chemistry.answer_grounded_equation(
                    item["question"], quotes
                )
                if item["expected_behavior"] == "refuse":
                    self.assertEqual(result["status"], "insufficient_context")
                    self.assertEqual(result["quotes"], [])
                    continue

                self.assertEqual(result["status"], "answered")
                self.assertIn(item["expected_equation"], result["answer"])
                self.assertEqual(
                    result["reasoning"]["atom_counts"],
                    item["expected_atom_counts"],
                )
                self.assertEqual(
                    result["quotes"][0]["page"],
                    item["source_page"],
                )
                self.assertEqual(result["quotes"][1]["page"], 51)
                self.assertEqual(result["derivation"]["status"], "proven")
                self.assertEqual(
                    validate_derivation(result["derivation"]), []
                )
                self.assertEqual(
                    [
                        step["kind"]
                        for step in result["derivation"]["steps"]
                    ],
                    ["quote", "rule", "computation", "conclusion"],
                )
                self.assertEqual(
                    result["derivation"]["steps"][0]["source"]["page"],
                    item["source_page"],
                )

    def test_parser_counts_atoms_inside_nested_groups(self):
        self.assertEqual(
            chemistry.parse_formula("Al2(SO4)3"),
            {"Al": 2, "S": 3, "O": 12},
        )

    def test_matching_textbook_equation_can_be_found_in_a_retrieved_chunk(self):
        item = self.control_set["questions"][0]
        chunk = {
            "page": 51,
            "source_pages": [50, 51],
            "chunk_id": "page-51",
            "text": (
                "P + O2 -> P2O5. 2P + O2 -> P2O5. "
                "4P + 5O2 = 2P2O5."
            ),
        }
        quote = chemistry.find_matching_equation_quote(item["question"], [chunk])
        self.assertEqual(quote["text"], "4P + 5O2 = 2P2O5")
        self.assertEqual(quote["page"], 51)

    def test_verified_scan_quote_recovers_an_ocr_dropped_product(self):
        item = self.control_set["questions"][3]
        chunk = {
            "page": item["source_page"],
            "chunk_id": "page-55",
            "text": "2H2O2 = O2",
        }
        quote = chemistry.find_matching_equation_quote(item["question"], [chunk])
        self.assertEqual(quote["text"], item["source_quote"])
        self.assertEqual(quote["page"], 55)

    def test_balancer_rejects_non_unique_coefficient_ratios(self):
        equation = chemistry.parse_equation("C + O2 -> CO + CO2")
        with self.assertRaisesRegex(
            chemistry.ChemicalReasoningError, "no unique coefficient ratio"
        ):
            chemistry.balance_equation(equation)

    def test_balancer_rejects_malformed_formulas(self):
        with self.assertRaises(chemistry.ChemicalReasoningError):
            chemistry.parse_equation("Ca(OH + H2O -> Ca(OH)2")

    def test_grounded_balance_is_used_without_loading_an_llm(self):
        item = self.control_set["questions"][0]
        chunks = [
            {
                "page": item["source_page"],
                "chunk_id": "textbook-page-51",
                "text": item["source_quote"],
                "dense_score": 0.9,
            }
        ]
        evidence = {
            "status": "answered",
            "quotes": [
                {
                    "text": "Уравняем число атомов: P + O2 -> P2O5.",
                    "page": item["source_page"],
                    "chunk_id": "textbook-page-51",
                }
            ],
        }
        with (
            patch.object(rag, "select_evidence_quotes", return_value=evidence),
            patch.object(
                rag,
                "_load_llm",
                side_effect=AssertionError("A sourced balance must not load an LLM."),
            ),
        ):
            result = rag.generate_answer(
                item["question"], chunks, allow_local_llm=False
            )

        self.assertEqual(result["backend"], "symbolic")
        self.assertEqual(result["llm_backend"], "none")
        self.assertEqual(result["pages"], [51])
        self.assertEqual(result["quotes"][0]["text"], item["source_quote"])
        self.assertIn("4P + 5O2 = 2P2O5", result["formatted"])
        self.assertIn("O: 10 слева = 10 справа", result["formatted"])

    def test_unsupported_skeleton_is_not_sent_to_the_llm(self):
        item = self.control_set["questions"][-1]
        chunks = [
            {
                "page": 51,
                "chunk_id": "unrelated",
                "text": "4P + 5O2 = 2P2O5",
                "dense_score": 0.9,
            }
        ]
        evidence = {
            "status": "answered",
            "quotes": [
                {"text": "4P + 5O2 = 2P2O5", "page": 51, "chunk_id": "unrelated"}
            ],
        }
        with (
            patch.object(rag, "select_evidence_quotes", return_value=evidence),
            patch.object(
                rag,
                "_load_llm",
                side_effect=AssertionError("Unsupported equations must be refused."),
            ),
        ):
            result = rag.generate_answer(
                item["question"], chunks, allow_local_llm=False
            )

        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["formatted"], rag.REFUSAL_TEXT)
        self.assertEqual(result["backend"], "symbolic")

    def test_ocr_incomplete_page_can_answer_from_a_verified_scan_quote(self):
        item = self.control_set["questions"][3]
        chunks = [
            {
                "page": item["source_page"],
                "chunk_id": "textbook-page-55",
                "text": "2H2O2 = O2",
                "dense_score": 0.9,
            }
        ]
        with (
            patch.object(
                rag,
                "select_evidence_quotes",
                return_value={
                    "status": "insufficient_context",
                    "quotes": [],
                    "reason": "OCR excerpt incomplete",
                },
            ),
            patch.object(
                rag,
                "_load_llm",
                side_effect=AssertionError("A verified scan quote needs no LLM."),
            ),
        ):
            result = rag.generate_answer(
                item["question"], chunks, allow_local_llm=False
            )

        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "symbolic")
        self.assertEqual(result["pages"], [51, 55])
        self.assertEqual(result["quotes"][0]["text"], item["source_quote"])


if __name__ == "__main__":
    unittest.main()
