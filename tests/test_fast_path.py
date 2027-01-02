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
                    "quote",
                    "Цитата книги Зоммера подтверждает факт.",
                    derivation.zommer_source(
                        28,
                        "Атомы — частицы, из которых построены молекулы.",
                        chunk_id="ontology:Atom:zommer",
                    ),
                ),
                derivation.make_step(
                    "conclusion",
                    "Атом — электронейтральная частица.",
                    derivation.derivation_source([1, 2]),
                    premises=[1, 2],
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
        self.assertIn("Зоммер, с. 28", rendered)
        self.assertIn("Цитата учебника", rendered)

    def test_validate_rejects_missing_source_and_invalid_premises(self):
        valid = derivation.build_derivation(
            "unit_test",
            [
                derivation.make_step(
                    "ontology",
                    "Факт онтологии.",
                    derivation.ontology_source(
                        ATOM_URI,
                        label="Атом",
                        textbook_page=133,
                        textbook_quote=ATOM_DEFINITION,
                        zommer_page=28,
                        zommer_quote="Атомы — частицы, из которых построены молекулы.",
                    ),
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

    def test_proven_derivation_accepts_either_book_page_evidence(self):
        textbook_only = derivation.build_derivation(
            "unit_test",
            [
                derivation.make_step(
                    "quote",
                    "Только учебник.",
                    derivation.textbook_source(
                        133, ATOM_DEFINITION, chunk_id="wiki:atom"
                    ),
                ),
                derivation.make_step(
                    "conclusion",
                    "Вывод.",
                    derivation.derivation_source([1]),
                    premises=[1],
                ),
            ],
        )
        self.assertEqual(
            derivation.validate_derivation(textbook_only), []
        )

        zommer_only = derivation.build_derivation(
            "unit_test",
            [
                derivation.make_step(
                    "quote",
                    "Только Зоммер.",
                    derivation.zommer_source(28, "Атомы — частицы."),
                ),
                derivation.make_step(
                    "conclusion",
                    "Вывод.",
                    derivation.derivation_source([1]),
                    premises=[1],
                ),
            ],
        )
        self.assertEqual(derivation.validate_derivation(zommer_only), [])

        no_book_page = [
            derivation.make_step(
                "ontology",
                "Факт без книжной ссылки.",
                derivation.ontology_source(ATOM_URI, label="Атом"),
            ),
            derivation.make_step(
                "conclusion",
                "Вывод.",
                derivation.derivation_source([1]),
                premises=[1],
            ),
        ]
        with self.assertRaises(derivation.DerivationValidationError) as no_book_ctx:
            derivation.build_derivation("unit_test", no_book_page)
        self.assertIn("page evidence", str(no_book_ctx.exception))
        self.assertIn("textbook", str(no_book_ctx.exception))
        self.assertIn("Zommer", str(no_book_ctx.exception))

        both = derivation.build_derivation(
            "unit_test",
            [
                derivation.make_step(
                    "quote",
                    "Учебник.",
                    derivation.textbook_source(
                        133, ATOM_DEFINITION, chunk_id="wiki:atom"
                    ),
                ),
                derivation.make_step(
                    "quote",
                    "Зоммер.",
                    derivation.zommer_source(28, "Атомы — частицы."),
                ),
                derivation.make_step(
                    "conclusion",
                    "Вывод.",
                    derivation.derivation_source([1, 2]),
                    premises=[1, 2],
                ),
            ],
        )
        self.assertEqual(derivation.validate_derivation(both), [])

    def test_proven_rejects_unrelated_book_citation(self):
        with self.assertRaises(derivation.DerivationValidationError) as ctx:
            derivation.build_derivation(
                "unit_test",
                [
                    derivation.make_step(
                        "ontology",
                        "Факт без книжной ссылки.",
                        derivation.ontology_source(ATOM_URI, label="Атом"),
                    ),
                    derivation.make_step(
                        "quote",
                        "Посторонняя цитата.",
                        derivation.zommer_source(28, "Атомы — частицы."),
                    ),
                    derivation.make_step(
                        "conclusion",
                        "Вывод.",
                        derivation.derivation_source([1]),
                        premises=[1],
                    ),
                ],
            )
        message = str(ctx.exception)
        self.assertIn("step 2: is not linked to the conclusion", message)
        self.assertIn("page evidence", message)

    def test_proven_rejects_missing_required_premises(self):
        with self.assertRaises(derivation.DerivationValidationError) as ctx:
            derivation.build_derivation(
                "unit_test",
                [
                    derivation.make_step(
                        "quote",
                        "Цитата учебника.",
                        derivation.textbook_source(
                            133, ATOM_DEFINITION, chunk_id="wiki:atom"
                        ),
                    ),
                    derivation.make_step(
                        "rule",
                        "Правило без связи с выводом.",
                        derivation.rule_source(
                            "RuleExample",
                            page=133,
                            quote=ATOM_DEFINITION,
                        ),
                    ),
                    derivation.make_step(
                        "conclusion",
                        "Вывод.",
                        derivation.derivation_source([1]),
                        premises=[1],
                    ),
                ],
            )
        self.assertIn(
            "step 2: is not linked to the conclusion", str(ctx.exception)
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
        rule_source = derivation_obj["steps"][1]["source"]
        self.assertEqual(rule_source["type"], "rule")
        self.assertEqual(rule_source["textbook_page"], 51)
        self.assertEqual(rule_source["zommer_page"], 24)
        self.assertTrue(rule_source["zommer_quote"])
        self.assertEqual(result["zommer_pages"], [24])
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
        self.assertIn(28, result["zommer_pages"])
        self.assertTrue(
            any(
                step["kind"] == "quote"
                and step["source"]["type"] == "zommer"
                and step["source"]["page"] == 28
                for step in derivation_obj["steps"]
            )
        )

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
            ["quote", "quote", "quote", "rule", "conclusion"],
        )
        self.assertEqual(
            derivation_obj["steps"][0]["source"]["type"], "textbook"
        )
        self.assertEqual(result["zommer_pages"], [24])
        rule_source = derivation_obj["steps"][3]["source"]
        self.assertEqual(rule_source["type"], "rule")
        self.assertEqual(rule_source["zommer_page"], 24)

    def test_ontology_classification_with_subclass_chain(self):
        result = fast_path.try_fast_answer("К какому классу относится H2SO4?")
        self.assertIsNotNone(result)
        self.assertIn("Кислота", result["answer"])
        self.assertIn(H2SO4_URI, result["ontology_uris"])
        derivation_obj = self.assert_proven(result)
        pre_steps = derivation_obj["steps"][:-1]
        ontology_steps = [
            step for step in pre_steps if step["kind"] == "ontology"
        ]
        self.assertTrue(ontology_steps)
        self.assertTrue(
            any(
                step["kind"] == "quote" and step["source"]["type"] == "textbook"
                for step in pre_steps
            )
        )
        self.assertTrue(
            any(
                step["kind"] == "quote" and step["source"]["type"] == "zommer"
                for step in pre_steps
            )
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
        pre_steps = composition_derivation["steps"][:-1]
        composition_steps = [
            step
            for step in pre_steps
            if step["kind"] == "ontology"
            and step["source"].get("predicate") == "hasConstituentElement"
        ]
        self.assertEqual(len(composition_steps), 3)
        self.assertEqual(
            sum(1 for step in pre_steps if step["kind"] == "quote"), 2
        )
        self.assertTrue(
            any(
                step["kind"] == "quote" and step["source"]["type"] == "zommer"
                for step in pre_steps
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
            "Какова валентность кислорода в H2SO4?",
            "Опишите строение атома.",
        ):
            with self.subTest(question=question):
                self.assertIsNone(fast_path.try_fast_answer(question))

    def test_formula_classification_fast_path(self):
        cases = (
            ("SO3", "Кислотный оксид", "RuleOxideFormulaClassification"),
            ("CaO", "Основной оксид", "RuleOxideFormulaClassification"),
            ("Al2O3", "Амфотерный оксид", "RuleOxideFormulaClassification"),
            ("CO", "Несолеобразующий оксид", "RuleOxideFormulaClassification"),
            ("H2SO4", "Кислота", "RuleAcidFormulaClassification"),
            ("NaOH", "Основание", "RuleBaseFormulaClassification"),
            ("Na2SO4", "Соль", "RuleSaltFormulaClassification"),
        )
        for formula, expected_class, rule_id in cases:
            with self.subTest(formula=formula):
                result = fast_path.try_fast_answer(
                    f"К какому классу относится {formula}?"
                )
                self.assertIsNotNone(result)
                self.assertIn(expected_class, result["answer"])
                self.assertEqual(
                    result["derivation"]["engine"],
                    "formula_classification_fast_path",
                )
                derivation_obj = self.assert_proven(result)
                rule_steps = [
                    step for step in derivation_obj["steps"]
                    if step["source"].get("type") == "rule"
                ]
                self.assertEqual(len(rule_steps), 1)
                self.assertEqual(
                    rule_steps[0]["source"]["rule_id"], rule_id
                )
                self.assertTrue(
                    any(
                        uri.endswith("#" + rule_id)
                        for uri in result["ontology_uris"]
                    )
                )
                self.assertTrue(
                    any(
                        step["source"].get("predicate") == "rdfs:subClassOf"
                        for step in derivation_obj["steps"]
                    )
                )
        acid = fast_path.try_fast_answer(
            "К какому классу относится H2SO4?"
        )
        self.assertIn("кислородсодержащая кислота", acid["answer"])
        self.assertIn(H2SO4_URI, acid["ontology_uris"])
        self.assertTrue(
            any(source.get("type") == "textbook" for source in (
                step["source"] for step in acid["derivation"]["steps"]
            ))
        )
        self.assertTrue(
            any(source.get("type") == "zommer" for source in (
                step["source"] for step in acid["derivation"]["steps"]
            ))
        )
        hcl = fast_path.try_fast_answer("К какому классу относится HCl?")
        self.assertIn("Кислота", hcl["answer"])
        self.assertIn("бескислородная кислота", hcl["answer"])
        self.assert_proven(hcl)

        unicode_formula = fast_path.try_fast_answer(
            "К какому классу относится H²SO₄?"
        )
        self.assertIsNotNone(unicode_formula)
        self.assertIn("H2SO4", unicode_formula["answer"])
        self.assertIn("Кислота", unicode_formula["answer"])
        self.assertEqual(unicode_formula["pages"], [75])
        self.assert_proven(unicode_formula)

        yes = fast_path.try_fast_answer(
            "Является ли SO3 кислотным оксидом?"
        )
        self.assertIsNotNone(yes)
        self.assertTrue(yes["answer"].startswith("Да,"))
        self.assert_proven(yes)
        negative = fast_path.try_fast_answer(
            "Является ли CO2 основным оксидом?"
        )
        self.assertIsNone(negative)

    def test_reaction_prediction_fast_path(self):
        cases = (
            (
                "Какая реакция происходит между SO3 и H2O?",
                "SO3 + H2O = H2SO4",
                "RuleOxideWaterReaction",
                [91],
            ),
            (
                "Напишите уравнение реакции CaO с H2O",
                "CaO + H2O = Ca(OH)2",
                "RuleOxideWaterReaction",
                [91],
            ),
            (
                "Напишите уравнение реакции между H2SO4 и NaOH",
                "H2SO4 + 2NaOH = Na2SO4 + 2H2O",
                "RuleNeutralizationReaction",
                [106],
            ),
            (
                "Напишите уравнение реакции CO2 с Ca(OH)2",
                "CO2 + Ca(OH)2 = CaCO3 + H2O",
                "RuleAcidBasicOxideReaction",
                [107],
            ),
            (
                "Напишите уравнение реакции CuO с H2SO4",
                "CuO + H2SO4 = CuSO4 + H2O",
                "RuleAcidBasicOxideReaction",
                [107],
            ),
            (
                "Напишите уравнение реакции CuSO4 с KOH",
                "CuSO4 + 2KOH = Cu(OH)2 + K2SO4",
                "RuleSaltAlkaliReaction",
                [107],
            ),
        )
        for question, equation, rule_id, pages in cases:
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                self.assertIsNotNone(result)
                self.assertIn(equation, result["answer"])
                self.assertEqual(result["pages"], pages)
                self.assertEqual(
                    result["derivation"]["engine"],
                    "reaction_prediction_fast_path",
                )
                derivation_obj = self.assert_proven(result)
                rule_steps = [
                    step for step in derivation_obj["steps"]
                    if step["source"].get("type") == "rule"
                ]
                self.assertEqual(
                    [step["source"]["rule_id"] for step in rule_steps],
                    [rule_id],
                )
                self.assertTrue(
                    any(
                        step["kind"] == "computation"
                        for step in derivation_obj["steps"]
                    )
                )

    def test_calculation_and_stoichiometry_fast_path(self):
        molar = fast_path.try_fast_answer(
            "Чему равна молярная масса H2SO4?"
        )
        self.assertIsNotNone(molar)
        self.assertIn("98 г/моль", molar["answer"])
        self.assertEqual(molar["pages"], [82])
        self.assertEqual(
            molar["derivation"]["engine"], "calculation_fast_path"
        )
        self.assert_proven(molar)

        named = fast_path.try_fast_answer(
            "Какова молярная масса серной кислоты?"
        )
        self.assertIsNotNone(named)
        self.assertIn("98 г/моль", named["answer"])
        self.assert_proven(named)

        mass = fast_path.try_fast_answer("Какова масса 2 моль H2SO4?")
        self.assertIsNotNone(mass)
        self.assertIn("196 г", mass["answer"])
        self.assert_proven(mass)

        amount = fast_path.try_fast_answer(
            "Какое количество вещества содержится в 98 г H2SO4?"
        )
        self.assertIsNotNone(amount)
        self.assertIn("1 моль", amount["answer"])
        self.assert_proven(amount)

        volume = fast_path.try_fast_answer(
            "Какой объём занимают 2 моль CO2 при нормальных условиях?"
        )
        self.assertIsNotNone(volume)
        self.assertIn("44,8 л", volume["answer"])
        self.assertEqual(volume["pages"], [84])
        self.assert_proven(volume)

        gas_amount = fast_path.try_fast_answer(
            "Какое количество вещества содержится в 11,2 л CO2 (н. у.)?"
        )
        self.assertIsNotNone(gas_amount)
        self.assertIn("0,5 моль", gas_amount["answer"])
        self.assert_proven(gas_amount)

        stoichiometry_cases = (
            (
                "Какая масса Na2SO4 образуется при взаимодействии "
                "8 г NaOH с H2SO4?",
                "масса Na2SO4 равна 14,2 г",
                [82, 84, 106],
            ),
            (
                "Какая масса H2SO4 потребуется для реакции с 4 г NaOH?",
                "масса H2SO4 равна 4,9 г",
                [82, 84, 106],
            ),
            (
                "Какая масса CaCO3 образуется при пропускании "
                "11,2 л CO2 через раствор Ca(OH)2?",
                "масса CaCO3 равна 50 г",
                [82, 84, 107],
            ),
        )
        for question, expected, pages in stoichiometry_cases:
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                self.assertIsNotNone(result)
                self.assertIn(expected, result["answer"])
                self.assertEqual(result["pages"], pages)
                derivation_obj = self.assert_proven(result)
                self.assertEqual(
                    result["derivation"]["engine"], "calculation_fast_path"
                )
                rule_ids = {
                    step["source"].get("rule_id")
                    for step in derivation_obj["steps"]
                    if step["source"].get("type") == "rule"
                }
                self.assertIn(
                    "RuleMolarMassAndAmountRelations", rule_ids
                )
                self.assertIn(
                    "RuleGasVolumeAndReactionStoichiometry", rule_ids
                )


    def test_synthesis_fast_path(self):
        questions = (
            "Напиши реакцию получения серной кислоты из серы, кислорода и воды?",
            "Напишите уравнения реакций получения серной кислоты из серы, кислорода и воды",
            "Как получить серную кислоту из серы, кислорода и воды?",
            "Получение серной кислоты из серы, кислорода и воды",
        )
        for question in questions:
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                self.assertIsNotNone(result)
                self.assertEqual(
                    result["derivation"]["engine"], "synthesis_fast_path"
                )
                for equation in (
                    "S + O2 = SO2",
                    "2SO2 + O2 = 2SO3",
                    "SO3 + H2O = H2SO4",
                ):
                    self.assertIn(equation, result["answer"])
                self.assertEqual(result["pages"], [91])
                self.assertEqual(result["zommer_pages"], [160, 161, 251])
                self.assert_proven(result)
                zommer_quotes = [
                    quote
                    for quote in result["quotes"]
                    if quote.get("source_type") == "zommer"
                ]
                self.assertEqual(
                    sorted({quote["page"] for quote in zommer_quotes}),
                    [160, 161, 251],
                )
                textbook_quotes = [
                    quote
                    for quote in result["quotes"]
                    if quote.get("source_type") == "textbook"
                ]
                self.assertEqual(
                    [quote["page"] for quote in textbook_quotes], [91]
                )
                self.assertIn(
                    "ванадиевом катализаторе", result["explanation"]
                )
                self.assertEqual(
                    result["answer_basis"],
                    "вывод по правилу и указанным источникам",
                )
                self.assertFalse(
                    any(
                        step["kind"] == "ontology"
                        for step in result["derivation"]["steps"]
                    )
                )
                self.assertIn(
                    "Источники: учебник, с. 91.", result["formatted"]
                )
                self.assertIn(
                    "Источники: книга Зоммера, с. 160, 161, 251.",
                    result["formatted"],
                )
                self.assertNotIn("учебник, с. 91, 160", result["formatted"])

        from_sulfur = fast_path.try_fast_answer(
            "Как из серы получить серную кислоту?"
        )
        self.assertIsNotNone(from_sulfur)
        self.assertIn(
            "Дополнены вспомогательные вещества: H2O, O2.",
            from_sulfur["answer"],
        )
        self.assert_proven(from_sulfur)

        from_oxide = fast_path.try_fast_answer(
            "Как получить серную кислоту из оксида серы(VI) и воды?"
        )
        self.assertIsNotNone(from_oxide)
        self.assertEqual(
            from_oxide["derivation"]["engine"], "synthesis_fast_path"
        )
        self.assertIn("SO3 + H2O = H2SO4", from_oxide["answer"])
        self.assertNotIn("S + O2", from_oxide["answer"])
        self.assert_proven(from_oxide)

        single_stage_cases = (
            (
                "Получение сернистой кислоты из серы, кислорода и воды?",
                (
                    "S + O2 = SO2",
                    "SO2 + H2O = H2SO3",
                ),
                "SO2 + H2O = H2SO3",
            ),
            (
                "Получение угольной кислоты из углекислого газа и воды",
                ("CO2 + H2O = H2CO3",),
                "CO2 + H2O = H2CO3",
            ),
            (
                "Получение гидроксида кальция из оксида кальция и воды",
                ("CaO + H2O = Ca(OH)2",),
                "CaO + H2O = Ca(OH)2",
            ),
        )
        for question, parts, expected_equation in single_stage_cases:
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                self.assertIsNotNone(result)
                self.assertEqual(
                    result["derivation"]["engine"], "synthesis_fast_path"
                )
                for part in parts:
                    self.assertIn(part, result["answer"])
                self.assertEqual(
                    result["answer"].count(expected_equation), 1
                )
                self.assert_proven(result)

    def test_synthesis_fast_path_for_reported_questions(self):
        phosphoric = fast_path.try_fast_answer(
            "Показать формулы получения фосфорной кислоты из фосфора?"
        )
        self.assertIsNotNone(phosphoric)
        self.assertEqual(
            phosphoric["derivation"]["engine"], "synthesis_fast_path"
        )
        for equation in (
            "4P + 5O2 = 2P2O5",
            "P2O5 + 3H2O = 2H3PO4",
        ):
            self.assertIn(equation, phosphoric["answer"])
        self.assertEqual(phosphoric["pages"], [51, 91])
        self.assertEqual(phosphoric["zommer_pages"], [])
        self.assert_proven(phosphoric)
        self.assertEqual(
            phosphoric["answer_basis"],
            "вывод по правилу и указанным источникам",
        )

        sulfuric = fast_path.try_fast_answer("Получение серной кислоты?")
        self.assertIsNotNone(sulfuric)
        self.assertEqual(
            sulfuric["derivation"]["engine"], "synthesis_fast_path"
        )
        for equation in (
            "S + O2 = SO2",
            "2SO2 + O2 = 2SO3",
            "SO3 + H2O = H2SO4",
        ):
            self.assertIn(equation, sulfuric["answer"])
        self.assertIn("типовая цепочка", sulfuric["explanation"])
        self.assertEqual(sulfuric["pages"], [91])
        self.assertEqual(sulfuric["zommer_pages"], [160, 161, 251])
        self.assert_proven(sulfuric)

        for question in (
            "Получение соляной кислоты из хлора? Показать формулы.",
            "Получение хлороводорода из водорода и хлора",
        ):
            with self.subTest(question=question):
                hydrochloric = fast_path.try_fast_answer(question)
                self.assertIsNotNone(hydrochloric)
                self.assertEqual(
                    hydrochloric["derivation"]["engine"],
                    "synthesis_fast_path",
                )
                self.assertIn("H2 + Cl2 = 2HCl", hydrochloric["answer"])
                self.assertIn(
                    "Растворение хлороводорода HCl в воде",
                    hydrochloric["answer"],
                )
                self.assertEqual(hydrochloric["pages"], [77, 110])
                self.assertEqual(hydrochloric["zommer_pages"], [])
                self.assert_proven(hydrochloric)
                textbook_quotes = [
                    quote
                    for quote in hydrochloric["quotes"]
                    if quote.get("source_type") == "textbook"
                ]
                self.assertEqual(
                    sorted(quote["page"] for quote in textbook_quotes),
                    [77, 110],
                )
                self.assertIn(
                    "«Растворив его в воде, они получили кислоту, "
                    "которую назвали соляной кислотой» (учебник, с. 77)",
                    hydrochloric["formatted"],
                )

        for question in (
            "Получение фосфорной кислоты из железа",
            "Получение фосфорной кислоты из чего-нибудь",
        ):
            with self.subTest(question=question):
                self.assertIsNone(fast_path.try_fast_answer(question))

    def test_base_preparation_fast_path_for_copper_bases(self):
        questions = (
            (
                "Существует ли  основания, содержащее медь? Как они получаются. "
                "Показать формулы получения оснований."
            ),
            "Как получить гидроксид меди?",
        )
        for question in questions:
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                derivation_obj = self.assert_proven(result)
                self.assertEqual(
                    derivation_obj["engine"], "base_preparation_fast_path"
                )
                self.assertEqual(result["pages"], [92, 106, 107])
                self.assertEqual(result["zommer_pages"], [])
                self.assertEqual(
                    result["answer_basis"],
                    "вывод по правилу и указанным источникам",
                )
                answer = result["answer"]
                self.assertIn(
                    "Да, основания, содержащие медь, существуют", answer
                )
                self.assertIn("гидроксид меди(I) CuOH", answer)
                self.assertIn("гидроксид меди(II) Cu(OH)2", answer)
                self.assertIn(
                    "2KOH + FeCl2 = Fe(OH)2 + 2KCl", answer
                )
                self.assertIn(
                    "CuSO4 + 2NaOH = Cu(OH)2 + Na2SO4", answer
                )
                self.assertIn(
                    "CuSO4 + 2KOH = Cu(OH)2 + K2SO4", answer
                )
                if "получения оснований" in question:
                    self.assertIn(
                        "2Na + 2H2O = 2NaOH + H2", answer
                    )
                    self.assertIn("BaO + H2O = Ba(OH)2", answer)
                else:
                    self.assertNotIn("2Na + 2H2O", answer)
                self.assertIn(
                    "уравнение его получения не приводится", answer
                )
                rule_ids = {
                    step["source"].get("rule_id")
                    for step in derivation_obj["steps"]
                    if step["source"].get("type") == "rule"
                }
                self.assertIn("RuleSaltAlkaliReaction", rule_ids)
                self.assertTrue(
                    any(
                        step["kind"] == "computation"
                        and "CuSO4" in step["statement"]
                        for step in derivation_obj["steps"]
                    )
                )

        for question in (
            "Существует ли основание, содержащее медь?",
            "Какие основания содержат медь?",
        ):
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                derivation_obj = self.assert_proven(result)
                self.assertEqual(
                    derivation_obj["engine"], "base_preparation_fast_path"
                )
                self.assertEqual(result["pages"], [92, 106])
                self.assertEqual(result["answer_basis"], "цитата учебника")
                self.assertIn("гидроксид меди(I) CuOH", result["answer"])
                self.assertIn("гидроксид меди(II) Cu(OH)2", result["answer"])
                self.assertNotIn("CuSO4", result["answer"])

        general = fast_path.try_fast_answer("Как получают основания?")
        self.assertIsNotNone(general)
        self.assertEqual(
            general["derivation"]["engine"], "base_preparation_fast_path"
        )
        self.assertEqual(general["pages"], [107])
        self.assertIn("2KOH + FeCl2 = Fe(OH)2 + 2KCl", general["answer"])
        self.assertIn("CuSO4 + 2KOH = Cu(OH)2 + K2SO4", general["answer"])
        self.assertIn("2Na + 2H2O = 2NaOH + H2", general["answer"])
        self.assert_proven(general)

    def test_base_preparation_fast_path_for_single_copper_hydroxides(self):
        cu2 = fast_path.try_fast_answer("Как получить гидроксид меди(II)?")
        self.assertIsNotNone(cu2)
        self.assertEqual(
            cu2["derivation"]["engine"], "base_preparation_fast_path"
        )
        self.assertEqual(cu2["pages"], [92, 106, 107])
        self.assertIn("Гидроксид меди(II) Cu(OH)2", cu2["answer"])
        self.assertIn("CuSO4 + 2NaOH = Cu(OH)2 + Na2SO4", cu2["answer"])
        self.assertNotIn("CuOH,", cu2["answer"])
        self.assert_proven(cu2)

        cu1 = fast_path.try_fast_answer("Как получить гидроксид меди(I)?")
        self.assertIsNotNone(cu1)
        self.assertEqual(
            cu1["derivation"]["engine"], "base_preparation_fast_path"
        )
        self.assertEqual(cu1["pages"], [92, 106, 107])
        self.assertIn("Гидроксид меди(I) CuOH", cu1["answer"])
        self.assertIn(
            "уравнение получения не приводится", cu1["answer"]
        )
        self.assertNotIn("CuSO4 + 2NaOH", cu1["answer"])
        self.assert_proven(cu1)

        cuo_water = fast_path.try_fast_answer(
            "Как получить гидроксид меди(II) из оксида меди(II) и воды"
        )
        self.assertIsNotNone(cuo_water)
        self.assertEqual(
            cuo_water["derivation"]["engine"], "base_preparation_fast_path"
        )
        self.assertEqual(cuo_water["pages"], [92, 102, 106, 107])
        self.assertIn(
            "нельзя получить из оксида меди(II) и воды",
            cuo_water["answer"],
        )
        self.assertIn("CuO с водой не реагирует", cuo_water["answer"])
        self.assertIn("CuSO4 + 2NaOH = Cu(OH)2 + Na2SO4", cuo_water["answer"])
        self.assertNotIn("CuO + H2O = Cu(OH)2", cuo_water["answer"])
        self.assert_proven(cuo_water)

        formula_cu1 = fast_path.try_fast_answer(
            "Какая формула гидроксида меди(I)?"
        )
        self.assertIsNotNone(formula_cu1)
        self.assertIn("CuOH", formula_cu1["answer"])
        self.assert_proven(formula_cu1)
        formula_cu2 = fast_path.try_fast_answer(
            "Какая формула гидроксида меди(II)?"
        )
        self.assertIsNotNone(formula_cu2)
        self.assertIn("Cu(OH)2", formula_cu2["answer"])
        self.assert_proven(formula_cu2)

    def test_synthesis_fast_path_for_slaked_lime(self):
        for question in (
            "Показать формулы получения гашёной извести из негашёной?",
            "Как получить гашёную известь из негашёной извести?",
        ):
            with self.subTest(question=question):
                result = fast_path.try_fast_answer(question)
                self.assertIsNotNone(result)
                self.assertEqual(
                    result["derivation"]["engine"], "synthesis_fast_path"
                )
                self.assertIn("CaO + H2O = Ca(OH)2", result["answer"])
                self.assertEqual(result["pages"], [91])
                self.assertEqual(result["zommer_pages"], [])
                self.assert_proven(result)

        formula = fast_path.try_fast_answer("Какая формула гашёной извести?")
        self.assertIsNotNone(formula)
        self.assertIn("Ca(OH)2", formula["answer"])
        self.assert_proven(formula)

        for question in (
            "Получение гашёной извести из железа",
            "Получение гашёной извести из воды",
        ):
            with self.subTest(question=question):
                self.assertIsNone(fast_path.try_fast_answer(question))

    def test_base_fast_path_guards_against_unrelated_questions(self):
        for question in (
            "Существует ли вещество, содержащее медь? Показать формулы.",
            "Существует ли основание, содержащее железо?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(fast_path.try_fast_answer(question))

        copper = fast_path.try_fast_answer("Какая формула меди?")
        self.assertIsNotNone(copper)
        self.assertIn("Cu", copper["answer"])
        self.assert_proven(copper)

    def test_all_ontology_rules_have_executable_mapping(self):
        ontology = ontology_module.load_ontology(ONTOLOGY_PATH)
        expected = {entry.local_name for entry in ontology.rules}
        self.assertEqual(set(fast_path.RULE_IMPLEMENTATIONS), expected)
        for rule, names in fast_path.RULE_IMPLEMENTATIONS.items():
            for name in (part.strip() for part in names.split(",")):
                self.assertTrue(
                    callable(getattr(fast_path, name, None)),
                    f"{rule}: missing implementation {name}",
                )

    def test_rule_fast_paths_for_bond_type_and_oxidation_state(self):
        bond = fast_path.try_fast_answer("Какой тип химической связи в NaCl?")
        self.assertIsNotNone(bond)
        self.assertIn("Ионная связь", bond["answer"])
        self.assertIn("2,1", bond["answer"])
        self.assertEqual(bond["zommer_pages"], [57])
        bond_derivation = self.assert_proven(bond)
        self.assertEqual(bond_derivation["engine"], "rule_fast_path")
        self.assertTrue(
            any(step["kind"] == "rule" for step in bond_derivation["steps"])
        )
        self.assertTrue(
            any(
                step["kind"] == "computation"
                for step in bond_derivation["steps"]
            )
        )
        covalent = fast_path.try_fast_answer("Какой тип химической связи в HCl?")
        self.assertIsNotNone(covalent)
        self.assertIn("Атомная (ковалентная) связь", covalent["answer"])

        oxidation = fast_path.try_fast_answer(
            "Определите степень окисления серы в H2SO4"
        )
        self.assertIsNotNone(oxidation)
        self.assertIn("+6", oxidation["answer"])
        self.assertEqual(oxidation["zommer_pages"], [60])
        self.assert_proven(oxidation)

        nitrogen = fast_path.try_fast_answer(
            "Какова степень окисления азота в HNO3?"
        )
        self.assertIsNotNone(nitrogen)
        self.assertIn("+5", nitrogen["answer"])
        self.assert_proven(nitrogen)

    def test_rule_fast_paths_for_valence_and_ion_charge(self):
        valence = fast_path.try_fast_answer(
            "Какова валентность кислорода в воде?"
        )
        self.assertIsNotNone(valence)
        self.assertIn("равна 2", valence["answer"])
        self.assertEqual(valence["zommer_pages"], [59])
        valence_derivation = self.assert_proven(valence)
        self.assertTrue(
            any(
                step["kind"] == "computation"
                and "v(O) = 2" in step["statement"]
                for step in valence_derivation["steps"]
            )
        )
        sulfur = fast_path.try_fast_answer("Какова валентность серы в SO3?")
        self.assertIsNotNone(sulfur)
        self.assertIn("равна 6", sulfur["answer"])
        self.assert_proven(sulfur)

        sodium = fast_path.try_fast_answer("Какой заряд иона натрия?")
        self.assertIsNotNone(sodium)
        self.assertIn("+1", sodium["answer"])
        self.assertIn("(Na+)", sodium["answer"])
        self.assertEqual(sodium["zommer_pages"], [60])
        self.assert_proven(sodium)
        chlorine = fast_path.try_fast_answer("Заряд иона хлора?")
        self.assertIsNotNone(chlorine)
        self.assertIn("−1", chlorine["answer"])
        self.assertIn("(Cl−)", chlorine["answer"])
        self.assert_proven(chlorine)
        calcium = fast_path.try_fast_answer("Заряд иона кальция?")
        self.assertIsNotNone(calcium)
        self.assertIn("+2", calcium["answer"])
        self.assertIn("(Ca2+)", calcium["answer"])
        self.assert_proven(calcium)

    def test_rule_fast_path_accepts_single_book_evidence(self):
        text = ONTOLOGY_PATH.read_text(encoding="utf-8")
        start = text.index(":RuleElectronegativityBondType rdf:type")
        end = text.index("\n\n", start)
        block = text[start:end]
        lines = [
            line
            for line in block.splitlines()
            if ":zommerPage" not in line and ":zommerQuote" not in line
        ]
        self.assertLess(len(lines), len(block.splitlines()))
        modified = text[:start] + "\n".join(lines) + text[end:]
        with tempfile.TemporaryDirectory() as temp_dir:
            ontology_path = Path(temp_dir) / "химия2.ttl"
            ontology_path.write_text(modified, encoding="utf-8")
            ontology_module.clear_cache()
            self.assertEqual(
                ontology_module.validate_ontology_file(ontology_path), []
            )
            result = fast_path.try_fast_answer(
                "Какой тип химической связи в NaCl?",
                ontology_path=ontology_path,
                wiki_path=WIKI_PATH,
            )
            derivation_obj = self.assert_proven(result)
            sources = [step["source"] for step in derivation_obj["steps"]]
            self.assertTrue(
                any(
                    source.get("type") == "textbook"
                    and source.get("page") == 158
                    for source in sources
                )
            )
            self.assertFalse(
                any(source.get("type") == "zommer" for source in sources)
            )
            rule_source = next(
                source for source in sources if source.get("type") == "rule"
            )
            self.assertEqual(rule_source["textbook_page"], 158)
            self.assertNotIn("zommer_page", rule_source)
            self.assertEqual(result["zommer_pages"], [])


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
        self.assertEqual(result["sources"][0]["source_type"], "textbook")
        self.assertTrue(
            any(
                item["source_type"] == "zommer" and item["page"] == 28
                for item in result["sources"]
            )
        )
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
        self.assertTrue(
            any(
                item["url"] == "/zommer/page/28"
                for item in enriched["sources"]
            )
        )
        self.assertEqual(enriched["zommer_page_links"][0]["url"], "/zommer/page/28")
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
            error_log = Path(temp_dir) / "errors.jsonl"
            config = web_app.WebConfig(
                external_llm_path=Path(temp_dir) / "missing.json",
                error_log_path=error_log,
            )
            before = web_app.fast_path_metrics()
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
            after = web_app.fast_path_metrics()
            log_text = error_log.read_text(encoding="utf-8")
        load_embeddings.assert_called_once()
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "deterministic")
        self.assertEqual(result["llm_backend"], "none")
        self.assertTrue(result["fallback"])
        self.assertIn("не настроена", result["llm_error"])
        self.assertIn(ATOM_DEFINITION, result["answer"])
        self.assertTrue(result["fast_path_fallback"])
        self.assertEqual(result["fast_path_error_type"], "RuntimeError")
        self.assertEqual(
            after["fallback_error"], before["fallback_error"] + 1
        )
        self.assertIn('"source": "fast_path"', log_text)
        self.assertIn("RuntimeError: fast path failed", log_text)

    def test_web_fast_path_marks_answer_basis_and_ontology_relevance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = web_app.WebConfig(
                wiki_path=WIKI_PATH,
                ontology_path=ONTOLOGY_PATH,
                external_llm_path=Path(temp_dir) / "missing.json",
                error_log_path=Path(temp_dir) / "errors.jsonl",
            )
            result = web_app.local_rag_question(
                "Напиши реакцию получения серной кислоты из серы, кислорода и воды?",
                config=config,
            )
        self.assertEqual(result["backend"], "fast_path")
        self.assertEqual(
            result["answer_basis"], "вывод по правилу и указанным источникам"
        )
        self.assertEqual(result["pages"], [91])
        self.assertEqual(result["zommer_pages"], [160, 161, 251])
        self.assertTrue(
            any(
                item["source_type"] == "zommer" and item["page"] == 160
                for item in result["sources"]
            )
        )
        enriched = web_app.enrich_answer_links(
            result,
            ontology_module.load_ontology(ONTOLOGY_PATH),
            question="Напиши реакцию получения серной кислоты из серы, кислорода и воды?",
        )
        self.assertFalse(enriched["ontology_relevant"])
        asked = web_app.enrich_answer_links(
            result,
            ontology_module.load_ontology(ONTOLOGY_PATH),
            question="Какие понятия онтологии использованы?",
        )
        self.assertTrue(asked["ontology_relevant"])


if __name__ == "__main__":
    unittest.main()
