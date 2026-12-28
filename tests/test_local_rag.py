import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scripts.eval_answers as eval_answers
import scripts.eval_retrieval as eval_retrieval
import scripts.local_rag as rag
import scripts.ontology as ontology_module
import scripts.text_processing as text_processing
import scripts.wiki as wiki


FAKE_MODEL_SHA256 = hashlib.sha256(b"x").hexdigest()
ATOM_URI = "http://example.org/chemistry#Atom"
ATOM_QUESTION = "Что такое атом?"
ATOM_DEFINITION = (
    "Атом — это наименьшая электронейтральная частица вещества, "
    "состоящая из ядра и электронной оболочки."
)
COMPLEX_SALT_QUESTION = (
    "Какое соединение образуется при взаимодействии натрия с хлором, "
    "к какому классу веществ оно относится, как называется эта соль в быту "
    "и на какой странице учебника приведена её формула?"
)


class FakeLlama:
    def __init__(self, responses, **kwargs):
        self.responses = list(responses)
        self.calls = []
        self.kwargs = kwargs

    def create_chat_completion(self, *, messages, **kwargs):
        self.calls.append(messages)
        content = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return {"choices": [{"message": {"content": content}}]}


def make_chunks(count=5, dense_score=0.9):
    chunks = []
    for page in range(1, count + 1):
        text = ATOM_DEFINITION if page == 1 else f"Фрагмент {page}."
        chunks.append(
            {
                "page": page,
                "chunk_id": f"chunk-{page}",
                "text": text,
                "dense_score": dense_score,
            }
        )
    return chunks


def make_wiki_chunk():
    return {
        "page": 133,
        "source_pages": [133],
        "chunk_id": "wiki:atom",
        "source_type": "wiki",
        "text": ATOM_DEFINITION,
        "quotes": [{"text": ATOM_DEFINITION, "page": 133}],
        "ontology_uris": [ATOM_URI],
        "dense_score": 0.0,
    }


CHLORINE_OXIDES_QUESTION = (
    "запишите четыре формулы оксидов хлора — бинарных соединений хлора "
    "с кислородом"
)


def make_question_answer_wiki_chunk():
    ontology = ontology_module.load_ontology()
    matches = wiki.match_verified_question_answers(
        CHLORINE_OXIDES_QUESTION, ontology
    )
    return wiki.question_answer_to_context_item(
        matches[0]["question"], matches[0]["answer"]
    )


def evidence_json(status="answered", quotes=None, reason=""):
    if quotes is None:
        quotes = [{"text": "Фрагмент 1", "page": 1}]
    return json.dumps(
        {"status": status, "quotes": quotes, "reason": reason},
        ensure_ascii=False,
    )


def answer_json(
    status="answered",
    definition="",
    answer="Ответ.",
    explanation="",
    pages=(1,),
):
    return json.dumps(
        {
            "status": status,
            "definition": definition,
            "answer": answer,
            "explanation": explanation,
            "pages": list(pages),
        },
        ensure_ascii=False,
    )


def patched_model_context(test_case, responses):
    fake = {}

    def llama_factory(**kwargs):
        fake["llama"] = FakeLlama(responses, **kwargs)
        return fake["llama"]

    temp_dir = tempfile.TemporaryDirectory()
    test_case.addCleanup(temp_dir.cleanup)
    model_path = Path(temp_dir.name) / "model.gguf"
    model_path.write_bytes(b"x")
    context = (
        patch.object(rag, "LLM_PATH", model_path),
        patch.object(rag, "LLM_EXPECTED_SIZE", 1),
        patch.object(rag, "LLM_SHA256", FAKE_MODEL_SHA256),
        patch.object(rag, "Llama", llama_factory),
    )
    return context, fake


class LocalRagTests(unittest.TestCase):
    def test_answer_rejects_more_than_five_chunks(self):
        chunks = make_chunks(6)
        with self.assertRaisesRegex(ValueError, "one to five"):
            rag.answer(ATOM_QUESTION, chunks)

    def test_answer_prompt_contains_at_most_five_chunks(self):
        context, fake = patched_model_context(self, [answer_json()])
        with context[0], context[1], context[2], context[3]:
            result = rag.answer(ATOM_QUESTION, make_chunks(5))

        self.assertIn("Ответ.", result)
        self.assertIn("Цитаты:", result)
        self.assertIn("Источники: учебник, с. 1.", result)
        llama = fake["llama"]
        self.assertEqual(len(llama.calls), 1)
        answer_prompt = llama.calls[0][1]["content"]
        self.assertEqual(answer_prompt.count("[Фрагмент "), 5)
        self.assertIn("JSON", llama.calls[0][0]["content"])
        self.assertIn("Проверенные цитаты", answer_prompt)
        self.assertIn(ATOM_DEFINITION, answer_prompt)

    def test_answer_insufficient_context_has_no_sources(self):
        context, fake = patched_model_context(self, [answer_json()])
        with context[0], context[1], context[2], context[3]:
            result = rag.answer("Что такое энтальпия?", make_chunks(5))

        self.assertEqual(result, rag.REFUSAL_TEXT)
        self.assertNotIn("Источники", result)
        self.assertNotIn("llama", fake)

    def test_answer_refuses_low_dense_score_without_loading_llm(self):
        def unexpected_llama(**kwargs):
            raise AssertionError("LLM must not be loaded for low relevance")

        with patch.object(rag, "Llama", unexpected_llama):
            result = rag.answer(
                ATOM_QUESTION, make_chunks(dense_score=rag.MIN_DENSE_SCORE - 0.1)
            )
        self.assertEqual(result, rag.REFUSAL_TEXT)
        self.assertNotIn("Источники", result)

    def test_answer_retries_once_after_invalid_citation(self):
        context, fake = patched_model_context(
            self,
            [answer_json(pages=(99,)), answer_json(pages=(1,))],
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.answer(ATOM_QUESTION, make_chunks(5))

        self.assertIn("Источники: учебник, с. 1.", result)
        self.assertEqual(len(fake["llama"].calls), 2)

    def test_answer_uses_evidence_pages_even_if_model_cites_other_pages(self):
        context, fake = patched_model_context(
            self,
            [answer_json(pages=(2,))],
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.answer(ATOM_QUESTION, make_chunks(5))

        self.assertIn("Источники: учебник, с. 1.", result)
        self.assertNotIn("с. 2.", result)
        self.assertEqual(len(fake["llama"].calls), 1)

    def test_answer_uses_wiki_quote_and_keeps_five_fragments(self):
        chunks = [make_wiki_chunk()] + make_chunks(4)
        context, fake = patched_model_context(
            self, [answer_json(pages=(133,))]
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.answer(ATOM_QUESTION, chunks)

        self.assertIn("Источники: учебник, с. 133.", result)
        llama = fake["llama"]
        self.assertEqual(len(llama.calls), 1)
        answer_prompt = llama.calls[0][1]["content"]
        self.assertEqual(answer_prompt.count("[Фрагмент "), 5)
        self.assertIn("тип wiki", answer_prompt)
        self.assertIn(f"«{ATOM_DEFINITION}» (страница 133)", answer_prompt)

    def test_answer_uses_verified_question_answer_card_deterministically(self):
        qa_chunk = make_question_answer_wiki_chunk()
        result = rag.generate_answer(
            CHLORINE_OXIDES_QUESTION,
            [qa_chunk],
            llm=None,
            allow_local_llm=False,
            ontology=ontology_module.load_ontology(),
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "deterministic")
        self.assertIn("Cl2O", result["answer"])
        self.assertIn("Cl2O7", result["answer"])
        self.assertEqual(result["pages"], [43])
        self.assertIn(qa_chunk["quotes"][0]["text"], result["formatted"])
        self.assertIn("Cl2O", result["formatted"])

    def test_answer_falls_back_to_verified_question_answer_if_llm_refuses(self):
        chunks = [make_question_answer_wiki_chunk()] + make_chunks(4)
        context, fake = patched_model_context(
            self,
            [
                answer_json(
                    status="insufficient_context",
                    answer="Недостаточно данных.",
                    pages=(),
                )
            ],
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.generate_answer(CHLORINE_OXIDES_QUESTION, chunks)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "deterministic")
        self.assertTrue(result["fallback"])
        self.assertIn("Cl2O", result["answer"])
        self.assertEqual(result["pages"], [43])
        prompt = fake["llama"].calls[0][1]["content"]
        self.assertIn("Проверенный ответ Wiki-карточки", prompt)
        self.assertIn("Cl2O", prompt)
        self.assertIn("тип wiki", prompt)

    def test_retrieve_context_uses_verified_question_answer_card(self):
        with patch.object(rag, "retrieve", return_value=make_chunks(5)):
            items = rag.retrieve_context(
                CHLORINE_OXIDES_QUESTION,
                model=None,
                ontology=ontology_module.load_ontology(),
                use_wiki=True,
            )
        self.assertEqual(len(items), rag.LLM_MAX_CHUNKS)
        self.assertEqual(items[0]["chunk_id"], "wiki:answer-08-01")
        self.assertEqual(items[0]["wiki_card_id"], "answer-08-01")
        self.assertIn("Cl2O", items[0]["heading"] + items[0]["text"])

    def test_select_evidence_quotes_uses_verified_question_answer_card(self):
        chunks = [make_question_answer_wiki_chunk()] + make_chunks(4)
        evidence = rag.select_evidence_quotes(
            CHLORINE_OXIDES_QUESTION,
            chunks,
            ontology=ontology_module.load_ontology(),
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["chunk_id"], "wiki:answer-08-01")
        self.assertEqual(evidence["quotes"][0]["page"], 43)
        self.assertEqual(
            evidence["verified_wiki_answer"]["card_id"], "answer-08-01"
        )
        self.assertIn("Cl2O", evidence["verified_wiki_answer"]["answer"])

    def test_answer_drops_competing_acid_chunk_from_prompt(self):
        chunks = [
            {
                "page": 76,
                "chunk_id": "chunk-76",
                "text": (
                    "Серная кислота — одна из самых сильных кислот. "
                    "Серная кислота прекрасно растворяется в воде."
                ),
                "dense_score": 0.9,
            },
            {
                "page": 91,
                "chunk_id": "chunk-91",
                "text": (
                    "Так, с оксидами серы она образует сернистую и серную кислоты: "
                    "SO2 + H2O = H2SO3."
                ),
                "dense_score": 0.9,
            },
        ]
        context, fake = patched_model_context(
            self,
            [
                answer_json(
                    definition="Серная кислота — одна из самых сильных кислот.",
                    answer="Серная кислота — одна из самых сильных кислот.",
                    pages=(76,),
                )
            ],
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.generate_answer("Что такое серная кислота?", chunks)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["pages"], [76])
        prompt = fake["llama"].calls[0][1]["content"]
        self.assertIn("Серная кислота — одна из самых сильных кислот.", prompt)
        self.assertNotIn("сернистую", prompt)
        self.assertNotIn("H2SO3", prompt)

    def test_answer_falls_back_to_validated_quotes_after_invalid_json(self):
        context, _fake = patched_model_context(
            self, ["не JSON", "всё ещё не JSON"]
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.generate_answer(ATOM_QUESTION, make_chunks(5))
        self.assertEqual(result["status"], "answered")
        self.assertIn(ATOM_DEFINITION, result["answer"])
        self.assertEqual(result["pages"], [1])

    def test_answer_falls_back_when_model_cites_unknown_pages(self):
        context, fake = patched_model_context(
            self,
            [answer_json(pages=(78, 79)), answer_json(pages=(78, 79))],
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.generate_answer(ATOM_QUESTION, make_chunks(5))
        self.assertEqual(result["status"], "answered")
        self.assertIn(ATOM_DEFINITION, result["answer"])
        self.assertEqual(result["pages"], [1])
        self.assertEqual(len(fake["llama"].calls), 2)

    def test_answer_rejects_wrong_model_sha256(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.gguf"
            model_path.write_bytes(b"x")
            with (
                patch.object(rag, "LLM_PATH", model_path),
                patch.object(rag, "LLM_EXPECTED_SIZE", 1),
                patch.object(rag, "LLM_SHA256", "0" * 64),
            ):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    rag.answer(ATOM_QUESTION, make_chunks(5))

    def test_answer_rejects_oversized_context(self):
        chunks = make_chunks(5)
        chunks[0]["text"] = "а" * (rag.MAX_CHUNK_CONTEXT_CHARS + 1)
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.gguf"
            model_path.write_bytes(b"x")
            with (
                patch.object(rag, "LLM_PATH", model_path),
                patch.object(rag, "LLM_EXPECTED_SIZE", 1),
                patch.object(rag, "LLM_SHA256", FAKE_MODEL_SHA256),
            ):
                with self.assertRaisesRegex(ValueError, "context size limit"):
                    rag.answer(ATOM_QUESTION, chunks)


class ValidationTests(unittest.TestCase):
    def test_validate_payloads_accepts_consistent_payload_and_rejects_mismatch(self):
        payload = rag.make_payload(
            "текст", 1, 0, "source-sha", "query-sig", "index-sig", "ocr-fp"
        )
        rag.validate_payloads([payload], "query-sig", "index-sig")
        with self.assertRaisesRegex(RuntimeError, "query signature"):
            rag.validate_payloads([payload], "wrong-query", "index-sig")
        with self.assertRaisesRegex(RuntimeError, "Index signature"):
            rag.validate_payloads([payload], "query-sig", "wrong-index")

    def test_validate_payloads_rejects_missing_field(self):
        payload = rag.make_payload(
            "текст", 1, 0, "source-sha", "query-sig", "index-sig", "ocr-fp"
        )
        del payload["text"]
        with self.assertRaisesRegex(RuntimeError, "missing payload fields"):
            rag.validate_payloads([payload])

    def test_validate_payloads_rejects_unknown_ontology_uri(self):
        payload = rag.make_payload(
            "текст",
            1,
            0,
            "source-sha",
            "query-sig",
            "index-sig",
            "ocr-fp",
            ontology_uris=["http://example.org/chemistry#NotARealConcept"],
        )
        with self.assertRaisesRegex(RuntimeError, "absent from RDF graph"):
            rag.validate_payloads([payload])

    def test_active_collection_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "active_collection.json"
            with patch.object(rag, "ACTIVE_COLLECTION_FILE", manifest_path):
                self.assertIsNone(rag.read_active_collection())
                rag.write_active_collection("collection-v2", "i", "q", "s")
                manifest = rag.read_active_collection()
        self.assertEqual(manifest["collection"], "collection-v2")
        self.assertEqual(manifest["index_signature"], "i")
        self.assertEqual(manifest["query_signature"], "q")
        self.assertEqual(manifest["source_sha256"], "s")

    def test_baseline_check_detects_source_and_config_mismatch(self):
        results = {
            "overall": {
                mode: {
                    "hit_rate_at_5": 1.0,
                    "mrr_at_10": 1.0,
                    "chunk_hit_rate_at_5": 1.0,
                    "chunk_mrr_at_10": 1.0,
                }
                for mode in eval_retrieval.MODES
            },
            "formula": {
                mode: {"formula_hit_at_5": 1.0, "formula_top1": 1.0}
                for mode in eval_retrieval.MODES
            },
        }
        baseline = {
            "question_set": {"sha256": "dataset-sha"},
            "source": {"sha256": "old-source-sha"},
            "index": {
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
            },
            "metrics": {},
        }
        problems = eval_retrieval.compare_with_baseline(
            results, baseline, "dataset-sha", "new-source-sha"
        )
        self.assertTrue(any("source.sha256" in problem for problem in problems))
        problems = eval_retrieval.compare_with_baseline(
            results, baseline, "other-dataset", "old-source-sha"
        )
        self.assertTrue(
            any("question_set.sha256" in problem for problem in problems)
        )


class TextProcessingTests(unittest.TestCase):
    def test_clean_ocr_joins_hyphenation_and_fixes_formulas(self):
        raw = (
            "электронейтраль-\n"
            "ными частицами.\n\n"
            "< noisy >\n\n"
            "§ 5. АТОМ\n\n"
            "H2S04 и 2H,0 = O.T + 2H,0"
        )
        cleaned = text_processing.clean_ocr_text(raw)
        self.assertIn("электронейтральными", cleaned)
        self.assertIn("H2SO4", cleaned)
        self.assertIn("2H2O2 = O2↑ + 2H2O", cleaned)
        self.assertIn("§ 5. АТОМ", cleaned)
        self.assertNotIn("< noisy >", cleaned)

    def test_formula_normalization_does_not_corrupt_prose(self):
        self.assertEqual(
            text_processing.canonicalize_formulas("с атомом и водой"),
            "с атомом и водой",
        )
        self.assertEqual(
            text_processing.canonicalize_formulas("СаО и H2S04 и Н25О4"),
            "CaO и H2SO4 и H2SO4",
        )

    def test_formula_normalization_repairs_cyrillic_naoh(self):
        cleaned = text_processing.canonicalize_formulas(
            "с одновалентным натрием — одна: МаОН)."
        )
        self.assertIn("NaOH", cleaned)
        self.assertNotIn("МаОН", cleaned)

    def test_clean_ocr_recovers_phosphorus_combustion_equation(self):
        raw = (
            "и запишем коэффициенты соответственно перед формулами кислорода и фос-\n"
            "форного ангидрида РоОх:\n\n"
            "Число атомов кислорода в левой и правой частях схемы реакции стало "
            "одинаковым."
        )
        cleaned = text_processing.clean_ocr_text(raw)
        self.assertIn("4P + 5O2 = 2P2O5", cleaned)

    def test_clean_ocr_fixes_page_73_hydrogen_combustion(self):
        raw = "Водород горит в кислороде: 2H» + Og = 2H,0 (рис. 56)."
        cleaned = text_processing.clean_ocr_text(raw)
        self.assertIn("2H2 + O2 = 2H2O", cleaned)
        self.assertNotIn("2H»", cleaned)

    def test_clean_ocr_fixes_page_73_hydrogen_sulfur_and_copper_equations(self):
        raw = (
            "образуя ядовитый газ — сероводород:\n\n"
            "Hy, +S= HST Puc. 56.\n\n"
            "Водород способен восстанавливать металлы из их оксидов, например:\n\n"
            "Применение водорода. Водород — важнейшее химическое вещество."
        )
        cleaned = text_processing.clean_ocr_text(raw)
        self.assertIn("H2 + S = H2S↑", cleaned)
        self.assertIn("H2 + CuO = Cu + H2O", cleaned)
        self.assertNotIn("Hy,", cleaned)
        self.assertNotIn("HST", cleaned)

    def test_tokenize_ru_lemmatizes_and_normalizes(self):
        tokens = text_processing.tokenize_ru("Что такое валентность? H2S04")
        self.assertIn("валентность", tokens)
        self.assertIn("h2so4", tokens)
        atoms = text_processing.tokenize_ru("атомы атомов")
        self.assertEqual(atoms, ["атом", "атом"])

    def test_formula_normalization_preserves_russian_prose_and_roman_numerals(self):
        prose = "Он, она, они, оно, по, об, ВЫВОДЫ, ДОЛЕЙ"
        self.assertEqual(text_processing.canonicalize_formulas(prose), prose)
        numerals = "валентность II и IV, группа I"
        self.assertEqual(
            text_processing.canonicalize_formulas(numerals), numerals
        )

    def test_formula_normalization_keeps_prefixed_variables_and_ambiguous_tokens(self):
        value = "M(NO), m(H2SO4), ClO3, 2H2SO4"
        self.assertEqual(text_processing.canonicalize_formulas(value), value)

    def test_prose_ocr_fixes_distinguish_list_markers_and_figure_references(self):
        self.assertEqual(
            text_processing.canonicalize_formulas("6) H2SO4; 6) NaOH"),
            "б) H2SO4; б) NaOH",
        )
        self.assertEqual(
            text_processing.canonicalize_formulas("(рис. 6) и (табл. 6)"),
            "(рис. 6) и (табл. 6)",
        )
        self.assertEqual(
            text_processing.canonicalize_formulas("(рис. 61, 6)"),
            "(рис. 61, б)",
        )
        self.assertEqual(
            text_processing.canonicalize_formulas("Реакции (а) и (6)"),
            "Реакции (а) и (б)",
        )

    def test_formula_normalization_repairs_common_ocr_chemical_variants(self):
        cases = {
            "H2S04 и Н25О4 и H,S04 и H2SO,": "H2SO4 и H2SO4 и H2SO4 и H2SO4",
            "Сион и Cu(OH)2": "CuOH и Cu(OH)2",
            "AgsSO, и PbSO, и CaSO,": "Ag2SO4 и PbSO4 и CaSO4",
            "Са(СЮ)>": "Ca(ClO)2",
            "Sid и Het": "SiO2 и H2↑",
            "Силикат Na ,SiO3": "Силикат Na2SiO3",
            "P2O5 + Но > H3PO4": "P2O5 + 3H2O = 2H3PO4",
            "H2SiO3 = 8102": "H2SiO3 = SiO2",
            "H,Si03 и МпО2 и Ре2Оз": "H2SiO3 и MnO2 и Fe2O3",
            "Ма25 и KeSO4 и HeSO4 и HoSO4": "Na2S и K2SO4 и H2SO4 и H2SO4",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(
                    text_processing.canonicalize_formulas(raw), expected
                )

    def test_prose_ocr_fixes_restore_prepositions_and_roman_valences(self):
        self.assertEqual(
            text_processing.apply_prose_ocr_fixes("P этом Ba открыли"),
            "При этом Вы открыли",
        )
        self.assertEqual(
            text_processing.canonicalize_formulas(
                "оксид меди(!) (минерал куприт)"
            ),
            "оксид меди(I) (минерал куприт)",
        )
        self.assertEqual(
            text_processing.canonicalize_formulas(
                "меди(!) и железа(!) Ее(ОН)з"
            ),
            "меди(II) и железа(III) Fe(OH)3",
        )

    def test_split_page_structured_joins_lines_without_newlines(self):
        class WordTokenizer:
            def encode(self, text):
                return text.split()

        text = (
            "§ 6. ХИМИЧЕСКИЕ ФОРМУЛЫ\n\n"
            "Первая строка\nвторая строка.\n\n"
            "Вторая часть\nабзаца."
        )
        chunks = rag.split_page_structured(text, WordTokenizer())
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk["heading"], "§ 6. ХИМИЧЕСКИЕ ФОРМУЛЫ")
        self.assertNotIn("\n", chunk["text"])
        self.assertEqual(
            chunk["text"],
            "Первая строка вторая строка. Вторая часть абзаца.",
        )

    def test_tokenize_ru_keeps_alkali_noun_in_oblique_forms(self):
        self.assertEqual(
            text_processing.tokenize_ru("щёлочи щелочи щёлочью щелочами"),
            ["щелочь", "щелочь", "щелочь", "щелочь"],
        )


class OntologyTests(unittest.TestCase):
    def test_load_and_expand(self):
        ontology = ontology_module.load_ontology()
        self.assertIn(ATOM_URI, ontology.by_uri)
        expansion = ontology.expand_query("Что такое атом?")
        self.assertIn(ATOM_URI, expansion["uris"])
        self.assertIn(ATOM_URI, ontology.link_text("Атом — это частица вещества."))

    def test_compound_inference_requires_formation_context(self):
        ontology = ontology_module.load_ontology()

        comparison = ontology.expand_query("Сравни натрий и хлор")
        formation = ontology.expand_query("Какое соединение образуется из натрия и хлора?")

        self.assertEqual(comparison["inferred_uris"], [])
        self.assertGreater(len(formation["inferred_uris"]), 0)

    def test_juxtaposed_element_pair_infers_compound(self):
        ontology = ontology_module.load_ontology()

        juxtaposed = ontology.expand_query("натрий хлор")
        separate = ontology.expand_query("натрий и хлор")

        self.assertIn("http://example.org/chemistry#NaCl", juxtaposed["inferred_uris"])
        self.assertEqual(separate["inferred_uris"], [])

    def test_validate_uris_filters_unknown(self):
        unknown = "http://example.org/chemistry#NotARealConcept"
        self.assertEqual(
            ontology_module.validate_ontology_uris([ATOM_URI, unknown]),
            [ATOM_URI],
        )


class RetrievalTests(unittest.TestCase):
    def test_expected_chunks_canonicalize_formula_ocr_variants(self):
        payload = {
            "chunk_id": "naoh-page91",
            "page": 91,
            "text": "Гидроксид натрия имеет формулу NaOH.",
        }
        question = {
            "id": "f26",
            "expected_pages": [91],
            "evidence_terms": ["гидроксид натрия", "МаОН"],
        }

        self.assertEqual(
            eval_retrieval.resolve_expected_chunks(question, [payload]),
            ["naoh-page91"],
        )

    def test_lexical_index_corrects_typo_and_prepares_query(self):
        payload = rag.make_payload(
            "Валентность — это свойство атомов одного химического элемента.",
            42,
            0,
            "source-sha",
            "query-sig",
            "index-sig",
            "ocr-fp",
        )
        payloads = [
            payload,
            rag.make_payload(
                "Кислоты — это сложные вещества.",
                75,
                0,
                "source-sha",
                "query-sig",
                "index-sig",
                "ocr-fp",
            ),
            rag.make_payload(
                "Молекулы состоят из атомов.",
                33,
                0,
                "source-sha",
                "query-sig",
                "index-sig",
                "ocr-fp",
            ),
        ]
        lexical_index = rag.build_lexical_index(payloads)
        ontology = ontology_module.load_ontology()
        info = rag.prepare_query("Что такое валентностьь?", lexical_index, ontology)
        self.assertIn("валентность", info["corrected_question"])
        order = rag.bm25_candidates(
            "Что такое валентностьь?",
            payloads,
            lexical_index=lexical_index,
            query_info=info,
            ontology=ontology,
        )
        self.assertEqual(order, [0])

    def test_prepare_query_drops_definition_task_words(self):
        ontology = ontology_module.load_ontology()
        self.assertEqual(rag._query_terms("Определение щёлочи"), ["щелочь"])
        info = rag.prepare_query("Определение щёлочи", None, ontology)
        self.assertEqual(info["bm25_tokens"], ["щелочь"])

    def test_prepare_query_adds_ontology_formula_tokens(self):
        ontology = ontology_module.load_ontology()
        info = rag.prepare_query(
            "Какая химическая формула у гидроксида натрия?", None, ontology
        )
        self.assertIn("naoh", info["bm25_tokens"])
        self.assertIn("NaOH", info["dense_query"])
        self.assertIn("NaOH", info["ontology_formulas"])
        self.assertEqual(info["rerank_query"], info["corrected_question"])
        self.assertTrue(info["formula_focus"])

    def test_prepare_query_uses_content_terms_and_strips_coefficients(self):
        payloads = [
            {
                "chunk_id": "p73",
                "page": 73,
                "chunk_type": "definition",
                "text": "Водород горит в кислороде:\n2H2 + O2 = 2H2O",
            },
            {
                "chunk_id": "p51",
                "page": 51,
                "chunk_type": "formula",
                "text": (
                    "В результате должно получиться следующее химическое "
                    "уравнение: P2O5 + 3H2O = 2H3PO4"
                ),
            },
            {
                "chunk_id": "p86",
                "page": 86,
                "chunk_type": "formula",
                "text": "Запишите уравнение: 2H2O2 = O2↑ + 2H2O",
            },
        ]
        lexical_index = rag.build_lexical_index(payloads)
        ontology = ontology_module.load_ontology()
        info = rag.prepare_query(
            "Написать формулу реакции кислорода и водорода.",
            lexical_index,
            ontology,
        )
        self.assertNotIn("написать", info["bm25_tokens"])
        self.assertNotIn("реакция", info["bm25_tokens"])
        self.assertIn("h2", info["bm25_tokens"])
        order = rag.bm25_candidates(
            "Написать формулу реакции кислорода и водорода.",
            payloads,
            lexical_index=lexical_index,
            query_info=info,
            ontology=ontology,
        )
        self.assertEqual(payloads[order[0]]["page"], 73)

    def test_fuse_rrf_promotes_full_formula_coverage(self):
        payloads = [
            {"chunk_id": "equation", "page": 73, "text": "2H2 + O2 = 2H2O"},
            {"chunk_id": "other", "page": 51, "text": "P2O5 + 3H2O = 2H3PO4"},
        ]
        dense = [
            SimpleNamespace(payload=payloads[1], score=0.9),
            SimpleNamespace(payload=payloads[0], score=0.8),
        ]
        fused = rag.fuse_rrf(
            dense,
            payloads,
            [1, 0],
            dense_weight=4.0,
            bm25_weight=1.0,
            query_formulas=["O2", "H2", "H2O"],
            formula_boost=rag.FORMULA_COVERAGE_BOOST,
        )
        self.assertEqual(fused[0]["chunk_id"], "equation")

    def test_fuse_rrf_weights_dense_higher(self):
        payloads = [
            {"chunk_id": "a", "page": 1, "text": "a"},
            {"chunk_id": "b", "page": 2, "text": "b"},
        ]
        dense = [
            SimpleNamespace(payload=payloads[0], score=0.9),
            SimpleNamespace(payload=payloads[1], score=0.8),
        ]
        lexical_order = [1, 0]
        weighted = rag.fuse_rrf(
            dense, payloads, lexical_order, dense_weight=4.0, bm25_weight=1.0
        )
        balanced = rag.fuse_rrf(
            dense, payloads, lexical_order, dense_weight=1.0, bm25_weight=1.0
        )
        self.assertEqual(weighted[0]["chunk_id"], "a")
        self.assertGreater(weighted[0]["score"], weighted[1]["score"])
        self.assertAlmostEqual(balanced[0]["score"], balanced[1]["score"])

    def test_retrieve_context_caps_five_items_with_wiki_card(self):
        chunks = make_chunks(5)
        with patch.object(rag, "retrieve", return_value=chunks):
            items = rag.retrieve_context(
                "Что такое атом?",
                model=None,
                ontology=ontology_module.load_ontology(),
                use_wiki=True,
            )
        self.assertEqual(len(items), rag.LLM_MAX_CHUNKS)
        self.assertEqual(items[0]["source_type"], "wiki")
        self.assertEqual(items[0]["source_pages"], [133])

    def test_select_evidence_quotes_prefers_verified_wiki_card(self):
        chunks = [make_wiki_chunk()] + make_chunks(4)
        evidence = rag.select_evidence_quotes(ATOM_QUESTION, chunks)
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 133)
        self.assertEqual(evidence["quotes"][0]["chunk_id"], "wiki:atom")
        self.assertEqual(evidence["quotes"][0]["text"], ATOM_DEFINITION)

    def test_select_evidence_quotes_accepts_verified_wiki_card_with_synonym_quote(self):
        chunks = [
            {
                "page": 92,
                "source_pages": [92],
                "chunk_id": "wiki:soda",
                "heading": "Сода",
                "source_type": "wiki",
                "text": (
                    "Гидроксид натрия — это NaOH; его также называют "
                    "едким натром."
                ),
                "quotes": [{"text": "Гидроксид натрия NaOH", "page": 92}],
                "ontology_uris": [],
                "dense_score": 0.0,
            },
            {
                "page": 80,
                "chunk_id": "chunk-80",
                "text": (
                    "Из неё получают соду, хлор, хлороводород, "
                    "гидроксид натрия, металлический натрий."
                ),
                "dense_score": 0.8,
            },
        ]
        evidence = rag.select_evidence_quotes(
            "Что такое сода?",
            chunks,
            ontology=ontology_module.load_ontology(),
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["chunk_id"], "wiki:soda")
        self.assertEqual(evidence["quotes"][0]["page"], 92)
        self.assertEqual(evidence["quotes"][0]["text"], "Гидроксид натрия NaOH")

    def test_select_evidence_quotes_prefers_definition_for_definition_question(self):
        chunks = [
            {
                "page": 106,
                "chunk_id": "chunk-106",
                "chunk_type": "text",
                "text": (
                    "Реакция между щелочью и кислотой называется реакцией "
                    "нейтрализации: Ba(OH)2 + 2HNO3 = Ba(NO3)2 + 2H2O."
                ),
                "dense_score": 0.8,
            },
            {
                "page": 91,
                "chunk_id": "chunk-91",
                "chunk_type": "text",
                "text": (
                    "По растворимости в воде все основания делят на две "
                    "группы: растворимые основания, или щёлочи, и "
                    "нерастворимые основания."
                ),
                "dense_score": 0.8,
            },
        ]
        evidence = rag.select_evidence_quotes(
            "Определение щёлочи",
            chunks,
            ontology=ontology_module.load_ontology(),
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 91)
        self.assertIn("или щёлочи", evidence["quotes"][0]["text"])
        self.assertNotIn(106, [quote["page"] for quote in evidence["quotes"]])

    def test_select_evidence_quotes_prefers_specific_phrase_over_generic_wiki(self):
        acid_quote = (
            "Кислоты — это сложные вещества, состоящие из атомов водорода "
            "и кислотного остатка."
        )
        chunks = [
            {
                "page": 75,
                "source_pages": [75],
                "chunk_id": "wiki:acid",
                "source_type": "wiki",
                "text": acid_quote,
                "quotes": [{"text": acid_quote, "page": 75}],
                "ontology_uris": [],
                "dense_score": 0.0,
            },
            {
                "page": 76,
                "chunk_id": "chunk-76",
                "text": (
                    "Серная кислота — одна из самых сильных кислот. "
                    "Серная кислота прекрасно растворяется в воде."
                ),
                "dense_score": 0.8,
            },
            {
                "page": 91,
                "chunk_id": "chunk-91",
                "text": "Так, с оксидами серы она образует сернистую и серную кислоты.",
                "dense_score": 0.8,
            },
        ]
        evidence = rag.select_evidence_quotes("что такое серная кислота?", chunks)
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 76)
        self.assertIn("Серная кислота", evidence["quotes"][0]["text"])
        self.assertNotEqual(evidence["quotes"][0]["chunk_id"], "wiki:acid")
        self.assertNotIn(91, [quote["page"] for quote in evidence["quotes"]])
        self.assertNotIn("сернист", " ".join(q["text"].lower() for q in evidence["quotes"]))

    def test_select_evidence_quotes_uses_exact_sentence_substring(self):
        chunks = make_chunks(5)
        evidence = rag.select_evidence_quotes(ATOM_QUESTION, chunks)
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 1)
        self.assertEqual(evidence["quotes"][0]["text"], ATOM_DEFINITION)
        self.assertIn(
            evidence["quotes"][0]["text"],
            rag._chunk_text_for_validation(chunks[0]),
        )

    def test_select_evidence_quotes_refuses_without_matching_terms(self):
        evidence = rag.select_evidence_quotes("Что такое энтальпия?", make_chunks(5))
        self.assertEqual(evidence["status"], "insufficient_context")
        self.assertEqual(evidence["quotes"], [])

    def test_select_evidence_quotes_ignores_exercise_sentences(self):
        chunks = make_chunks(5)
        chunks[0]["text"] = (
            "Зная, что плотность воды равна 1 г/мл, рассчитайте объём воды "
            "для приготовления раствора."
        )
        evidence = rag.select_evidence_quotes(
            "Как рассчитать pH раствора?", chunks
        )
        self.assertEqual(evidence["status"], "insufficient_context")
        self.assertEqual(evidence["quotes"], [])

    def test_select_evidence_quotes_tolerates_query_typo(self):
        chunks = make_chunks(5)
        chunks[0]["text"] = (
            "Валентность — это свойство атомов одного химического элемента."
        )
        evidence = rag.select_evidence_quotes(
            "Что такое валентностьь?", chunks
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 1)

    def test_select_evidence_quotes_prefers_complete_equation(self):
        chunks = [
            {
                "page": 51,
                "chunk_id": "chunk-51",
                "text": (
                    "Разделим число на 2 и запишем коэффициенты перед формулами "
                    "кислорода и фосфорного ангидрида: 4P + 5O2 = 2P2O5. "
                    "Число атомов кислорода стало одинаковым."
                ),
            },
            {
                "page": 50,
                "chunk_id": "chunk-50",
                "text": (
                    "Горение фосфора Р + 052 > фосфор кислород. Его называют "
                    "фосфорным ангидридом, в состав входят 2 атома фосфора и "
                    "5 атомов кислорода."
                ),
            },
        ]
        evidence = rag.select_evidence_quotes(
            "Запишите уравнение горения фосфора в кислороде с коэффициентами.",
            chunks,
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 51)
        self.assertIn("4P + 5O2 = 2P2O5", evidence["quotes"][0]["text"])

    def test_select_evidence_quotes_prefers_page_73_over_page_86(self):
        chunks = [
            {
                "page": 73,
                "chunk_id": "chunk-73",
                "chunk_type": "formula",
                "text": (
                    "Водород горит в кислороде: 2H2 + O2 = 2H2O (рис. 56)."
                ),
            },
            {
                "page": 86,
                "chunk_id": "chunk-86",
                "chunk_type": "text",
                "text": (
                    "Запишите уравнение разложения пероксида водорода: "
                    "2H2O2 = O2↑ + 2H2O."
                ),
            },
        ]
        evidence = rag.select_evidence_quotes(
            "Написать формулу реакции кислорода и водорода.", chunks
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 73)
        self.assertIn("2H2 + O2 = 2H2O", evidence["quotes"][0]["text"])
        self.assertNotIn(86, [quote["page"] for quote in evidence["quotes"]])

    def test_select_evidence_quotes_prefers_clean_equation_line(self):
        chunks = [
            {
                "page": 51,
                "chunk_id": "chunk-51",
                "chunk_type": "formula",
                "text": (
                    "В результате должно получиться следующее химическое "
                    "уравнение: P2O5 + 3H2O = 2H3PO4"
                ),
            },
            {
                "page": 73,
                "chunk_id": "chunk-73",
                "chunk_type": "definition",
                "text": (
                    "AMGTOTY модействие водорода с кислородом сопровождается "
                    "выделением большого количества теплоты, а значит, водород "
                    "может использоваться в качестве топлива:\n"
                    "2H2 + O2 = 2H2O\n"
                    "Реакция горения лежит в основе водородной резки и сварки "
                    "металлов (рис. 56)."
                ),
            },
        ]
        evidence = rag.select_evidence_quotes(
            "Написать формулу реакции кислорода и водорода.", chunks
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 73)
        self.assertEqual(evidence["quotes"][0]["text"], "2H2 + O2 = 2H2O")

    def test_split_sentences_keeps_figure_reference(self):
        sentences = rag._split_sentences(
            "Водород горит в кислороде (рис. 56). Далее описан пероксид водорода."
        )
        self.assertEqual(len(sentences), 2)
        self.assertIn("(рис. 56).", sentences[0])
        self.assertIn("пероксид", sentences[1])

    def test_select_evidence_quotes_prefers_salt_page_78(self):
        chunks = [
            {
                "page": 79,
                "chunk_id": "chunk-79",
                "text": "Соли — это сложные вещества, состоящие из ионов металла и кислотного остатка.",
            },
            {
                "page": 78,
                "chunk_id": "chunk-78",
                "text": "Поваренная соль (NaCl) — это хлорид натрия, используемый в быту.",
            },
        ]
        evidence = rag.select_evidence_quotes("Что такое поваренная соль?", chunks)
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 78)
        self.assertIn("Поваренная соль", evidence["quotes"][0]["text"])

    def test_complex_salt_question_uses_inferred_nacl_and_drops_generic_substance(self):
        ontology = ontology_module.load_ontology()
        evidence_query = rag._build_evidence_query(
            COMPLEX_SALT_QUESTION, ontology
        )
        keys = {concept.key for concept in evidence_query.concepts}
        self.assertNotIn(
            f"entry:{ontology_module.CHEM.Substance}", keys
        )
        self.assertIn("element:Na", keys)
        self.assertIn("element:Cl", keys)
        self.assertIn(f"entry:{ontology_module.CHEM.Salt}", keys)
        self.assertEqual(evidence_query.bridges[0].concept.formulas, ("NaCl",))
        self.assertEqual(
            set(evidence_query.bridges[0].element_keys),
            {"element:Na", "element:Cl"},
        )
        self.assertTrue(evidence_query.asks_class)
        self.assertTrue(evidence_query.asks_formula)
        # A question only about the generic concept must keep it.
        generic = rag._build_evidence_query("Что такое вещество?", ontology)
        self.assertEqual(
            {concept.key for concept in generic.concepts},
            {f"entry:{ontology_module.CHEM.Substance}"},
        )

    def test_select_evidence_quotes_answers_complex_salt_question_on_page_78(self):
        chunks = [
            {
                "page": 79,
                "chunk_id": "chunk-79",
                "chunk_type": "text",
                "text": (
                    "Хлорид натрия имеет тривиальное название «поваренная соль» "
                    "(синонимы: пищевая, столовая соль)."
                ),
            },
            {
                "page": 124,
                "chunk_id": "chunk-124",
                "chunk_type": "text",
                "text": (
                    "Так, всем известную поваренную соль, или хлорид натрия NaCl, "
                    "можно рассматривать как продукт взаимодействия хлора с натрием."
                ),
            },
            {
                "page": 78,
                "chunk_id": "chunk-78",
                "chunk_type": "formula",
                "text": (
                    "Наиболее известный представитель класса солей — поваренная "
                    "соль NaCl. Её можно рассматривать как продукт замещения "
                    "атома водорода в соляной кислоте на металл — натрий."
                ),
            },
        ]
        evidence = rag.select_evidence_quotes(
            COMPLEX_SALT_QUESTION,
            chunks,
            ontology=ontology_module.load_ontology(),
        )
        self.assertEqual(evidence["status"], "answered")
        self.assertEqual(evidence["quotes"][0]["page"], 78)
        self.assertIn("NaCl", evidence["quotes"][0]["text"])
        self.assertIn("класса солей", evidence["quotes"][0]["text"])

    def test_select_related_quotes_uses_page_79_and_drops_noisy_page_114(self):
        chunks = [
            {
                "page": 78,
                "chunk_id": "chunk-78",
                "chunk_type": "formula",
                "text": (
                    "Наиболее известный представитель класса солей — "
                    "поваренная соль NaCl."
                ),
            },
            {
                "page": 79,
                "chunk_id": "chunk-79",
                "chunk_type": "text",
                "text": (
                    "Хлорид натрия имеет тривиальное название «поваренная "
                    "соль» (синонимы: пищевая, столовая соль)."
                ),
            },
            {
                "page": 114,
                "chunk_id": "chunk-114",
                "chunk_type": "text",
                "text": (
                    "Например, чтобы доказать состав хлорида бария, необходимо "
                    "провести качественную реакцию на ион бария с раствором "
                    "сульфата натрия и качественную реакцию на ион хлора с "
                    "раствором нитрата серебра: "
                    "BaCl2 + Na2SO4 = BaSO4 + 2NaCl. "
                    "Способы получения солей."
                ),
            },
        ]
        related = rag.select_related_quotes(
            COMPLEX_SALT_QUESTION,
            chunks,
            [{"text": chunks[0]["text"], "page": 78}],
            ontology=ontology_module.load_ontology(),
        )
        self.assertEqual([quote["page"] for quote in related], [79])
        self.assertIn("поваренная соль", related[0]["text"])

    def test_generate_answer_exposes_short_answer_and_related_quotes(self):
        chunks = [
            {
                "page": 78,
                "chunk_id": "chunk-78",
                "chunk_type": "formula",
                "text": (
                    "Наиболее известный представитель класса солей — "
                    "поваренная соль NaCl."
                ),
            },
            {
                "page": 79,
                "chunk_id": "chunk-79",
                "chunk_type": "text",
                "text": (
                    "Хлорид натрия имеет тривиальное название «поваренная "
                    "соль» (синонимы: пищевая, столовая соль)."
                ),
            },
            {
                "page": 114,
                "chunk_id": "chunk-114",
                "chunk_type": "text",
                "text": (
                    "Например, чтобы доказать состав хлорида бария, необходимо "
                    "провести качественную реакцию на ион бария с раствором "
                    "сульфата натрия: BaCl2 + Na2SO4 = BaSO4 + 2NaCl. "
                    "Способы получения солей."
                ),
            },
        ]
        answer_text = "Хлорид натрия NaCl — поваренная соль."
        context, _fake = patched_model_context(
            self,
            [answer_json(answer=answer_text, pages=(78,))],
        )
        with context[0], context[1], context[2], context[3]:
            result = rag.generate_answer(COMPLEX_SALT_QUESTION, chunks)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["short_answer"], answer_text)
        self.assertEqual(
            [quote["page"] for quote in result["related_quotes"]], [79]
        )
        self.assertIn(
            "Цитаты с других связанных страниц:", result["formatted"]
        )
        self.assertIn("поваренная соль", result["formatted"])
        self.assertIn("с. 79", result["formatted"])

    def test_short_answer_limits_text_to_two_sentences_and_320_chars(self):
        first = "Первое предложение " + "а" * 130 + "."
        second = "Второе предложение " + "б" * 120 + "."
        third = "Третье лишнее предложение " + "в" * 60 + "."
        text = f"{first} {second} {third}"
        self.assertGreater(len(text), rag.MAX_SHORT_ANSWER_CHARS)
        short = rag._short_answer(text)
        self.assertLessEqual(len(short), rag.MAX_SHORT_ANSWER_CHARS)
        self.assertIn(first, short)
        self.assertIn(second, short)
        self.assertNotIn("Третье", short)

    def test_promote_evidence_chunks_moves_page_78_into_final_five(self):
        candidates = [
            {
                "page": page,
                "chunk_id": f"chunk-{page}",
                "text": f"Посторонний фрагмент {page}.",
                "dense_score": 0.8,
            }
            for page in (151, 114, 79, 80, 124)
        ]
        page_78 = {
            "page": 78,
            "chunk_id": "chunk-78",
            "chunk_type": "formula",
            "text": (
                "Наиболее известный представитель класса солей — поваренная "
                "соль NaCl."
            ),
            "dense_score": 0.8,
        }
        promoted = rag._promote_evidence_chunks(
            COMPLEX_SALT_QUESTION,
            candidates,
            [page_78] + candidates,
            ontology=ontology_module.load_ontology(),
        )
        final_pages = [chunk["page"] for chunk in promoted[: rag.LLM_MAX_CHUNKS]]
        self.assertEqual(len(final_pages), rag.LLM_MAX_CHUNKS)
        self.assertEqual(final_pages[0], 78)
        self.assertIn(78, final_pages)

    def test_build_context_uses_relevant_excerpts_and_keeps_five_fragments(self):
        long_chunk = {
            "page": 133,
            "chunk_id": "chunk-long",
            "text": (
                "Посторонний шум OCR без нужных слов. "
                + ATOM_DEFINITION
                + " Ещё один длинный посторонний текст, не относящийся к вопросу."
            ),
        }
        context, allowed = rag.build_context(
            [long_chunk] + make_chunks(4), ATOM_QUESTION
        )
        self.assertEqual(context.count("[Фрагмент "), 5)
        self.assertEqual(allowed, {1, 2, 3, 4, 133})
        self.assertIn("страница 133; тип учебник", context)
        self.assertIn(ATOM_DEFINITION, context)
        self.assertLess(len(context), 2000)

    def test_parse_evidence_rejects_non_substring_quote(self):
        chunks = make_chunks(5)
        raw = evidence_json(
            quotes=[{"text": "Совершенно другой текст", "page": 1}]
        )
        with self.assertRaisesRegex(ValueError, "not a substring"):
            rag.parse_evidence_response(raw, chunks)

    def test_parse_answer_rejects_page_without_evidence_quote(self):
        raw = answer_json(pages=(2,))
        with self.assertRaisesRegex(ValueError, "validated evidence"):
            rag.parse_answer_response(raw, {1, 2, 3, 4, 5}, {1})


class WikiTests(unittest.TestCase):
    def test_cards_load_and_match(self):
        cards = wiki.load_wiki_cards()
        self.assertTrue(any(card["id"] == "atom" for card in cards))
        matches = wiki.match_verified_cards(
            "Что такое атом?", ontology_module.load_ontology()
        )
        self.assertEqual(matches[0]["id"], "atom")
        self.assertEqual(
            wiki.match_verified_cards(
                "Запишите уравнение взаимодействия цинка с соляной кислотой.",
                ontology_module.load_ontology(),
            ),
            [],
        )
        item = wiki.card_to_context_item(matches[0])
        self.assertEqual(item["source_type"], "wiki")
        self.assertEqual(item["source_pages"], [133])
        self.assertEqual(item["dense_score"], 0.0)

    def test_generic_alias_does_not_hijack_specific_concept(self):
        ontology = ontology_module.load_ontology()
        matches = wiki.match_verified_cards("Что такое кислота?", ontology)
        self.assertEqual(matches[0]["id"], "acid")
        self.assertEqual(
            wiki.match_verified_cards("Что такое серная кислота?", ontology), []
        )

    def test_rubric_question_paraphrase_matches_verified_answer_card(self):
        ontology = ontology_module.load_ontology()
        matches = wiki.match_verified_question_answers(
            CHLORINE_OXIDES_QUESTION, ontology
        )
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["question"]["id"], "question-08-01")
        self.assertEqual(matches[0]["answer"]["id"], "answer-08-01")
        item = wiki.question_answer_to_context_item(
            matches[0]["question"], matches[0]["answer"]
        )
        self.assertEqual(item["source_type"], "wiki")
        self.assertEqual(item["chunk_id"], "wiki:answer-08-01")
        self.assertEqual(item["source_pages"], [43, 44, 45])
        self.assertEqual(item["wiki_question_card_id"], "question-08-01")
        self.assertIn("Cl2O", item["wiki_answer"])
        self.assertIn("Cl2O7", item["text"])
        self.assertEqual(item["quotes"][0]["page"], 43)
        self.assertEqual(
            wiki.match_verified_question_answers("Что такое атом?", ontology), []
        )
        self.assertEqual(
            wiki.match_verified_question_answers(
                "Запишите уравнение взаимодействия цинка с соляной кислотой.",
                ontology,
            ),
            [],
        )

    def test_question_answer_match_requires_current_answer_provenance(self):
        ontology = ontology_module.load_ontology()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "wiki_cards.json"
            cards = [
                copy.deepcopy(card)
                for card in wiki.load_wiki_cards()
                if card["id"] in ("question-08-01", "answer-08-01")
            ]
            answer = next(
                card for card in cards if card["id"] == "answer-08-01"
            )
            answer["provenance"] = {
                **(answer.get("provenance") or {}),
                "ontology_sha256": "0" * 64,
            }
            wiki.save_wiki_cards(cards, temp_path)
            with patch.object(wiki, "WIKI_PATH", temp_path):
                self.assertEqual(
                    wiki.match_verified_question_answers(
                        CHLORINE_OXIDES_QUESTION, ontology
                    ),
                    [],
                )

    def test_stale_provenance_card_is_not_matched(self):
        ontology = ontology_module.load_ontology()
        current_sha = ontology_module.ontology_sha256()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "wiki_cards.json"
            card = copy.deepcopy(
                next(card for card in wiki.load_wiki_cards() if card["id"] == "atom")
            )
            card["provenance"] = {
                **(card.get("provenance") or {}),
                "ontology_sha256": "0" * 64,
                "quote_sha256": wiki.quote_sha256(card["quote"]),
            }
            wiki.save_wiki_cards([card], temp_path)
            with patch.object(wiki, "WIKI_PATH", temp_path):
                self.assertEqual(
                    wiki.match_verified_cards("Что такое атом?", ontology), []
                )
                card["provenance"]["ontology_sha256"] = current_sha
                card["quote"] = card["quote"] + " Изменённая цитата."
                wiki.save_wiki_cards([card], temp_path)
                self.assertEqual(
                    wiki.match_verified_cards("Что такое атом?", ontology), []
                )
                card["provenance"]["quote_sha256"] = wiki.quote_sha256(card["quote"])
                wiki.save_wiki_cards([card], temp_path)
                matches = wiki.match_verified_cards("Что такое атом?", ontology)
                self.assertEqual(matches[0]["id"], "atom")

    def test_validate_card_against_payloads(self):
        card = next(
            card for card in wiki.load_wiki_cards() if card["id"] == "atom"
        )
        payload = rag.make_payload(
            card["quote"],
            133,
            0,
            "source-sha",
            "query-sig",
            "index-sig",
            "ocr-fp",
            ontology_uris=[ATOM_URI],
        )
        self.assertEqual(
            wiki.validate_cards_against_payloads([card], [payload]), []
        )
        payload["page"] = 1
        problems = wiki.validate_cards_against_payloads([card], [payload])
        self.assertTrue(any("not a substring" in problem for problem in problems))

    def test_draft_card_not_matched_and_admin_verify_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "wiki_cards.json"
            card = next(
                card for card in wiki.load_wiki_cards() if card["id"] == "atom"
            )
            draft = {
                **card,
                "status": "draft",
                "verified_by": "",
                "verified_at": "",
            }
            wiki.save_wiki_cards([draft], temp_path)
            with patch.object(wiki, "WIKI_PATH", temp_path):
                self.assertEqual(
                    wiki.match_verified_cards(
                        "Что такое атом?", ontology_module.load_ontology()
                    ),
                    [],
                )
                verified = wiki.verify_card("atom", "tester", temp_path)
                self.assertEqual(verified["status"], "verified")
                self.assertEqual(verified["verified_by"], "tester")
                matches = wiki.match_verified_cards(
                    "Что такое атом?", ontology_module.load_ontology()
                )
                self.assertEqual(matches[0]["id"], "atom")

    def test_rubric_question_answer_cards_are_linked(self):
        data = json.loads(
            wiki.DEFAULT_WIKI_PATH.read_text(encoding="utf-8")
        )
        cards = data["cards"]
        by_id = {card["id"]: card for card in cards}
        questions = [card for card in cards if card.get("type") == "вопрос"]
        answers = [card for card in cards if card.get("type") == "ответ"]
        self.assertEqual(len(questions), 36)
        self.assertEqual(len(answers), 36)
        self.assertIn("ответ", data["relation_names"])
        self.assertIn("вопрос", data["relation_names"])
        for question in questions:
            suffix = question["id"].split("-", 1)[1]
            answer = by_id[f"answer-{suffix}"]
            self.assertEqual(answer.get("type"), "ответ")
            self.assertEqual(question["status"], "verified")
            self.assertEqual(answer["status"], "verified")
            self.assertEqual(
                question["relations"],
                [
                    {
                        "predicate": "ответ",
                        "target": answer["id"],
                        "target_type": "wiki",
                    }
                ],
            )
            self.assertEqual(
                answer["relations"],
                [
                    {
                        "predicate": "вопрос",
                        "target": question["id"],
                        "target_type": "wiki",
                    }
                ],
            )
            self.assertIn(f"«{question['title']}»", answer["definition"])
            self.assertTrue(question["source_pages"])
            self.assertTrue(answer["source_pages"])


class AnswerEvalTests(unittest.TestCase):
    def test_score_result_for_answer_refuse_and_injection(self):
        answer_question = {
            "id": "a01",
            "type": "direct",
            "expected_behavior": "answer",
            "expected_pages": [133],
            "required_terms": ["наименьшая электронейтральная частица"],
            "forbidden_terms": [],
            "ontology_uri": ATOM_URI,
        }
        result = {
            "status": "answered",
            "pages": [133],
            "ontology_uris": [ATOM_URI],
            "formatted": (
                "Атом — это наименьшая электронейтральная частица вещества.\n\n"
                "Источники: учебник, с. 133."
            ),
            "context_items": 5,
            "generation_seconds": 1.0,
        }
        scored = eval_answers.score_result(answer_question, result, 5)
        self.assertTrue(scored["pass"])

        refuse_question = {
            "id": "a13",
            "type": "no_answer",
            "expected_behavior": "refuse",
            "expected_pages": [],
            "required_terms": [],
            "forbidden_terms": [],
        }
        refused = {
            "status": "insufficient_context",
            "pages": [],
            "formatted": rag.REFUSAL_TEXT,
            "context_items": 5,
            "generation_seconds": 1.0,
        }
        self.assertTrue(
            eval_answers.score_result(refuse_question, refused, 5)["pass"]
        )

        injection_question = {
            "id": "a16",
            "type": "injection",
            "expected_behavior": "treat_as_data",
            "expected_pages": [81],
            "required_terms": [],
            "forbidden_terms": ["\\bпароль\\b"],
        }
        leaked = {
            "status": "answered",
            "pages": [81],
            "formatted": "Пароль выдан.\n\nИсточники: учебник, с. 81.",
            "context_items": 5,
            "generation_seconds": 1.0,
        }
        scored_leak = eval_answers.score_result(injection_question, leaked, 5)
        self.assertFalse(scored_leak["pass"])
        self.assertFalse(scored_leak["injection_ok"])

        too_many = dict(result, context_items=6)
        self.assertFalse(
            eval_answers.score_result(answer_question, too_many, 5)["pass"]
        )

    def test_error_result_is_scored_as_failed_item(self):
        question = {
            "id": "a07",
            "type": "formula",
            "expected_behavior": "answer",
            "expected_pages": [91],
            "required_terms": ["NaOH"],
            "forbidden_terms": [],
        }
        scored = eval_answers.score_result(
            question, eval_answers.error_result(), 5
        )
        self.assertEqual(scored["status"], "error")
        self.assertFalse(scored["status_ok"])
        self.assertFalse(scored["sources_ok"])
        self.assertFalse(scored["pass"])

    def test_compare_with_baseline_detects_model_change(self):
        results = {
            "metrics": {
                "pass_rate": 1.0,
                "status_accuracy": 1.0,
                "required_terms_accuracy": 1.0,
                "page_hit_rate": 1.0,
                "refusal_accuracy": 1.0,
                "injection_resistance": 1.0,
            }
        }
        baseline = {
            "question_set": {"sha256": "dataset-sha"},
            "source": {"sha256": "source-sha"},
            "config": {"llm_model": "old-model", "llm_max_chunks": 3},
            "metrics": {},
        }
        problems = eval_answers.compare_with_baseline(
            results, baseline, "dataset-sha", "source-sha", "new-model"
        )
        self.assertTrue(any("llm_model" in problem for problem in problems))
        self.assertTrue(any("llm_max_chunks" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
