"""Tests for free external LLM settings, client, and RAG integration."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import scripts.external_llm as external_llm
import scripts.local_rag as rag
import scripts.web_app as web_app

ATOM_QUESTION = "Что такое атом?"
# A regular-RAG question the deterministic fast-path router does not claim.
NON_FAST_QUESTION = "Опишите строение атома."
ATOM_DEFINITION = (
    "Атом — это наименьшая электронейтральная частица вещества, "
    "состоящая из ядра и электронной оболочки."
)
ATOM_URI = "http://example.org/chemistry#Atom"
ENV_KEYS = [
    "CHEM_EXTERNAL_LLM_PROVIDER",
    "CHEM_EXTERNAL_LLM_MODEL",
    "CHEM_EXTERNAL_LLM_API_KEY",
    "CHEM_EXTERNAL_LLM_BASE_URL",
    "CHEM_EXTERNAL_LLM_TIMEOUT_SECONDS",
    "OPENCODE_API_KEY",
]


def clear_llm_env() -> dict[str, str]:
    return {key: "" for key in ENV_KEYS}


def make_chunks(count: int = 5) -> list[dict]:
    chunks = []
    for page in range(1, count + 1):
        text = ATOM_DEFINITION if page == 1 else f"Фрагмент {page}."
        chunks.append(
            {
                "page": page,
                "chunk_id": f"chunk-{page}",
                "text": text,
                "dense_score": 0.9,
            }
        )
    return chunks


def answer_json(
    *,
    definition: str = "",
    answer: str = "Ответ.",
    pages: tuple[int, ...] = (1,),
) -> str:
    return json.dumps(
        {
            "status": "answered",
            "definition": definition,
            "answer": answer,
            "explanation": "",
            "pages": list(pages),
        },
        ensure_ascii=False,
    )


class FakeExternalClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.backend_name = "external:test/model"

    def create_chat_completion(self, *, messages, **kwargs):
        self.calls.append((messages, kwargs))
        item = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return {"choices": [{"message": {"content": item}}]}


class ExternalLLMCatalogAndSettingsTests(unittest.TestCase):
    def test_catalog_contains_default_free_model(self):
        providers = external_llm.catalog()
        provider_ids = [provider["id"] for provider in providers]
        self.assertEqual(len(provider_ids), len(set(provider_ids)))
        self.assertEqual(external_llm.DEFAULT_PROVIDER, "opencode")
        self.assertEqual(external_llm.DEFAULT_MODEL, "deepseek-v4.1-flash-free")
        self.assertEqual(
            external_llm.DEFAULT_CHOICE, "opencode|deepseek-v4.1-flash-free"
        )
        default_provider = external_llm.provider_by_id("opencode")
        self.assertIsNotNone(default_provider)
        self.assertEqual(
            default_provider["base_url"], "https://opencode.ai/inference/openai/v1"
        )
        default_model = external_llm.find_model("opencode", "deepseek-v4.1-flash-free")
        self.assertIsNotNone(default_model)
        self.assertTrue(default_model["default"])
        self.assertTrue(default_model["recommended"])
        self.assertEqual(default_model["label"], "DeepSeek V4.1 Flash 1214 Free")
        for provider in providers:
            self.assertTrue(provider["name"])
            self.assertTrue(provider["free_note"])
            self.assertTrue(provider["base_url"].startswith("https://"))
            self.assertTrue(provider["models"])
            for model in provider["models"]:
                self.assertTrue(external_llm.valid_model_id(model["id"]))

    def test_defaults_and_masking_without_saved_settings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "external_llm.json"
            with (
                patch.dict(os.environ, clear_llm_env()),
                patch.object(
                    external_llm, "opencode_bridge_ready", return_value=False
                ),
            ):
                config = external_llm.resolve_config(path)
            self.assertEqual(config["provider"], "opencode")
            self.assertEqual(config["model"], "deepseek-v4.1-flash-free")
            self.assertEqual(config["choice"], external_llm.DEFAULT_CHOICE)
            self.assertEqual(
                config["base_url"], "https://opencode.ai/inference/openai/v1"
            )
            self.assertFalse(config["configured"])
            self.assertEqual(config["source"], "none")
            self.assertTrue(config["is_default"])
            self.assertNotIn("api_key", external_llm.public_config(config))

    def test_save_load_masking_and_env_overrides(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "external_llm.json"
            with patch.dict(os.environ, clear_llm_env()):
                external_llm.write_settings(
                    path,
                    {
                        "provider": "opencode",
                        "model": "deepseek-v4.1-flash-free",
                        "api_key": "oc-secret-key-123456",
                        "timeout_seconds": 12,
                    },
                )
                config = external_llm.resolve_config(path)
                self.assertTrue(config["configured"])
                self.assertEqual(config["source"], "file")
                self.assertEqual(config["api_key_masked"], "oc-…3456")
                self.assertNotIn("oc-secret-key-123456", json.dumps(
                    external_llm.public_config(config), ensure_ascii=False
                ))
                loaded = external_llm.load_settings(path)
                self.assertEqual(loaded["api_key"], "oc-secret-key-123456")

                env = {
                    "CHEM_EXTERNAL_LLM_PROVIDER": "groq",
                    "CHEM_EXTERNAL_LLM_MODEL": "llama-3.3-70b-versatile",
                    "CHEM_EXTERNAL_LLM_API_KEY": "gsk-secret-key-123456",
                }
                with patch.dict(os.environ, {**clear_llm_env(), **env}):
                    env_config = external_llm.resolve_config(path)
                self.assertEqual(env_config["provider"], "groq")
                self.assertEqual(env_config["model"], "llama-3.3-70b-versatile")
                self.assertEqual(
                    env_config["base_url"], "https://api.groq.com/openai/v1"
                )
                self.assertEqual(env_config["source"], "env")
                self.assertTrue(env_config["configured"])

    def test_opencode_api_key_env_fallback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "missing.json"
            with patch.dict(
                os.environ,
                {**clear_llm_env(), "OPENCODE_API_KEY": "oc-env-key-123456"},
            ):
                config = external_llm.resolve_config(path)
            self.assertEqual(config["provider"], "opencode")
            self.assertEqual(config["model"], "deepseek-v4.1-flash-free")
            self.assertTrue(config["configured"])
            self.assertEqual(config["source"], "env")
            self.assertEqual(config["api_key_masked"], "oc-…3456")

    def test_authorized_opencode_cli_does_not_require_a_console_api_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "external_llm.json"
            with (
                patch.dict(os.environ, clear_llm_env()),
                patch.object(
                    external_llm, "opencode_bridge_ready", return_value=True
                ),
            ):
                config = external_llm.resolve_config(path)
            self.assertTrue(config["configured"])
            self.assertEqual(config["api_key"], "")
            self.assertEqual(config["provider"], "opencode")

            with tempfile.TemporaryDirectory() as bridge_dir:
                with (
                    patch.object(
                        external_llm,
                        "opencode_cli_command",
                        return_value=["fake-opencode"],
                    ),
                    patch.object(
                        external_llm,
                        "OPENCODE_SAFE_READ_DIR",
                        Path(bridge_dir) / "safe",
                    ),
                ):
                    client = external_llm.build_client(
                        config, prefer_local_bridge=True
                    )
            self.assertIsInstance(client, external_llm.OpenCodeCLIClient)


class ExternalLLMClientTests(unittest.TestCase):
    def config(self) -> dict:
        return {
            "provider": "opencode",
            "model": "deepseek-v4.1-flash-free",
            "api_key": "oc-secret-key-123456",
            "base_url": "https://opencode.ai/inference/openai/v1",
            "timeout_seconds": 12,
            "configured": True,
        }

    def test_http_429_and_402_errors_include_actionable_hints(self):
        cases = [
            (
                429,
                {
                    "error": {
                        "message": (
                            "Free usage limit reached. Free models work in OpenCode"
                        )
                    }
                },
                ("HTTP 429", "OpenCode Go", "локальный мост"),
            ),
            (
                402,
                {
                    "error": {
                        "message": "Your balance is empty. Add balance."
                    }
                },
                ("HTTP 402", "баланс"),
            ),
        ]
        for status, body, expected in cases:
            with self.subTest(status=status):
                def handler(request: httpx.Request, *, status=status, body=body):
                    return httpx.Response(status, json=body)

                client = external_llm.build_client(
                    self.config(), transport=httpx.MockTransport(handler)
                )
                with self.assertRaises(external_llm.ExternalLLMError) as context:
                    client.create_chat_completion(
                        messages=[{"role": "user", "content": "Привет"}]
                    )
                message = str(context.exception)
                for fragment in expected:
                    self.assertIn(fragment, message)
                self.assertNotIn("oc-secret-key-123456", message)

    def test_http_403_network_denial_has_network_specific_hint(self):
        config = {
            **self.config(),
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
            "base_url": "https://api.groq.com/openai/v1",
        }

        def handler(request: httpx.Request):
            return httpx.Response(
                403,
                json={
                    "error": {
                        "message": (
                            "Access denied. Please check your network settings."
                        )
                    }
                },
            )

        client = external_llm.build_client(
            config, transport=httpx.MockTransport(handler)
        )
        with self.assertRaises(external_llm.ExternalLLMError) as context:
            client.create_chat_completion(
                messages=[{"role": "user", "content": "Привет"}]
            )

        self.assertIn("HTTP 403", str(context.exception))
        self.assertIn("сетевым настройкам", str(context.exception))
        self.assertIn("IP/сети", str(context.exception))
        self.assertNotIn("oc-secret-key-123456", str(context.exception))

    def test_describe_connection_uses_cli_bridge_or_warns(self):
        config = {"provider": "opencode", "model": "deepseek-v4.1-flash-free"}
        with patch.object(external_llm, "opencode_bridge_ready", return_value=True):
            info = external_llm.describe_connection(config)
        self.assertEqual(info["mode"], "opencode_cli")
        self.assertIn("OpenCode CLI", info["label"])
        self.assertEqual(info["warning"], "")

        with patch.object(external_llm, "opencode_bridge_ready", return_value=False):
            info = external_llm.describe_connection(config)
        self.assertEqual(info["mode"], "http")
        self.assertIn("429", info["warning"])
        self.assertIn("OpenCode CLI", info["warning"])

    def test_opencode_cli_bridge_sends_prompt_and_parses_events(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            safe_dir = Path(temp_dir) / "safe"
            with (
                patch.object(
                    external_llm, "opencode_cli_command", return_value=["fake-opencode"]
                ),
                patch.object(external_llm, "OPENCODE_SAFE_READ_DIR", safe_dir),
            ):
                client = external_llm.build_client(
                    self.config(), prefer_local_bridge=True
                )
                self.assertIsInstance(client, external_llm.OpenCodeCLIClient)
                self.assertEqual(client.backend_name, "external:opencode/deepseek-v4.1-flash-free")
                self.assertTrue(safe_dir.is_dir())

                events = "\n".join(
                    [
                        json.dumps({"type": "step_start", "part": {}}),
                        json.dumps(
                            {"type": "text", "part": {"text": '{"answer":'}}
                        ),
                        json.dumps(
                            {"type": "text", "part": {"text": '"ок"}'}}
                        ),
                        json.dumps({"type": "step_finish", "part": {"reason": "stop"}}),
                    ]
                )
                completed = subprocess.CompletedProcess(
                    args=["fake-opencode"], returncode=0, stdout=events, stderr=""
                )
                with patch.object(
                    external_llm.subprocess, "run", return_value=completed
                ) as run:
                    result = client.create_chat_completion(
                        messages=[
                            {"role": "system", "content": "SYS"},
                            {"role": "user", "content": "USER"},
                        ],
                        response_format={"type": "json_schema", "json_schema": {}},
                    )
        self.assertEqual(result["choices"][0]["message"]["content"], '{"answer":"ок"}')
        self.assertEqual(result["backend"], "external:opencode/deepseek-v4.1-flash-free")
        command = run.call_args.args[0]
        self.assertEqual(command[0], "fake-opencode")
        self.assertIn("run", command)
        self.assertIn("--format", command)
        self.assertIn("--agent", command)
        self.assertEqual(command[command.index("--agent") + 1], "rag_answer")
        self.assertEqual(
            command[command.index("-m") + 1],
            "opencode/deepseek-v4.1-flash-free",
        )
        prompt = command[-1]
        self.assertIn("SYS", prompt)
        self.assertIn("USER", prompt)
        self.assertEqual(run.call_args.kwargs["cwd"], str(external_llm.ROOT))
        self.assertLessEqual(run.call_args.kwargs["timeout"], 12.0)

    def test_opencode_cli_bridge_error_and_timeout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(
                    external_llm, "opencode_cli_command", return_value=["fake-opencode"]
                ),
                patch.object(
                    external_llm,
                    "OPENCODE_SAFE_READ_DIR",
                    Path(temp_dir) / "safe",
                ),
            ):
                client = external_llm.build_client(
                    self.config(), prefer_local_bridge=True
                )
                error_event = json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "type": "provider.free-limit",
                            "message": (
                                "Free usage limit reached for "
                                "oc-secret-key-123456"
                            ),
                            "status": 429,
                            "retryAfterMs": 60000,
                        },
                    }
                )
                failed = subprocess.CompletedProcess(
                    args=["fake-opencode"], returncode=1, stdout=error_event, stderr=""
                )
                with patch.object(
                    external_llm.subprocess, "run", return_value=failed
                ):
                    with self.assertRaises(external_llm.ExternalLLMError) as context:
                        client.create_chat_completion(
                            messages=[{"role": "user", "content": "Привет"}]
                        )
                message = str(context.exception)
                self.assertIn("HTTP 429", message)
                self.assertIn("OpenCode Go", message)
                self.assertIn("1 мин", message)
                self.assertNotIn("oc-secret-key-123456", message)
                self.assertIn("oc-…3456", message)

                with patch.object(
                    external_llm.subprocess,
                    "run",
                    side_effect=subprocess.TimeoutExpired("fake-opencode", 1),
                ):
                    with self.assertRaisesRegex(
                        external_llm.ExternalLLMError,
                        "не ответила в отведённое время",
                    ):
                        client.create_chat_completion(
                            messages=[{"role": "user", "content": "Привет"}]
                        )

    def test_success_request_headers_and_response_format(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["payload"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"ok": true}'}}]},
            )

        client = external_llm.build_client(
            self.config(), transport=httpx.MockTransport(handler)
        )
        result = client.create_chat_completion(
            messages=[{"role": "user", "content": "Привет"}],
            response_format={"type": "json_schema", "json_schema": {}},
            max_tokens=128,
        )
        self.assertEqual(result["choices"][0]["message"]["content"], '{"ok": true}')
        self.assertEqual(
            captured["url"],
            "https://opencode.ai/inference/openai/v1/chat/completions",
        )
        self.assertEqual(
            captured["headers"]["authorization"], "Bearer oc-secret-key-123456"
        )
        self.assertEqual(captured["payload"]["model"], "deepseek-v4.1-flash-free")
        self.assertEqual(captured["payload"]["response_format"], {"type": "json_object"})
        self.assertEqual(captured["payload"]["max_tokens"], 128)

    def test_retries_without_response_format_on_400(self):
        payloads = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            payloads.append(payload)
            if "response_format" in payload:
                return httpx.Response(
                    400,
                    json={"error": {"message": "response_format is not supported"}},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
            )

        client = external_llm.build_client(
            self.config(), transport=httpx.MockTransport(handler)
        )
        result = client.create_chat_completion(
            messages=[{"role": "user", "content": "Привет"}],
            response_format={"type": "json_schema", "json_schema": {}},
        )
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")
        self.assertEqual(len(payloads), 2)
        self.assertIn("response_format", payloads[0])
        self.assertNotIn("response_format", payloads[1])

    def test_error_sanitizes_api_key_and_handles_timeout(self):
        def unauthorized(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": "invalid key oc-secret-key-123456"
                    }
                },
            )

        client = external_llm.build_client(
            self.config(), transport=httpx.MockTransport(unauthorized)
        )
        with self.assertRaises(external_llm.ExternalLLMError) as context:
            client.create_chat_completion(
                messages=[{"role": "user", "content": "Привет"}]
            )
        message = str(context.exception)
        self.assertIn("HTTP 401", message)
        self.assertIn("oc-…3456", message)
        self.assertNotIn("oc-secret-key-123456", message)

        def timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        client = external_llm.build_client(
            self.config(), transport=httpx.MockTransport(timeout)
        )
        with self.assertRaisesRegex(
            external_llm.ExternalLLMError, "не ответила в отведённое время"
        ):
            client.create_chat_completion(
                messages=[{"role": "user", "content": "Привет"}]
            )

    def test_unconfigured_client_is_rejected(self):
        with self.assertRaises(external_llm.ExternalLLMError):
            external_llm.build_client(
                {"provider": "opencode", "model": "x", "api_key": "", "configured": False}
            )


class ExternalGenerationIntegrationTests(unittest.TestCase):
    def test_generate_answer_uses_external_client(self):
        fake = FakeExternalClient(
            [
                answer_json(
                    definition=ATOM_DEFINITION,
                    answer=ATOM_DEFINITION,
                    pages=(1,),
                )
            ]
        )
        result = rag.generate_answer(ATOM_QUESTION, make_chunks(), llm=fake)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["pages"], [1])
        self.assertEqual(result["backend"], "external:test/model")
        self.assertFalse(result["fallback"])
        self.assertIn("Атом", result["answer"])
        self.assertEqual(len(fake.calls), 1)

    def test_generate_answer_falls_back_after_invalid_json(self):
        fake = FakeExternalClient(["не JSON", "всё ещё не JSON"])
        result = rag.generate_answer(ATOM_QUESTION, make_chunks(), llm=fake)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["pages"], [1])
        self.assertEqual(result["backend"], "deterministic")
        self.assertEqual(result["llm_backend"], "external:test/model")
        self.assertTrue(result["fallback"])
        self.assertIn(ATOM_DEFINITION, result["answer"])
        self.assertEqual(len(fake.calls), 2)

    def test_generate_answer_falls_back_after_external_timeout(self):
        fake = FakeExternalClient(
            [external_llm.ExternalLLMError("Внешняя LLM не ответила в отведённое время.")]
        )
        result = rag.generate_answer(ATOM_QUESTION, make_chunks(), llm=fake)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["pages"], [1])
        self.assertEqual(result["backend"], "deterministic")
        self.assertTrue(result["fallback"])
        self.assertIn("не ответила", result["llm_error"])
        self.assertIn(ATOM_DEFINITION, result["answer"])
        self.assertEqual(len(fake.calls), 1)

    def test_generate_answer_with_local_disabled_uses_validated_quotes(self):
        with patch.object(
            rag,
            "_load_llm",
            side_effect=AssertionError("local LLM must not be loaded"),
        ):
            result = rag.generate_answer(
                ATOM_QUESTION, make_chunks(), allow_local_llm=False
            )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "deterministic")
        self.assertEqual(result["llm_backend"], "none")
        self.assertTrue(result["fallback"])
        self.assertIn(ATOM_DEFINITION, result["answer"])

    def test_web_path_without_external_llm_does_not_load_qwen(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = web_app.WebConfig(
                external_llm_path=Path(temp_dir) / "missing.json"
            )
            fake_model = type("FakeModel", (), {"max_seq_length": 0})()
            with (
                patch.dict(os.environ, clear_llm_env()),
                patch.object(
                    external_llm, "opencode_bridge_ready", return_value=False
                ),
                patch.object(rag, "load_embeddings", return_value=fake_model),
                patch.object(rag, "retrieve_context", return_value=make_chunks()),
                patch.object(
                    rag,
                    "_load_llm",
                    side_effect=AssertionError("local LLM must not be loaded"),
                ),
            ):
                result = web_app.local_rag_question(
                    NON_FAST_QUESTION, config=config
                )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["backend"], "deterministic")
        self.assertEqual(result["llm_backend"], "none")
        self.assertTrue(result["fallback"])
        self.assertIn("не настроена", result["llm_error"])

    def test_local_rag_question_uses_external_factory_and_caches_models(self):
        fake_llm = FakeExternalClient(
            [
                answer_json(
                    definition=ATOM_DEFINITION,
                    answer=ATOM_DEFINITION,
                    pages=(1,),
                )
            ]
        )
        config = web_app.WebConfig(external_client_factory=lambda: fake_llm)
        fake_model = type("FakeModel", (), {"max_seq_length": 0})()
        with (
            patch.object(rag, "load_embeddings", return_value=fake_model) as load_emb,
            patch.object(rag, "retrieve_context", return_value=make_chunks()) as retrieve,
            patch.object(
                rag,
                "release_reranker",
                side_effect=AssertionError("reranker must stay cached"),
            ),
        ):
            result = web_app.local_rag_question(
                NON_FAST_QUESTION, config=config
            )
        self.assertEqual(result["backend"], "external:test/model")
        self.assertEqual(result["pages"], [1])
        self.assertEqual(result["sources"][0]["page"], 1)
        load_emb.assert_called_once()
        retrieve.assert_called_once()
        self.assertEqual(
            retrieve.call_args.kwargs["rerank_limit"],
            rag.PRODUCTION_RERANK_CANDIDATES,
        )

    def test_local_rag_question_builds_client_from_saved_settings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "external_llm.json"
            with patch.dict(os.environ, clear_llm_env()):
                external_llm.write_settings(
                    path,
                    {
                        "provider": "opencode",
                        "model": "deepseek-v4.1-flash-free",
                        "api_key": "oc-secret-key-123456",
                        "timeout_seconds": 12,
                    },
                )
                fake_llm = FakeExternalClient(
                    [
                        answer_json(
                            definition=ATOM_DEFINITION,
                            answer=ATOM_DEFINITION,
                            pages=(1,),
                        )
                    ]
                )
                config = web_app.WebConfig(external_llm_path=path)
                fake_model = type("FakeModel", (), {"max_seq_length": 0})()
                with (
                    patch.object(rag, "load_embeddings", return_value=fake_model),
                    patch.object(rag, "retrieve_context", return_value=make_chunks()),
                    patch.object(
                        external_llm, "build_client", return_value=fake_llm
                    ) as build,
                ):
                    result = web_app.local_rag_question(
                        NON_FAST_QUESTION, config=config
                    )
        build.assert_called_once()
        self.assertTrue(build.call_args.args[0]["configured"])
        self.assertTrue(build.call_args.kwargs.get("prefer_local_bridge"))
        self.assertEqual(result["backend"], "external:test/model")


if __name__ == "__main__":
    unittest.main()
