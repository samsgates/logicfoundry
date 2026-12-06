"""Tests for the llama.cpp Thinking Engine (Qwen3.5-0.8B) + LKM Hybrid Intelligence pipeline."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from logicfoundry.artifact import pack
from logicfoundry.compose import compose_retrieval
from logicfoundry.okf import local_compile_okf, okf_candidates
from logicfoundry.packs import equipment
from logicfoundry.rank import build_tfidf_index, train_reranker
from logicfoundry.standalone import create_standalone_app
from logicfoundry.teacher import compile_knowledge
from logicfoundry.nlu import train_nlu, understand
from logicfoundry.thinking import (
    ENGINE,
    ThinkingEngine,
    hybrid_nlu_assist,
    hybrid_retrieve_with_expansion,
    hybrid_synthesize,
    resolve_thinking_model,
    strip_thinking_tags,
    thinking_model_name,
    verify_slm_output,
)


class ThinkingUnitTests(unittest.TestCase):
    def test_resolve_thinking_model_reads_dotenv_and_specs(self):
        env_no_tm = {k: v for k, v in os.environ.items() if k != "THINKING_MODEL"}
        with patch.dict(os.environ, env_no_tm, clear=True):
            self.assertEqual(thinking_model_name(), "Qwen3.5-0.8B")

        info = resolve_thinking_model("Qwen3.5-0.8B", "Q4_K_M")
        self.assertEqual(info["repo"], "unsloth/Qwen3.5-0.8B-GGUF")
        self.assertEqual(info["filename"], "Qwen3.5-0.8B-Q4_K_M.gguf")
        self.assertIn("huggingface.co/unsloth/Qwen3.5-0.8B-GGUF", info["download_url"])

        info_q = resolve_thinking_model("Qwen3.5-0.8B:Q4_0")
        self.assertEqual(info_q["filename"], "Qwen3.5-0.8B-Q4_0.gguf")

        local = resolve_thinking_model("/tmp/custom-model.gguf")
        self.assertEqual(local["filename"], "custom-model.gguf")
        self.assertIsNone(local["download_url"])

    def test_strip_thinking_tags(self):
        clean, trace = strip_thinking_tags(
            "<think>Check 30 days threshold first.</think>\nThe standard notice window is 30 days [B1]."
        )
        self.assertEqual(clean, "The standard notice window is 30 days [B1].")
        self.assertIn("30 days threshold", trace)

        # Unclosed <think> handled safely
        clean2, trace2 = strip_thinking_tags("Answer: 14 days.<think>partial thought")
        self.assertEqual(clean2, "Answer: 14 days.")
        self.assertEqual(trace2, "partial thought")

    def test_fidelity_gate_catches_hallucinations_and_contradictions(self):
        ctx = "[B1] Use standard intake when the notice arrives within 30 calendar days of the incident."
        # Grounded reply passes and auto-appends missing citation
        ok, cleaned, viols = verify_slm_output(
            "You have 30 calendar days from the incident for standard intake.",
            ctx,
            required_citations=["B1"],
        )
        self.assertTrue(ok)
        self.assertEqual(viols, [])
        self.assertIn("[B1]", cleaned)

        # Hallucinated number fails
        ok2, _, viols2 = verify_slm_output(
            "You have 45 calendar days for standard intake.",
            ctx,
            required_citations=["B1"],
        )
        self.assertFalse(ok2)
        self.assertTrue(any("45" in v for v in viols2))

        # Contradicted authoritative LKM decision fails
        ok3, _, viols3 = verify_slm_output(
            "This notice goes to specialist review within 30 days.",
            ctx,
            expected_output={"route": "standard"},
            required_citations=["B1"],
        )
        self.assertFalse(ok3)
        self.assertTrue(any("standard" in v for v in viols3))

    def test_mocked_hybrid_pipeline_and_fidelity_fallback(self):
        eng = ThinkingEngine("http://127.0.0.1:19999")
        # Mock health + synthesis
        with patch.object(eng, "is_available", return_value=True):
            # 1. Grounded synthesis succeeds and caches
            with patch.object(
                eng,
                "_chat",
                return_value={
                    "text": "Staff may borrow laptops for up to 14 calendar days [okf-1].",
                    "thinking_trace": "",
                    "elapsed_ms": 220.0,
                    "tokens_per_sec": 35.0,
                    "prompt_tokens": 90,
                    "completion_tokens": 14,
                },
            ) as mock_chat:
                det_frame = {
                    "text": "Laptops: 14 days [okf-1]",
                    "frame": "lookup",
                    "reasons": [],
                    "citations": ["okf-1"],
                }
                passages = [
                    {
                        "id": "okf-1",
                        "title": "Laptop Loans",
                        "text": "Staff may borrow laptops for up to 14 calendar days.",
                        "score": 0.9,
                    }
                ]
                out_frame, meta = hybrid_synthesize(
                    "How long can I borrow a laptop?",
                    det_frame,
                    passages=passages,
                    effort="fast",
                    engine=eng,
                )
                self.assertTrue(meta["used"])
                self.assertTrue(meta["fidelity_verified"])
                self.assertFalse(meta["cached"])
                self.assertIn("14 calendar days", out_frame["text"])
                self.assertEqual(mock_chat.call_count, 1)

                # Second identical call hits LRU cache -> zero extra llama.cpp calls!
                out_frame2, meta2 = hybrid_synthesize(
                    "How long can I borrow a laptop?",
                    det_frame,
                    passages=passages,
                    effort="fast",
                    engine=eng,
                )
                self.assertTrue(meta2["cached"])
                self.assertEqual(out_frame2["text"], out_frame["text"])
                self.assertEqual(mock_chat.call_count, 1)

            # 2. Hallucinated SLM response triggers instant Fidelity Fallback to deterministic Composer!
            with patch.object(
                eng,
                "_chat",
                return_value={
                    "text": "Staff may borrow laptops for up to 90 calendar days [okf-1].",
                    "thinking_trace": "",
                    "elapsed_ms": 210.0,
                    "tokens_per_sec": 34.0,
                    "prompt_tokens": 90,
                    "completion_tokens": 14,
                },
            ):
                det_frame = {
                    "text": "Deterministic answer: 14 days [okf-1]",
                    "frame": "lookup",
                    "reasons": [],
                    "citations": ["okf-1"],
                }
                out_fb, meta_fb = hybrid_synthesize(
                    "Different wording: max laptop duration?",
                    det_frame,
                    passages=passages,
                    effort="fast",
                    engine=eng,
                )
                self.assertTrue(meta_fb["fidelity_fallback"])
                self.assertFalse(meta_fb["fidelity_verified"])
                self.assertEqual(out_fb["text"], det_frame["text"])


class LiveQwen35HybridTests(unittest.TestCase):
    """End-to-end tests against real local llama.cpp running Qwen3.5-0.8B on CPU."""

    def setUp(self):
        if not ENGINE.is_available(force=True):
            self.skipTest("Local llama-server is not running on THINKING_URL")

    def test_live_slm_plus_lkm_standalone_and_json_schema(self):
        raw_blocks = [
            {
                "id": "1",
                "text": "Laptops may be borrowed by staff for up to 14 calendar days. Renewals require desk approval before day 14.",
                "locator": {"line": 1},
            },
            {
                "id": "2",
                "text": "Projectors may be borrowed for up to 7 calendar days with an approved booking.",
                "locator": {"line": 2},
            },
            {
                "id": "3",
                "text": "Late return procedure requires notifying the equipment desk immediately, returning the hardware within 48 hours, and signing the intake log.",
                "locator": {"line": 3},
            },
        ]
        okf_out = local_compile_okf("desk-loans.txt", raw_blocks)
        cands = okf_candidates(okf_out["meta"], okf_out["blocks"], raw_blocks)
        model = {
            "format": "lkm/2.0",
            "fields": cands["fields"],
            "goals": cands["goals"],
            "rules": cands["rules"],
            "blocks": okf_out["blocks"],
            "aliases": cands["aliases"],
            "tools": {},
            "issues": [],
            "examples": [],
        }
        comp = compile_knowledge(model, use_deepseek=False)
        nlu = train_nlu(model, comp)
        tfidf = build_tfidf_index(model["blocks"], comp["questions_by_block"])
        reranker = train_reranker(model["blocks"], comp["questions_by_block"], tfidf)
        raw_lkm = pack(
            model,
            extras={
                "graph": comp["graph"],
                "questions_by_block": comp["questions_by_block"],
                "answers": comp["answers"],
                "templates": comp["rule_templates"],
                "auto_tests": comp["auto_tests"],
                "nlu": nlu,
                "tfidf": tfidf,
                "reranker": reranker,
            },
        )
        with tempfile.TemporaryDirectory() as td:
            lkm_path = Path(td) / "desk-loans.lkm"
            lkm_path.write_bytes(raw_lkm)
            client = TestClient(create_standalone_app(lkm_path, model_name="desk-loans"))

            # 1. Natural grounded question (SLM + LKM Fast mode)
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "desk-loans",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Can staff keep a laptop for two weeks and how do renewals work?",
                        }
                    ],
                    "thinking": "fast",
                },
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            ans1 = r1.json()["choices"][0]["message"]["content"]
            self.assertIn("14", ans1)
            self.assertIn("[", ans1)

            # 2. Structured JSON Schema via llama.cpp GBNF grammar + LKM Fidelity Gate
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "desk-loans",
                    "messages": [
                        {"role": "user", "content": "How many days can I borrow a projector?"}
                    ],
                    "thinking": "fast",
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "projector_policy",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "max_days": {"type": "integer"},
                                    "summary": {"type": "string"},
                                },
                                "required": ["max_days", "summary"],
                            },
                        },
                    },
                },
            )
            self.assertEqual(r2.status_code, 200, r2.text)
            parsed2 = json.loads(r2.json()["choices"][0]["message"]["content"])
            self.assertEqual(parsed2["max_days"], 7)

            # 3. Off-topic query still abstains cleanly without SLM hallucinating!
            r3 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "desk-loans",
                    "messages": [
                        {"role": "user", "content": "Give me a recipe for chocolate cake"}
                    ],
                    "thinking": "auto",
                },
            )
            self.assertEqual(r3.status_code, 200)
            self.assertIn("outside this model", r3.json()["choices"][0]["message"]["content"].lower())


if __name__ == "__main__":
    unittest.main()
