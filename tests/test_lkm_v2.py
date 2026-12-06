"""Comprehensive tests for LKM v2: OKF v2 compiler, Teacher, NLU, Hybrid Retrieval,
Learned Reranker, Answer Composer, JSON Schema output, 6-step APIs, and Standalone Server.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from logicfoundry.artifact import pack, retrieve, unpack_bundle
from logicfoundry.compose import (
    compose_decision,
    compose_greeting,
    compose_retrieval,
    compose_unsupported,
    realize_json_output,
    stream_chunks,
)
from logicfoundry.nlu import correct_spelling, extract_slots, train_nlu, understand
from logicfoundry.okf import (
    anchor_blocks,
    chunk_raw_blocks,
    convert_to_okf,
    local_compile_okf,
    okf_candidates,
    parse_okf,
    render_okf_markdown,
    verify_okf_fidelity,
)
from logicfoundry.packs import equipment, lending
from logicfoundry.rank import build_tfidf_index, train_reranker
from logicfoundry.standalone import create_standalone_app
from logicfoundry.teacher import compile_knowledge


class OkfV2Tests(unittest.TestCase):
    def test_lossless_chunking_large_document(self):
        # 36,000+ chars across 30 pages -> must split into multiple chunks with zero truncation
        raw_blocks = [
            {
                "id": f"p{i}.0",
                "text": f"Page {i} policy clause: standard threshold is {10 + i} calendar days. " + ("detail " * 160),
                "locator": {"page": i, "bbox": [10, 10, 500, 100]},
            }
            for i in range(1, 31)
        ]
        chunks = chunk_raw_blocks(raw_blocks, max_chars=8000, overlap_blocks=1)
        self.assertGreaterEqual(len(chunks), 4)
        total_main_blocks = sum(len(c["blocks"]) for c in chunks)
        self.assertEqual(total_main_blocks, 30)
        # Overlap context present from chunk 2 onward
        self.assertEqual(chunks[0]["context"], [])
        self.assertEqual(len(chunks[1]["context"]), 1)

    def test_deepseek_json_mode_retry_cache_anchoring_and_fidelity(self):
        raw_blocks = [
            {
                "id": "1.0",
                "text": "Unopened hardware may be returned within 30 calendar days of delivery for a full refund.",
                "locator": {"page": 2, "bbox": [12, 34, 420, 90], "method": "text"},
            },
            {
                "id": "2.0",
                "text": "Urgent warranty claims with priority above 3 receive expedited dispatch.",
                "locator": {"page": 3, "bbox": [12, 100, 420, 150], "method": "text"},
            },
        ]
        good_json = {
            "type": "policy",
            "title": "Warranty Policy",
            "description": "Return windows and priority dispatch rules.",
            "tags": ["warranty", "returns", "dispatch"],
            "aliases": {"send back": "return window"},
            "entities": [{"id": "hardware", "type": "item", "names": ["hardware", "device"]}],
            "sections": [
                {
                    "slug": "return-window",
                    "title": "Return Window",
                    "kind": "rule",
                    "summary": "Unopened hardware can be returned within 30 calendar days for a full refund.",
                    "short_answer": "30 calendar days for unopened hardware.",
                    "keywords": ["refund", "30 days", "unopened hardware"],
                    "details": "Unopened hardware may be returned within 30 calendar days of delivery for a full refund.",
                    "steps": ["Keep hardware unopened", "Submit return within 30 days"],
                    "questions": ["What is the return window?", "Can I get a refund on unopened hardware?"],
                    "evidence_quotes": ["returned within 30 calendar days of delivery"],
                    "related": ["priority-dispatch"],
                    "conditions": [],
                },
                {
                    "slug": "priority-dispatch",
                    "title": "Priority Dispatch",
                    "kind": "rule",
                    "summary": "Priority above 3 gets expedited dispatch.",
                    "short_answer": "Expedited dispatch when priority > 3.",
                    "keywords": ["priority", "expedited", "dispatch"],
                    "details": "Urgent warranty claims with priority above 3 receive expedited dispatch.",
                    "steps": [],
                    "questions": ["When is expedited dispatch used?"],
                    "evidence_quotes": ["priority above 3 receive expedited dispatch"],
                    "related": ["return-window"],
                    "conditions": [
                        {
                            "goal": "dispatch",
                            "field": "priority",
                            "op": "gt",
                            "value": 3,
                            "outcome_field": "result",
                            "outcome": "expedited",
                            "explanation_template": "Because priority ({priority}) is above 3, dispatch is {result}.",
                        }
                    ],
                },
            ],
        }
        bad_resp = MagicMock()
        bad_resp.raise_for_status.return_value = None
        bad_resp.json.return_value = {"choices": [{"message": {"content": "not valid json"}}]}

        good_resp = MagicMock()
        good_resp.raise_for_status.return_value = None
        good_resp.json.return_value = {"choices": [{"message": {"content": json.dumps(good_json)}}]}

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            with patch("logicfoundry.okf.httpx.post", side_effect=[bad_resp, good_resp]) as mock_post:
                out = convert_to_okf(
                    "warranty.pdf",
                    raw_blocks,
                    api_key="sk-test",
                    cache_dir=cache_dir,
                    source_sha="sha-abc",
                )
            # Retried once after invalid JSON and succeeded
            self.assertEqual(mock_post.call_count, 2)
            self.assertFalse(out["cached"])
            self.assertTrue(out["verification"]["verified"])
            self.assertEqual(out["verification"]["grounded_ratio"], 1.0)
            # True PDF page/bbox preserved via quote anchoring!
            self.assertEqual(out["blocks"][0]["locator"]["page"], 2)
            self.assertEqual(out["blocks"][0]["locator"]["bbox"], [12, 34, 420, 90])
            self.assertEqual(out["blocks"][1]["locator"]["page"], 3)

            # Structured DeepSeek condition compiled directly into executable rule + template!
            cands = okf_candidates(out["meta"], out["blocks"], raw_blocks, okf_json=out["okf_json"])
            self.assertIn("dispatch", cands["goals"])
            self.assertTrue(any(r["goal"] == "dispatch" for r in cands["rules"]))
            self.assertTrue(cands["rule_templates"])

            # Second identical call hits deterministic cache (zero HTTP calls!)
            with patch("logicfoundry.okf.httpx.post") as mock_post2:
                out2 = convert_to_okf(
                    "warranty.pdf",
                    raw_blocks,
                    api_key="sk-test",
                    cache_dir=cache_dir,
                    source_sha="sha-abc",
                )
            mock_post2.assert_not_called()
            self.assertTrue(out2["cached"])
            self.assertEqual(out2["okf_markdown"], out["okf_markdown"])

    def test_fidelity_catches_hallucinated_numbers(self):
        raw = [{"id": "1", "text": "Loan duration is 14 calendar days for staff.", "locator": {"line": 1}}]
        hallucinated = [
            {
                "id": "okf-1",
                "title": "Loan duration",
                "summary": "Loan duration is 99 calendar days for staff under C-9999.",
                "text": "Loan duration is 99 calendar days for staff under C-9999.",
                "anchored": True,
            }
        ]
        ver = verify_okf_fidelity(hallucinated, raw)
        self.assertFalse(ver["verified"])
        tokens = {w["token"] for w in ver["fidelity_warnings"]}
        self.assertIn("99", tokens)
        self.assertIn("C-9999", tokens)

    def test_deepseek_model_from_env_and_dotenv(self):
        from logicfoundry.okf import deepseek_model
        from logicfoundry.teacher import _enrich_with_deepseek

        # Explicit env var takes precedence for both OKF conversion and Teacher enrichment
        fake_okf = MagicMock()
        fake_okf.raise_for_status.return_value = None
        fake_okf.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "type": "policy",
                                "title": "Test",
                                "description": "Desc",
                                "tags": ["test"],
                                "sections": [
                                    {
                                        "slug": "s1",
                                        "title": "Rule",
                                        "kind": "fact",
                                        "summary": "Priority is 3.",
                                        "short_answer": "Priority is 3.",
                                        "keywords": ["priority"],
                                        "details": "Priority is 3.",
                                        "questions": ["What is priority?"],
                                        "evidence_quotes": ["Priority is 3."],
                                    }
                                ],
                            }
                        )
                    }
                }
            ]
        }
        fake_teacher = MagicMock()
        fake_teacher.raise_for_status.return_value = None
        fake_teacher.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"goal_paraphrases": {}})}}]
        }

        with patch.dict(
            os.environ,
            {"DEEPSEEK_API_KEY": "sk-test", "DEEPSEEK_MODEL": "deepseek-custom-v2"},
            clear=False,
        ):
            self.assertEqual(deepseek_model(), "deepseek-custom-v2")
            with patch("logicfoundry.okf.httpx.post", return_value=fake_okf) as m_okf:
                out = convert_to_okf(
                    "doc.txt",
                    [{"id": "1", "text": "Priority is 3.", "locator": {"line": 1}}],
                )
            self.assertEqual(out["model"], "deepseek-custom-v2")
            self.assertEqual(m_okf.call_args.kwargs["json"]["model"], "deepseek-custom-v2")

            with patch("logicfoundry.teacher.httpx.post", return_value=fake_teacher) as m_t:
                _, status = _enrich_with_deepseek(equipment())
            self.assertEqual(status, "deepseek:deepseek-custom-v2")
            self.assertEqual(m_t.call_args.kwargs["json"]["model"], "deepseek-custom-v2")

        # When DEEPSEEK_MODEL is absent from os.environ, reads DEEPSEEK_MODEL from repo .env
        env_without = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DEEPSEEK_MODEL", "LF_NO_DOTENV")
        }
        with (
            patch.dict(os.environ, env_without, clear=True),
            patch(
                "logicfoundry.okf._read_dotenv",
                return_value={"DEEPSEEK_MODEL": "deepseek-flash"},
            ),
        ):
            self.assertEqual(deepseek_model(), "deepseek-flash")


class IntelligencePipelineTests(unittest.TestCase):
    def test_nlu_slots_spelling_context_and_no_goal_explosion(self):
        m = equipment()
        compiled = compile_knowledge(m, use_deepseek=False)
        nlu = train_nlu(m, compiled)

        # Spelling correction fixes typos into domain vocab
        fixed, corrs = correct_spelling("what is the standard notce windw?", nlu["vocab"])
        self.assertIn("notice", fixed.lower())
        self.assertIn("window", fixed.lower())
        self.assertTrue(corrs)

        # Understands natural query with typo
        u1 = understand(m, "What is the standard notce windw?", nlu_data=nlu)
        self.assertEqual(u1["goal"], "notice_window")

        # Natural dates + number words + pending reply extraction
        slots = extract_slots(
            m,
            "incident date was May 2, 2026 and notice date was 2026-06-09",
            slot_synonyms=nlu["slot_synonyms"],
        )
        self.assertEqual(slots["incident_date"], "2026-05-02")
        self.assertEqual(slots["notice_date"], "2026-06-09")

        # What-if mode inherits prior goal and does not crash
        state = {"goal": "route_notice", "case_id": "C-1042", "facts": {"elapsed_days": 38}}
        u_sim = understand(m, "what if elapsed days is 42", nlu_data=nlu, state=state)
        self.assertEqual(u_sim["mode"], "simulate")
        self.assertEqual(u_sim["goal"], "route_notice")
        self.assertEqual(u_sim["facts"]["elapsed_days"], 42)

        # Correction invalidates derived elapsed_days when incident_date changes
        state2 = {
            "goal": "route_notice",
            "facts": {"incident_date": "2026-05-02", "notice_date": "2026-06-09", "elapsed_days": 38},
        }
        u_corr = understand(
            m, "actually incident date was 2026-06-01", nlu_data=nlu, state=state2
        )
        self.assertEqual(u_corr["facts"]["incident_date"], "2026-06-01")
        self.assertNotIn("elapsed_days", u_corr["facts"])

        # Dialogue acts
        self.assertEqual(understand(m, "hi", nlu_data=nlu)["route"], "greeting")
        self.assertEqual(
            understand(m, "compare standard intake vs specialist", nlu_data=nlu)["dialogue_act"],
            "compare",
        )
        self.assertEqual(
            understand(m, "how do I submit a claim?", nlu_data=nlu)["dialogue_act"],
            "procedure",
        )

    def test_hybrid_retrieval_rerank_graph_compose_and_json_schema(self):
        raw_blocks = [
            {
                "id": "1",
                "text": "Laptops may be borrowed by staff for up to 14 calendar days.",
                "locator": {"line": 1},
            },
            {
                "id": "2",
                "text": "Projectors may be borrowed for up to 7 calendar days.",
                "locator": {"line": 2},
            },
            {
                "id": "3",
                "text": "Late return procedure requires notifying the desk, returning hardware within 48 hours, and signing the log.",
                "locator": {"line": 3},
            },
        ]
        compiled_okf = local_compile_okf("loans.txt", raw_blocks)
        cands = okf_candidates(compiled_okf["meta"], compiled_okf["blocks"], raw_blocks)
        model = {
            "format": "lkm/2.0",
            "fields": cands["fields"],
            "goals": cands["goals"],
            "rules": cands["rules"],
            "blocks": compiled_okf["blocks"],
            "aliases": cands["aliases"],
            "tools": {},
            "issues": [],
            "examples": [],
        }
        comp = compile_knowledge(model, use_deepseek=False)
        nlu = train_nlu(model, comp)
        tfidf = build_tfidf_index(model["blocks"], comp["questions_by_block"])
        reranker = train_reranker(model["blocks"], comp["questions_by_block"], tfidf)
        extras = {
            "graph": comp["graph"],
            "questions_by_block": comp["questions_by_block"],
            "answers": comp["answers"],
            "templates": comp["rule_templates"],
            "auto_tests": comp["auto_tests"],
            "nlu": nlu,
            "tfidf": tfidf,
            "reranker": reranker,
        }
        # Byte-reproducible signed .lkm v2.0 archive!
        raw1 = pack(model, extras=extras)
        raw2 = pack(copy.deepcopy(model), extras=copy.deepcopy(extras))
        self.assertEqual(raw1, raw2)
        m2, db, ex2 = unpack_bundle(raw1)
        self.assertEqual(ex2["format"], "lkm/2.0")

        vis = {b["id"] for b in m2["blocks"]}
        hits = retrieve(
            m2,
            db,
            "how many days can staff keep a laptop",
            vis,
            k=3,
            tfidf_index=ex2["tfidf"],
            reranker=ex2["reranker"],
            graph=ex2["graph"],
            dialogue_act="lookup",
            questions_by_block=ex2["questions_by_block"],
            use_mmr=True,
        )
        self.assertTrue(hits)
        self.assertIn("14", hits[0]["text"])

        # Compose frames + JSON Schema realization
        frame = compose_retrieval(
            "how many days can staff keep a laptop",
            hits,
            dialogue_act="lookup",
            answer_bank=ex2["answers"],
        )
        self.assertIn("14", frame["text"])
        self.assertTrue(frame["citations"])

        schema_rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "loan_answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "sources": {"type": "array"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["summary", "sources"],
                },
            },
        }
        js = json.loads(
            realize_json_output(
                frame,
                {"status": "answered", "goal": "knowledge_retrieval", "citations": frame["citations"]},
                nlu_info={"dialogue_act": "lookup", "act_confidence": 0.9},
                response_format=schema_rf,
            )
        )
        self.assertIn("14", js["summary"])
        self.assertEqual(js["sources"], frame["citations"])
        self.assertIsInstance(js["confidence"], float)
        # Natural streaming preserves full text cleanly
        self.assertEqual("".join(stream_chunks(frame["text"])), frame["text"])

        # Standalone zero-DB CPU server loads exported .lkm directly!
        with tempfile.TemporaryDirectory() as td:
            lkm_file = Path(td) / "loans.lkm"
            lkm_file.write_bytes(raw1)
            sa = create_standalone_app(lkm_file, model_name="loans-standalone")
            client = TestClient(sa)
            self.assertEqual(client.get("/health/live").status_code, 200)
            r_text = client.post(
                "/v1/chat/completions",
                json={
                    "model": "loans-standalone",
                    "messages": [{"role": "user", "content": "How long can staff borrow a laptop?"}],
                },
            )
            self.assertEqual(r_text.status_code, 200)
            self.assertIn("14", r_text.json()["choices"][0]["message"]["content"])

            # Off-topic query abstains cleanly instead of hallucinating!
            r_oos = client.post(
                "/v1/chat/completions",
                json={
                    "model": "loans-standalone",
                    "messages": [{"role": "user", "content": "Give me a recipe for chocolate cake"}],
                },
            )
            self.assertEqual(r_oos.status_code, 200)
            self.assertIn(
                "outside this model",
                r_oos.json()["choices"][0]["message"]["content"].lower(),
            )

            # JSON output mode works on standalone server too!
            r_json = client.post(
                "/v1/chat/completions",
                json={
                    "model": "loans-standalone",
                    "messages": [{"role": "user", "content": "How long can staff borrow a laptop?"}],
                    "response_format": {"type": "json_object"},
                },
            )
            self.assertEqual(r_json.status_code, 200)
            parsed = json.loads(r_json.json()["choices"][0]["message"]["content"])
            self.assertEqual(parsed["status"], "answered")
            self.assertIn("14", parsed["answer"])
            self.assertTrue(parsed["citations"])


class SixStepFlowApiTests(unittest.TestCase):
    def test_full_six_step_workflow_api(self):
        """End-to-end test of Create -> Upload OKF -> Edit OKF -> Compile -> Quick-Build -> Preview Chat -> Feedback -> Export."""
        from logicfoundry.app import create
        from logicfoundry.jobs import work
        from logicfoundry.storage import init, put, token, get

        init()
        if not get("_system", "tenants", "t6", True):
            put("_system", "tenants", {}, "t6")
        key = token("t6", "builder-author", "author")
        headers = {"Authorization": f"Bearer {key}"}
        client = TestClient(create("all"))

        # Step 1: Quick-create project & model in Simple mode
        r1 = client.post(
            "/lkm/v1/quick-models",
            headers=headers,
            json={
                "name": "Support Desk LKM",
                "description": "Service desk priority and definitions",
                "workflow_mode": "simple",
                "sample_questions": ["What is service desk?"],
            },
        )
        self.assertEqual(r1.status_code, 201, r1.text)
        mid = r1.json()["model"]["id"]

        # Step 2: Upload document -> converts to OKF (offline deterministic when no DeepSeek key in test)
        doc_bytes = (
            b"For dispatch, if priority is at most 3, return ordinary.\n"
            b"For dispatch, if priority is above 3, return expedited.\n"
            b"Service desk means the equipment support team.\n"
        )
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False):
            r2 = client.post(
                f"/lkm/v1/models/{mid}/sources",
                headers=headers,
                files={"file": ("desk.txt", doc_bytes, "text/plain")},
            )
            self.assertEqual(r2.status_code, 202, r2.text)
            sid = r2.json()["source"]
            while work("t6"):
                pass

        srcs = client.get(f"/lkm/v1/models/{mid}/sources", headers=headers).json()
        self.assertEqual(len(srcs), 1)
        self.assertEqual(srcs[0]["status"], "ready")
        self.assertTrue(srcs[0]["okf_markdown"])

        # Step 2b: Edit OKF directly via PUT /sources/{sid}/okf
        edited_md = srcs[0]["okf_markdown"] + "\n## Escalation Contact {#escalation}\n- **Kind:** fact\n- **Summary:** Escalation requests go to tier 2 within 2 hours.\n- **Questions:**\n  - Who handles escalations?\n"
        r2b = client.put(
            f"/lkm/v1/sources/{sid}/okf",
            headers=headers,
            json={"okf_markdown": edited_md},
        )
        self.assertEqual(r2b.status_code, 200, r2b.text)
        self.assertEqual(r2b.json()["okf_provider"], "edited")

        # Step 3: One-click Compile
        r3 = client.post(
            f"/lkm/v1/models/{mid}/compile",
            headers=headers,
            json={"use_deepseek_teacher": False},
        )
        self.assertEqual(r3.status_code, 200, r3.text)
        rep = r3.json()["report"]
        self.assertGreaterEqual(rep["concepts"], 2)
        self.assertGreaterEqual(rep["rules"], 2)
        self.assertGreater(rep["questions"], 0)

        # Step 4: One-click Quick-Build (no reviewer switch required in Simple mode!)
        r4 = client.post(
            f"/lkm/v1/models/{mid}/quick-build",
            headers=headers,
            json={"auto_preview": True},
        )
        self.assertEqual(r4.status_code, 202, r4.text)
        bid = r4.json()["id"]
        preview_alias = r4.json()["preview_alias"]
        while work("t6"):
            pass

        build_info = client.get(f"/lkm/v1/builds/{bid}", headers=headers).json()
        self.assertEqual(build_info["status"], "qualified")
        self.assertGreaterEqual(build_info["scorecard"]["overall_score"], 75.0)

        # Step 5: Live Playground chat against auto-published :preview alias!
        r5 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": preview_alias,
                "messages": [{"role": "user", "content": "dispatch priority=5"}],
            },
        )
        self.assertEqual(r5.status_code, 200, r5.text)
        self.assertIn("expedited", r5.json()["choices"][0]["message"]["content"].lower())

        # Knowledge retrieval question against edited OKF section in JSON mode!
        r5b = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": preview_alias,
                "messages": [{"role": "user", "content": "Who handles escalations?"}],
                "response_format": {"type": "json_object"},
            },
        )
        self.assertEqual(r5b.status_code, 200, r5b.text)
        parsed = json.loads(r5b.json()["choices"][0]["message"]["content"])
        self.assertIn("tier 2", parsed["answer"].lower())

        # Record feedback
        r5c = client.post(
            f"/lkm/v1/models/{mid}/feedback",
            headers=headers,
            json={
                "query": "dispatch priority=5",
                "answer": "expedited",
                "goal": "dispatch",
                "output": {"result": "expedited"},
                "facts": {"priority": 5},
                "rating": "up",
            },
        )
        self.assertEqual(r5c.status_code, 201, r5c.text)
        self.assertTrue(r5c.json()["added_example"])

        # Step 6: Export signed .lkm AND OKF .zip bundle!
        r6a = client.get(f"/lkm/v1/builds/{bid}/export", headers=headers)
        self.assertEqual(r6a.status_code, 200)
        self.assertTrue(r6a.content.startswith(b"PK"))
        r6b = client.get(f"/lkm/v1/models/{mid}/export-okf", headers=headers)
        self.assertEqual(r6b.status_code, 200)
        self.assertTrue(r6b.content.startswith(b"PK"))


if __name__ == "__main__":
    unittest.main()
