"""Dataset -> LKM compilation, enterprise domain profiles and large-corpus retrieval."""

from __future__ import annotations

import json
import os
import random
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from logicfoundry.artifact import pack, retrieve, unpack_bundle
from logicfoundry.datasets import (
    compile_dataset,
    dataset_candidates,
    extract_dataset,
    max_upload_bytes,
)
from logicfoundry.domains import (
    PROFILES,
    get_profile,
    redact,
    validate_domain,
    with_disclaimer,
)
from logicfoundry.packs import empty
from logicfoundry.rank import build_tfidf_index, tfidf_search, train_reranker
from logicfoundry.teacher import compile_knowledge

ROOT = Path(__file__).resolve().parents[1]


def jsonl(rows):
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


class DatasetFormats(unittest.TestCase):
    def test_question_answer_jsonl_merges_paraphrases_and_flags_conflicts(self):
        raw = extract_dataset(
            "banking-faq.jsonl", (ROOT / "fixtures" / "banking-faq.jsonl").read_bytes()
        )
        self.assertEqual(len(raw), 25)
        self.assertEqual(raw[0]["locator"]["row"], 1)
        out = compile_dataset("banking-faq.jsonl", raw)
        stats = out["stats"]
        self.assertEqual(stats["records"], 25)
        self.assertEqual(stats["sections"], 13)
        self.assertEqual(stats["merged_paraphrases"], 12)
        self.assertEqual(stats["conflicts"], 1)
        overdraft = out["blocks"][0]
        self.assertEqual(overdraft["kind"], "faq")
        self.assertIn("$25 per item", overdraft["text"])
        self.assertEqual(overdraft["locator"]["rows"], [1, 2, 3])
        self.assertTrue(overdraft["anchored"])
        self.assertIn("fees", overdraft["tags"])
        self.assertIn("Conflicting answers", out["issues"][0]["message"])
        self.assertTrue(out["verification"]["verified"])
        self.assertTrue(out["okf_markdown"].startswith("---"))

    def test_holdout_is_deterministic_and_never_empties_a_section(self):
        rows = [
            {"question": f"How do I do task {i} variant {v}?", "answer": f"Task {i} is done in the portal."}
            for i in range(40)
            for v in range(3)
        ]
        raw = extract_dataset("t.jsonl", jsonl(rows))
        a = compile_dataset("t.jsonl", raw, holdout=True)
        b = compile_dataset("t.jsonl", raw, holdout=True)
        held = [x.get("heldout_questions") for x in a["blocks"]]
        self.assertEqual(held, [x.get("heldout_questions") for x in b["blocks"]])
        self.assertGreater(a["stats"]["heldout_questions"], 0)
        for blk in a["blocks"]:
            self.assertTrue(blk["questions"])
            for q in blk.get("heldout_questions") or []:
                self.assertNotIn(q, blk["questions"])
        none = compile_dataset("t.jsonl", raw, holdout=False)
        self.assertEqual(none["stats"]["heldout_questions"], 0)

    def test_instruction_chat_sharegpt_and_prompt_completion(self):
        rows = [
            {"instruction": "Explain the claim window", "input": "for auto policies", "output": "Auto claims must be reported within 30 days."},
            {"messages": [
                {"role": "system", "content": "You are a telecom agent."},
                {"role": "user", "content": "How much is roaming in Europe?"},
                {"role": "assistant", "content": "EU roaming is included at no extra cost."},
                {"role": "user", "content": "And in the US?"},
                {"role": "assistant", "content": "US roaming costs $10 per day."},
            ]},
            {"conversations": [
                {"from": "human", "value": "What is the return window?"},
                {"from": "gpt", "value": "Items can be returned within 30 days of delivery."},
            ]},
            {"prompt": "Clinic hours?", "completion": "The clinic is open 8 AM to 6 PM on weekdays."},
            "not a record",
        ]
        raw = extract_dataset("mixed.json", json.dumps({"data": rows}).encode())
        self.assertEqual(len(raw), 5)
        self.assertEqual(raw[0]["record"]["question"], "Explain the claim window\nfor auto policies")
        self.assertEqual(raw[1]["locator"]["turn"], 1)
        self.assertEqual(raw[2]["record"]["answer"], "US roaming costs $10 per day.")
        self.assertEqual(raw[0]["locator"]["skipped_records"], 1)
        out = compile_dataset("mixed.json", raw)
        self.assertEqual(
            out["stats"]["formats"],
            {"instruction": 1, "chat": 2, "sharegpt": 1, "prompt_completion": 1},
        )
        self.assertEqual(out["stats"]["skipped_records"], 1)

    def test_csv_table_rows_become_fact_sections(self):
        data = (
            "plan_name,monthly_price,data,roaming\n"
            "Basic,$15,5 GB,Not included\n"
            "Unlimited Plus,$55,Unlimited,EU included\n"
        ).encode()
        raw = extract_dataset("plans.csv", data)
        out = compile_dataset("plans.csv", raw)
        self.assertEqual(out["stats"]["fact_sections"], 2)
        plus = out["blocks"][1]
        self.assertEqual(plus["title"], "Unlimited Plus")
        self.assertIn("monthly_price: $55", plus["text"])
        self.assertIn("What is the monthly price of Unlimited Plus?", plus["questions"])
        self.assertEqual(plus["locator"]["row"], 3)

    def test_csv_question_answer_columns_and_bad_input(self):
        data = 'Question,Answer,Topic\n"Is parking free?","Yes, parking is free for patients.",facilities\n'.encode()
        raw = extract_dataset("faq.csv", data)
        self.assertEqual(raw[0]["record"]["category"], "facilities")
        from logicfoundry.engine import Invalid

        with self.assertRaises(Invalid):
            extract_dataset("bad.jsonl", b"{not json}\n{also not}\n")
        with self.assertRaises(Invalid):
            extract_dataset("empty.json", b"[]")

    def test_decision_rules_are_extracted_but_faqs_stay_retrieval(self):
        rows = [
            {"question": "How is dispatch decided?", "answer": "For dispatch, if priority is above 3, return expedited."},
            {"question": "What does LKM mean?", "answer": "LKM means logical knowledge model."},
        ]
        out = compile_dataset("r.jsonl", extract_dataset("r.jsonl", jsonl(rows)))
        cands = dataset_candidates(out["blocks"], out["issues"])
        self.assertEqual(set(cands["goals"]), {"dispatch"})
        self.assertEqual(len(cands["rules"]), 1)
        self.assertIn("priority", cands["fields"])

    def test_dataset_upload_limit_is_separate(self):
        with patch.dict(os.environ, {"LF_MAX_DATASET_MB": "7", "LF_MAX_DOCUMENT_MB": "3"}):
            self.assertEqual(max_upload_bytes("a.jsonl"), 7 * 1024**2)
            self.assertEqual(max_upload_bytes("a.pdf"), 3 * 1024**2)


class DomainProfiles(unittest.TestCase):
    def test_all_enterprise_domains_exist(self):
        self.assertTrue({"general", "medical", "banking", "ecommerce", "insurance", "telecom"} <= set(PROFILES))
        self.assertEqual(validate_domain("Banking"), "banking")
        with self.assertRaises(ValueError):
            validate_domain("casino")
        self.assertEqual(get_profile(None).id, "general")

    def test_redaction(self):
        text = (
            "Card 4111 1111 1111 1111, not 4111 1111 1111 1112. Mail jo@example.com, "
            "call +1 415-555-0100, IBAN GB82 WEST 1234 5698 7654 32, IMEI 490154203237518, "
            "MRN: 88231, DOB 04/12/1980, account number 12345678."
        )
        out, counts = redact(text)
        self.assertIn("[CARD]", out)
        self.assertNotIn("not [CARD]", out)  # fails Luhn: not labelled as a card
        self.assertNotIn("jo@example.com", out)
        self.assertNotIn("GB82", out)
        self.assertIn("IMEI [IMEI]", out)
        self.assertIn("MRN: [MRN]", out)
        self.assertIn("DOB [DOB]", out)
        self.assertIn("account number [ACCOUNT]", out)
        self.assertNotIn("415-555-0100", out)
        self.assertEqual(counts["card"], 1)
        # Profiles only apply their own detectors.
        self.assertIn("88231", get_profile("banking").redact_text("MRN: 88231"))
        self.assertNotIn("88231", get_profile("medical").redact_text("MRN: 88231"))
        # Ordinary policy numbers and amounts survive.
        self.assertEqual(redact("The fee is $25 and 30 days.")[0], "The fee is $25 and 30 days.")

    def test_escalations(self):
        med = get_profile("medical")
        self.assertEqual(med.check_escalation("I have crushing chest pain").name, "medical_emergency")
        self.assertIsNone(med.check_escalation("When is the clinic open?"))
        bank = get_profile("banking")
        self.assertEqual(bank.check_escalation("my card was stolen yesterday").name, "fraud")
        self.assertEqual(get_profile("general").check_escalation("I want to kill myself").name, "crisis")
        self.assertEqual(get_profile("telecom").check_escalation("I can't call 911").name, "emergency_calling")

    def test_disclaimer_only_on_answered(self):
        prof = get_profile("medical")
        self.assertTrue(with_disclaimer("Open 8-6.", prof, "answered", "knowledge_retrieval").endswith(prof.disclaimer))
        self.assertEqual(with_disclaimer("Which?", prof, "clarify", None), "Which?")
        self.assertEqual(with_disclaimer("Hi", prof, "answered", "greeting"), "Hi")
        self.assertEqual(with_disclaimer("x", get_profile("ecommerce"), "answered", "g"), "x")


class LargeCorpusRetrieval(unittest.TestCase):
    @staticmethod
    def corpus(n, seed=3):
        rnd = random.Random(seed)
        vocab = [f"w{i}" for i in range(900)] + "refund claim premium roaming invoice balance".split()
        m = empty()
        for i in range(n):
            w = rnd.sample(vocab, 10)
            m["blocks"].append(
                {
                    "id": f"b{i:05d}",
                    "title": " ".join(w[:3]),
                    "kind": "faq",
                    "summary": " ".join(w[:6]),
                    "text": " ".join(w),
                    "questions": [f"what about {w[0]} {w[4]}"],
                    "tags": w[:2],
                    "locator": {"row": i},
                }
            )
        return m

    def test_inverted_index_matches_full_scan(self):
        from logicfoundry.nlu import featurize
        import math

        m = self.corpus(300)
        c = compile_knowledge(m)
        tf = build_tfidf_index(m["blocks"], c["questions_by_block"])
        allowed = {b["id"] for b in m["blocks"][::2]}
        for q in ("what about w5 refund", "premium w17 w300", "w1"):
            idf = tf["idf"]
            qf = featurize(q)
            qv = {k: v * idf[k] for k, v in qf.items() if k in idf}
            n = math.sqrt(sum(v * v for v in qv.values()))
            qv = {k: v / n for k, v in qv.items()}
            brute = []
            for bid in sorted(allowed):
                dot = sum(v * tf["vectors"][bid].get(k, 0.0) for k, v in qv.items())
                if dot > 0.01:
                    brute.append((bid, round(dot, 6)))
            brute.sort(key=lambda x: (-x[1], x[0]))
            self.assertEqual(tfidf_search(tf, q, allowed, limit=20), brute[:20])

    def test_reranker_training_is_bounded_on_large_models(self):
        m = self.corpus(2500)
        c = compile_knowledge(m)
        tf = build_tfidf_index(m["blocks"], c["questions_by_block"])
        start = time.time()
        rr = train_reranker(m["blocks"], c["questions_by_block"], tf)
        self.assertLess(time.time() - start, 60)
        self.assertLessEqual(rr["trained_pairs"], 600 * 2 * 3)
        self.assertGreater(rr["trained_pairs"], 0)

    def test_retrieval_respects_visibility_and_whole_word_aliases(self):
        m = self.corpus(50)
        m["blocks"].append(
            {"id": "apr-block", "title": "Annual percentage rate", "kind": "faq", "summary": "The annual percentage rate is 21.49%.", "text": "The annual percentage rate is 21.49%.", "tags": [], "locator": {}}
        )
        m["aliases"] = {"apr": "annual percentage rate"}
        raw = pack(m)
        model, db, _ = unpack_bundle(raw)
        all_ids = {b["id"] for b in model["blocks"]}
        hit = retrieve(model, db, "what is the apr", all_ids, k=3)
        self.assertEqual(hit[0]["id"], "apr-block")
        hidden = retrieve(model, db, "what is the apr", all_ids - {"apr-block"}, k=3)
        self.assertNotIn("apr-block", [h["id"] for h in hidden])
        # "apr" inside "approve" must not expand to the alias.
        approve = retrieve(model, db, "approve w1", all_ids, k=50)
        self.assertNotIn("apr-block", [h["id"] for h in approve])


class DatasetToLkmApi(unittest.TestCase):
    def test_banking_dataset_end_to_end(self):
        from logicfoundry.app import create
        from logicfoundry.jobs import work
        from logicfoundry.storage import get, init, put, token

        init()
        tenant = "t-ent-" + str(int(time.time() * 1000))
        put("_system", "tenants", {}, tenant)
        headers = {"Authorization": f"Bearer {token(tenant, 'ent-author', 'author')}"}
        client = TestClient(create("all"))

        domains = client.get("/lkm/v1/domains", headers=headers)
        self.assertEqual(domains.status_code, 200)
        self.assertIn("banking", {d["id"] for d in domains.json()})

        bad = client.post("/lkm/v1/quick-models", headers=headers, json={"name": "X", "domain": "casino"})
        self.assertEqual(bad.status_code, 422)

        created = client.post(
            "/lkm/v1/quick-models",
            headers=headers,
            json={"name": "Retail Banking FAQ", "domain": "banking"},
        )
        self.assertEqual(created.status_code, 201, created.text)
        mid = created.json()["model"]["id"]
        self.assertEqual(created.json()["model"]["domain"], "banking")

        up = client.post(
            f"/lkm/v1/models/{mid}/sources",
            headers=headers,
            files={"file": ("banking-faq.jsonl", (ROOT / "fixtures" / "banking-faq.jsonl").read_bytes(), "application/jsonl")},
        )
        self.assertEqual(up.status_code, 202, up.text)
        while work(tenant):
            pass
        src = client.get(f"/lkm/v1/models/{mid}/sources", headers=headers).json()[0]
        self.assertEqual(src["status"], "ready", src.get("error"))
        self.assertEqual(src["okf_provider"], "local:dataset")
        self.assertEqual(src["verification"]["dataset"]["sections"], 13)

        unsupported = client.post(
            f"/lkm/v1/models/{mid}/sources",
            headers=headers,
            files={"file": ("x.exe", b"MZ", "application/octet-stream")},
        )
        self.assertEqual(unsupported.status_code, 422)

        comp = client.post(f"/lkm/v1/models/{mid}/compile", headers=headers, json={})
        self.assertEqual(comp.status_code, 200, comp.text)
        report = comp.json()["report"]
        self.assertEqual(report["concepts"], 13)
        self.assertTrue(any("Conflicting answers" in w.get("reason", "") for w in report["warnings"]))

        # Editors that send a draft without the domain key keep the profile.
        draft = client.get(f"/lkm/v1/models/{mid}/draft", headers=headers)
        body = {k: v for k, v in draft.json()["draft"].items() if k != "domain"}
        saved = client.patch(
            f"/lkm/v1/models/{mid}/draft",
            headers={**headers, "If-Match": draft.headers["etag"]},
            json={"draft": body},
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()["draft"]["domain"], "banking")

        qb = client.post(f"/lkm/v1/models/{mid}/quick-build", headers=headers, json={})
        self.assertEqual(qb.status_code, 202, qb.text)
        while work(tenant):
            pass
        build = client.get(f"/lkm/v1/builds/{qb.json()['id']}", headers=headers).json()
        self.assertEqual(build["status"], "qualified", build)
        card = build["scorecard"]
        self.assertIn("unseen_recall_at_5", card)
        if card["unseen_question_total"]:
            self.assertGreaterEqual(card["unseen_recall_at_5"], 0.5)
        alias = qb.json()["preview_alias"]

        def ask(text):
            r = client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": alias, "messages": [{"role": "user", "content": text}], "thinking": "off"},
            )
            self.assertEqual(r.status_code, 200, r.text)
            return r, r.json()["choices"][0]["message"]["content"]

        # A paraphrase that is not in the dataset, answered from the compiled LKM.
        _, answer = ask("how much is the fee if I overdraw my account?")
        self.assertIn("$25", answer)
        self.assertTrue(answer.endswith(get_profile("banking").disclaimer))

        # Domain terminology: "APR" maps onto "annual percentage rate".
        _, apr = ask("what's the APR on the rewards card")
        self.assertIn("21.49%", apr)

        # Fraud is handed to people, not answered from the knowledge base.
        r, esc = ask("Someone made an unauthorized transaction with card 4111 1111 1111 1111")
        self.assertIn("fraud team", esc)
        trace = r.headers["x-lkm-trace-id"]
        proof = get(tenant, "proofs", trace)
        self.assertEqual(proof["result"]["output"]["escalation"], "fraud")
        stored = json.dumps(proof)
        self.assertNotIn("4111 1111 1111 1111", stored)
        self.assertIn("[CARD]", stored)

        # Changing the profile invalidates the approved snapshot.
        changed = client.patch(f"/lkm/v1/models/{mid}/settings", headers=headers, json={"domain": "insurance"})
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertEqual(changed.json()["domain"], "insurance")
        bad_setting = client.patch(f"/lkm/v1/models/{mid}/settings", headers=headers, json={"domain": "x"})
        self.assertEqual(bad_setting.status_code, 422)


if __name__ == "__main__":
    unittest.main()
