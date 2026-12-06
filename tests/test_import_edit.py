"""Dataset import (Hugging Face, direct links), structure mapping, and editing a model's sources."""

from __future__ import annotations

import json
import os
import time
import unittest
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

from logicfoundry import importers
from logicfoundry.datasets import (
    compile_dataset,
    extract_dataset,
    profile_dataset,
    resolve_mapping,
    validate_mapping,
)
from logicfoundry.engine import Invalid


def jsonl(rows):
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


SUPPORT_ROWS = [
    {
        "Ticket subject": f"Why was my invoice {i} charged twice?",
        "Agent reply": f"Duplicate charge {i} is reversed automatically within 5 business days after we confirm it.",
        "Product": "billing" if i % 2 else "payments",
        "ticket_no": f"T-{1000 + i}",
    }
    for i in range(12)
]


class StructureUnderstanding(unittest.TestCase):
    def test_profiles_unfamiliar_column_names(self):
        prof = profile_dataset("tickets.jsonl", jsonl(SUPPORT_ROWS))
        self.assertEqual(prof["mapping"]["kind"], "qa")
        self.assertEqual(prof["mapping"]["question"], ["Ticket subject"])
        self.assertEqual(prof["mapping"]["answer"], "Agent reply")
        self.assertEqual(prof["mapping"]["category"], "Product")
        self.assertLess(prof["confidence"], 0.9)
        cols = {c["name"]: c for c in prof["columns"]}
        self.assertEqual(cols["Ticket subject"]["question_marks"], 1.0)
        self.assertEqual(len(prof["samples"]), 5)

    def test_mapping_drives_deterministic_conversion(self):
        prof = profile_dataset("tickets.jsonl", jsonl(SUPPORT_ROWS))
        raw = extract_dataset("tickets.jsonl", jsonl(SUPPORT_ROWS), prof["mapping"])
        self.assertEqual(len(raw), 12)
        self.assertEqual(raw[0]["record"]["question"], "Why was my invoice 0 charged twice?")
        self.assertEqual(raw[0]["record"]["category"], "payments")
        out = compile_dataset("tickets.jsonl", raw)
        self.assertEqual(out["stats"]["formats"], {"mapped_qa": 12})
        # Without the mapping these rows have no known keys and would become facts.
        plain = compile_dataset("tickets.jsonl", extract_dataset("tickets.jsonl", jsonl(SUPPORT_ROWS)))
        self.assertEqual(plain["stats"]["fact_sections"], 12)

    def test_known_keys_chat_and_table(self):
        self.assertEqual(
            profile_dataset("a.jsonl", jsonl([{"question": "Q?", "answer": "A long enough answer."}]))["confidence"], 0.95
        )
        chat = profile_dataset(
            "c.jsonl",
            jsonl([{"dialog_turns": [{"role": "user", "content": "Hi?"}, {"role": "assistant", "content": "Hello."}]}]),
        )
        self.assertEqual(chat["mapping"], {"kind": "chat", "messages": "dialog_turns"})
        rows = [{"Plan": f"Plan {i}", "Price": f"${10 + i}", "Data": f"{i} GB"} for i in range(6)]
        table = profile_dataset("plans.csv", ("Plan,Price,Data\n" + "\n".join(f"{r['Plan']},{r['Price']},{r['Data']}" for r in rows)).encode())
        self.assertEqual(table["mapping"]["kind"], "table")
        self.assertEqual(table["mapping"]["title"], "Plan")
        raw = extract_dataset("plans.csv", ("Plan,Price\nGold,$40\nSilver,$20\n").encode(), {"kind": "table", "title": "Price", "category": None, "columns": None})
        out = compile_dataset("plans.csv", raw)
        self.assertEqual(out["blocks"][0]["title"], "$40")

    def test_validate_mapping_rejects_unknown_columns(self):
        cols = ["q", "a", "cat"]
        self.assertEqual(
            validate_mapping({"kind": "qa", "question": "q", "answer": "a"}, cols)["question"], ["q"]
        )
        for bad in (
            {"kind": "qa", "question": ["nope"], "answer": "a"},
            {"kind": "qa", "question": ["a"], "answer": "a"},
            {"kind": "qa", "question": ["q"]},
            {"kind": "sql"},
            "qa",
        ):
            with self.assertRaises(Invalid):
                validate_mapping(bad, cols)

    def test_llm_only_chooses_columns_and_is_validated(self):
        data = jsonl(SUPPORT_ROWS)

        def reply(mapping):
            res = MagicMock()
            res.raise_for_status.return_value = None
            res.json.return_value = {"choices": [{"message": {"content": json.dumps(mapping)}}]}
            return res

        env = {"DEEPSEEK_API_KEY": "sk-test", "LF_OKF_LLM": "1"}
        good = {"kind": "qa", "question": ["Ticket subject"], "answer": "Agent reply", "category": "Product", "reason": "subject is the ask"}
        with patch.dict(os.environ, env), patch("httpx.post", return_value=reply(good)) as call:
            prof = resolve_mapping("t.jsonl", data)
        self.assertTrue(prof["method"].startswith("llm:"))
        self.assertEqual(prof["mapping"]["answer"], "Agent reply")
        sent = json.loads(call.call_args.kwargs["json"]["messages"][1]["content"])
        self.assertLessEqual(len(sent["sample_rows"]), 3)
        # A hallucinated column is rejected and the deterministic guess stays.
        bad = {"kind": "qa", "question": ["customer_question"], "answer": "Agent reply"}
        with patch.dict(os.environ, env), patch("httpx.post", return_value=reply(bad)):
            prof = resolve_mapping("t.jsonl", data)
        self.assertEqual(prof["method"], "heuristic")
        self.assertIn("Unknown column", prof["llm_error"])
        # A person's mapping always wins.
        with patch.dict(os.environ, env), patch("httpx.post") as never:
            prof = resolve_mapping("t.jsonl", data, override={"kind": "table", "title": "ticket_no"})
        never.assert_not_called()
        self.assertEqual(prof["method"], "manual")


def hf_transport(rows, files=None, extra=None):
    files = files or {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if extra and url in extra:
            return extra[url]
        if url.startswith("https://huggingface.co/api/datasets/acme/support"):
            return httpx.Response(200, json={"siblings": [{"rfilename": f} for f in ["README.md", *files]], "cardData": {"license": "cc-by-4.0"}})
        if url.startswith("https://datasets-server.huggingface.co/splits"):
            return httpx.Response(200, json={"splits": [{"dataset": "acme/support", "config": "default", "split": "train"}]})
        if url.startswith("https://datasets-server.huggingface.co/rows"):
            q = request.url.params
            off, n = int(q["offset"]), int(q["length"])
            page = rows[off : off + n]
            return httpx.Response(200, json={"rows": [{"row_idx": off + i, "row": r} for i, r in enumerate(page)], "num_rows_total": len(rows)})
        for f, body in files.items():
            if url == f"https://huggingface.co/datasets/acme/support/resolve/main/{f}":
                return httpx.Response(200, content=body)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


class Importers(unittest.TestCase):
    def tearDown(self):
        importers.transport = None

    def test_parse_refs_and_url_safety(self):
        self.assertEqual(importers.parse_hf_ref("acme/support"), ("acme/support", None))
        self.assertEqual(
            importers.parse_hf_ref("https://huggingface.co/datasets/acme/support/blob/main/data/train.jsonl"),
            ("acme/support", "data/train.jsonl"),
        )
        for bad in ("", "../etc", "a/b/c/d"):
            with self.assertRaises(Invalid):
                importers.parse_hf_ref(bad)
        for url in (
            "http://example.com/a.csv",
            "https://user:pw@example.com/a.csv",
            "https://localhost/a.csv",
            "https://127.0.0.1/a.csv",
            "https://10.1.2.3/a.csv",
            "https://169.254.169.254/latest",
            "https://[::1]/a.csv",
        ):
            with self.assertRaises(Invalid, msg=url):
                importers.check_url(url)
        with patch.dict(os.environ, {"LF_DATASET_HOSTS": "data.gov"}):
            with self.assertRaises(Invalid):
                importers.check_url("https://example.com/a.csv")
            importers.check_url("https://catalog.data.gov/a.csv")

    def test_hf_rows_are_paged_into_jsonl(self):
        rows = [{"question": f"Q{i}?", "answer": f"Answer number {i}."} for i in range(250)]
        importers.transport = hf_transport(rows)
        name, data, origin = importers.hf_fetch("acme/support", max_rows=230)
        self.assertEqual(name, "acme__support__default__train.jsonl")
        lines = data.decode().splitlines()
        self.assertEqual(len(lines), 230)
        self.assertEqual(json.loads(lines[229])["question"], "Q229?")
        self.assertEqual(origin["rows_total"], 250)
        info = importers.hf_inspect("acme/support")
        self.assertEqual(info["splits"], [{"config": "default", "split": "train"}])
        self.assertEqual(info["license"], "cc-by-4.0")

    def test_hf_file_download_redirects_and_limits(self):
        body = jsonl([{"question": "Q?", "answer": "A."}])
        importers.transport = hf_transport([], files={"data/faq.jsonl": body})
        self.assertEqual(importers.hf_inspect("acme/support")["files"], ["data/faq.jsonl"])
        name, data, origin = importers.hf_fetch("acme/support", file="data/faq.jsonl")
        self.assertEqual((name, data), ("acme__support__faq.jsonl", body))
        with self.assertRaises(Invalid):
            importers.hf_fetch("acme/support", file="weights.bin")
        evil = "https://example.com/data.csv"
        importers.transport = hf_transport(
            [], extra={evil: httpx.Response(302, headers={"location": "https://127.0.0.1/secret.csv"})}
        )
        with self.assertRaises(Invalid):
            importers.url_fetch(evil)
        big = "https://example.com/big.csv"
        importers.transport = hf_transport([], extra={big: httpx.Response(200, content=b"x" * 2048)})
        with patch.dict(os.environ, {"LF_MAX_DATASET_MB": "0"}):
            with self.assertRaises(Invalid):
                importers.url_fetch(big)

    def test_url_type_from_content_type(self):
        url = "https://example.com/export?id=7"
        importers.transport = hf_transport([], extra={url: httpx.Response(200, content=b"a,b\n1,2\n", headers={"content-type": "text/csv"})})
        name, _, origin = importers.url_fetch(url)
        self.assertEqual(name, "export.csv")
        self.assertEqual(origin["provider"], "url")


class EditKnowledgeApi(unittest.TestCase):
    def tearDown(self):
        importers.transport = None

    def test_import_map_remove_replace_rebuild(self):
        from logicfoundry.app import create
        from logicfoundry.jobs import work
        from logicfoundry.storage import get, init, put, token

        init()
        tenant = "t-imp-" + str(int(time.time() * 1000))
        put("_system", "tenants", {}, tenant)
        h = {"Authorization": f"Bearer {token(tenant, 'imp-author', 'author')}"}
        c = TestClient(create("all"))

        def drain():
            while work(tenant):
                pass

        mid = c.post("/lkm/v1/quick-models", headers=h, json={"name": "Support KB", "domain": "ecommerce"}).json()["model"]["id"]

        # 1. Import from Hugging Face (rows API), in the background.
        hf_rows = [
            {"question": "What is the return window?", "answer": "Items can be returned within 30 days of delivery."},
            {"question": "How long is standard shipping?", "answer": "Standard shipping takes 3 to 5 business days."},
        ]
        importers.transport = hf_transport(hf_rows)
        bad = c.post(f"/lkm/v1/models/{mid}/imports", headers=h, json={"provider": "ftp"})
        self.assertEqual(bad.status_code, 422)
        bad = c.post(f"/lkm/v1/models/{mid}/imports", headers=h, json={"provider": "url", "url": "http://x/a.csv"})
        self.assertEqual(bad.status_code, 422)
        info = c.get("/lkm/v1/imports/huggingface", headers=h, params={"dataset": "acme/support"})
        self.assertEqual(info.status_code, 200, info.text)
        r = c.post(f"/lkm/v1/models/{mid}/imports", headers=h, json={"provider": "huggingface", "dataset": "acme/support"})
        self.assertEqual(r.status_code, 202, r.text)
        drain()
        job = c.get(f"/lkm/v1/jobs/{r.json()['job']}", headers=h).json()
        self.assertEqual(job["status"], "succeeded", job)
        hf_sid = job["result"]["source"]
        srcs = c.get(f"/lkm/v1/models/{mid}/sources", headers=h).json()
        hf_src = next(s for s in srcs if s["id"] == hf_sid)
        self.assertEqual(hf_src["status"], "ready", hf_src.get("error"))
        self.assertEqual(hf_src["origin"]["dataset"], "acme/support")
        self.assertEqual(hf_src["dataset_profile"]["mapping"]["answer"], "answer")

        # 2. Upload a dataset with unfamiliar columns; the profiler maps them.
        up = c.post(f"/lkm/v1/models/{mid}/sources", headers=h, files={"file": ("tickets.jsonl", jsonl(SUPPORT_ROWS), "application/jsonl")})
        drain()
        tid = up.json()["source"]
        st = c.get(f"/lkm/v1/sources/{tid}/structure", headers=h).json()
        self.assertEqual(st["mapping"]["answer"], "Agent reply")
        tsrc = next(s for s in c.get(f"/lkm/v1/models/{mid}/sources", headers=h).json() if s["id"] == tid)
        self.assertEqual(tsrc["verification"]["dataset"]["faq_sections"], 12)

        # A person corrects the mapping: treat each ticket as a fact titled by its number.
        wrong = c.put(f"/lkm/v1/sources/{tid}/structure", headers=h, json={"mapping": {"kind": "qa", "question": ["nope"], "answer": "Agent reply"}})
        self.assertEqual(wrong.status_code, 422)
        fixed = c.put(f"/lkm/v1/sources/{tid}/structure", headers=h, json={"mapping": {"kind": "table", "title": "ticket_no"}})
        self.assertEqual(fixed.status_code, 202, fixed.text)
        drain()
        tsrc = next(s for s in c.get(f"/lkm/v1/models/{mid}/sources", headers=h).json() if s["id"] == tid)
        self.assertEqual(tsrc["verification"]["dataset"]["fact_sections"], 12)
        self.assertEqual(tsrc["dataset_profile"]["method"], "manual")
        self.assertEqual(tsrc["blocks"][0]["title"], "T-1000")
        no_llm = c.post(f"/lkm/v1/sources/{tid}/structure/suggest", headers=h)
        self.assertEqual(no_llm.status_code, 400)

        comp = c.post(f"/lkm/v1/models/{mid}/compile", headers=h, json={}).json()["report"]
        self.assertEqual(comp["concepts"], 14)

        # 3. Delete the ticket source: its sections leave the draft.
        gone = c.delete(f"/lkm/v1/sources/{tid}", headers=h)
        self.assertEqual(gone.status_code, 200, gone.text)
        self.assertEqual(gone.json()["blocks"], 2)
        self.assertNotIn(tid, [s["id"] for s in c.get(f"/lkm/v1/models/{mid}/sources", headers=h).json()])
        self.assertEqual(c.delete(f"/lkm/v1/sources/{tid}", headers=h).status_code, 404)
        self.assertTrue(get(tenant, "sources", tid)["removed"])  # kept for audit
        draft = c.get(f"/lkm/v1/models/{mid}/draft", headers=h).json()["draft"]
        self.assertFalse([b for b in draft["blocks"] if b.get("source") == tid])

        # 4. Upload a new version of a file: the old version is replaced on recompile.
        v1 = c.post(f"/lkm/v1/models/{mid}/sources", headers=h, files={"file": ("fees.jsonl", jsonl([{"question": "What is the restocking fee?", "answer": "The restocking fee is 10%."}]), "application/jsonl")})
        drain()
        v2 = c.post(f"/lkm/v1/models/{mid}/sources", headers=h, files={"file": ("fees.jsonl", jsonl([{"question": "What is the restocking fee?", "answer": "The restocking fee is 15%."}]), "application/jsonl")})
        drain()
        listed = {s["id"]: s for s in c.get(f"/lkm/v1/models/{mid}/sources", headers=h).json()}
        self.assertEqual(listed[v1.json()["source"]]["replaced_by"], v2.json()["source"])
        comp = c.post(f"/lkm/v1/models/{mid}/compile", headers=h, json={}).json()["report"]
        self.assertEqual(comp["concepts"], 3)
        self.assertEqual(comp["sources_replaced"], 1)

        # 5. Rebuild and ask.
        qb = c.post(f"/lkm/v1/models/{mid}/quick-build", headers=h, json={})
        self.assertEqual(qb.status_code, 202, qb.text)
        drain()
        self.assertEqual(c.get(f"/lkm/v1/builds/{qb.json()['id']}", headers=h).json()["status"], "qualified")
        ask = c.post(
            "/v1/chat/completions",
            headers=h,
            json={"model": qb.json()["preview_alias"], "thinking": "off", "messages": [{"role": "user", "content": "what is the restocking fee?"}]},
        )
        text = ask.json()["choices"][0]["message"]["content"]
        self.assertIn("15%", text)
        self.assertNotIn("10%", text)


if __name__ == "__main__":
    unittest.main()
