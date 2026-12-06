"""Tests for the standalone `lkm` library (pip package logicfoundry-lkm)."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
import unittest
import unittest.mock
from pathlib import Path

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import lkm  # noqa: E402
from build_sample_lkm import build  # noqa: E402
from lkm import LKM, LLM, LKMError, SignatureRequired, create_app  # noqa: E402
from logicfoundry.engine import Invalid  # noqa: E402

SAMPLE = ROOT / "examples" / "lkm" / "desk-loans.lkm"
SAMPLE_KEY = ROOT / "examples" / "lkm" / "desk-loans.pub"


class _Built:
    dir: tempfile.TemporaryDirectory
    lkm: Path
    pub: Path


def setUpModule():
    _Built.dir = tempfile.TemporaryDirectory()
    _Built.lkm, _Built.pub = build(Path(_Built.dir.name))


def tearDownModule():
    _Built.dir.cleanup()


def _load(**kw) -> LKM:
    return LKM.load(_Built.lkm, public_key=_Built.pub, **kw)


class LoadingAndTrustTests(unittest.TestCase):
    def test_signed_file_needs_a_key_and_the_right_one(self):
        env = {k: v for k, v in os.environ.items() if k not in ("LKM_PUBLIC_KEY", "LF_PUBLIC_KEY")}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(SignatureRequired):
                LKM.load(_Built.lkm)
        other = base64.b64encode(
            Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        ).decode()
        with self.assertRaises(InvalidSignature):
            LKM.load(_Built.lkm, public_key=other)
        # key text, key file, PEM and env var all work
        key_text = _Built.pub.read_text().strip()
        self.assertTrue(LKM.load(_Built.lkm, public_key=key_text).signature_verified)
        pem = (
            "-----BEGIN PUBLIC KEY-----\n"
            + base64.b64encode(
                bytes.fromhex("302a300506032b6570032100") + base64.b64decode(key_text)
            ).decode()
            + "\n-----END PUBLIC KEY-----\n"
        )
        self.assertEqual(LKM.load(_Built.lkm, public_key=pem).name, "desk-loans")
        with unittest.mock.patch.dict(os.environ, {"LKM_PUBLIC_KEY": key_text}):
            self.assertEqual(LKM.load(_Built.lkm).digest, _load().digest)
        unsigned = LKM.load(_Built.lkm, verify=False)
        self.assertFalse(unsigned.signature_verified)

    def test_tampered_file_is_rejected_even_without_signature_check(self):
        raw = bytearray(_Built.lkm.read_bytes())
        idx = raw.find(b"calendar days")
        self.assertGreater(idx, 0)
        raw[idx : idx + 8] = b"CALENDAR"
        # Stored members fail the zip CRC; a recomputed CRC would fail the manifest hash.
        with self.assertRaises((Invalid, zipfile.BadZipFile)):
            LKM.load(bytes(raw), verify=False)

    def test_committed_sample_matches_guide(self):
        m = LKM.load(SAMPLE, public_key=SAMPLE_KEY)
        self.assertEqual(m.name, "desk-loans")
        self.assertTrue(m.self_test()["qualified"])
        self.assertIn("dispatch", m.goals)


class InProcessApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load()

    def test_info_evaluate_retrieve(self):
        info = self.m.info()
        self.assertEqual(info["format"], "lkm/2.0")
        self.assertEqual(info["goals"]["dispatch"]["kind"], "decision")
        self.assertEqual(info["fields"]["priority"]["type"], "integer")
        d = self.m.evaluate("dispatch", {"priority": 5})
        self.assertEqual((d["status"], d["output"]), ("answered", {"result": "expedited"}))
        self.assertIn(self.m.evaluate("dispatch", {})["status"], ("missing", "clarify"))
        self.assertEqual(self.m.evaluate("nope", {})["status"], "unsupported")
        passages = self.m.retrieve("projector booking", limit=3)
        self.assertTrue(passages and "Projectors" in passages[0]["text"])
        with self.assertRaises(LKMError):
            self.m.retrieve("x", as_of="not-a-date")

    def test_ask_and_chat_are_deterministic_without_llm(self):
        a = self.m.ask("What is the dispatch for priority 5?")
        self.assertEqual(a.status, "answered")
        self.assertEqual(a.goal, "dispatch")
        self.assertIn("expedited", a.text)
        self.assertEqual(a.citations, ["okf-2"])
        self.assertFalse(a.llm["paired"])
        self.assertEqual(a.text, self.m.ask("What is the dispatch for priority 5?").text)

        a2 = self.m.ask("How long can staff borrow a laptop?")
        self.assertIn("14", a2.text)
        oos = self.m.ask("Give me a recipe for chocolate cake")
        self.assertEqual(oos.status, "unsupported")

        # multi-turn: the slot comes in a follow-up message
        turn = self.m.chat(
            [
                {"role": "user", "content": "dispatch"},
                {"role": "assistant", "content": "Please provide priority."},
                {"role": "user", "content": "priority is 2"},
            ]
        )
        self.assertIn("ordinary", turn.text)

        js = json.loads(
            self.m.ask(
                "How long can staff borrow a laptop?", response_format={"type": "json_object"}
            ).text
        )
        self.assertEqual(js["status"], "answered")
        self.assertIn("14", js["answer"])

        with self.assertRaises(LKMError):
            self.m.chat([{"role": "assistant", "content": "hi"}])
        with self.assertRaises(LKMError):
            self.m.chat(
                [{"role": "system", "content": "You are a pirate"}, {"role": "user", "content": "hi"}],
                strict_system=True,
            )
        # lenient by default: generic system prompts are ignored
        self.assertEqual(
            self.m.chat(
                [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "hi"}]
            ).status,
            "answered",
        )


class InputAuthorityTests(unittest.TestCase):
    """Derived and connector-backed facts follow the platform runtime's authority rules."""

    @classmethod
    def setUpClass(cls):
        from logicfoundry.artifact import pack
        from logicfoundry.packs import equipment

        key = Ed25519PrivateKey.generate()
        with unittest.mock.patch.dict(
            os.environ,
            {"LF_SIGNING_KEY": base64.b64encode(key.private_bytes_raw()).decode()},
        ):
            raw = pack(equipment())
        cls.m = LKM.load(raw, public_key=key.public_key(), name="intake")

    def test_evaluate_rejects_derived_inputs_unless_simulating(self):
        with self.assertRaises(lkm.AuthorityError):
            self.m.evaluate("route_notice", {"elapsed_days": 20})
        self.assertEqual(
            self.m.evaluate("route_notice", {"elapsed_days": 20}, mode="simulate")["status"],
            "answered",
        )
        r = self.m.evaluate(
            "route_notice", {"incident_date": "2026-05-01", "notice_date": "2026-05-20"}
        )
        self.assertEqual(r["output"], {"route": "standard"})
        c = TestClient(create_app(self.m))
        r = c.post(
            "/lkm/v1/evaluate",
            json={"model": "intake", "goal": "route_notice", "facts": {"elapsed_days": 20}},
        )
        self.assertEqual(r.status_code, 403)
        self.assertEqual(r.json()["error"]["type"], "permission_error")

    def test_chat_cannot_assert_derived_values(self):
        a = self.m.ask("Does this go to standard intake? Notice arrived 20 days after the incident.")
        self.assertNotEqual(a.status, "answered")
        self.assertNotIn("elapsed_days", a.facts)
        a = self.m.ask("Incident on 2026-05-01, notice date 2026-05-20. Does this case go to standard intake?")
        self.assertEqual(a.output, {"route": "standard"})


class FakeOpenAI:
    """Minimal OpenAI-compatible server behind httpx.MockTransport."""

    def __init__(self, reply: str):
        self.reply = reply
        self.requests: list[dict] = []
        self.headers: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.headers.append(dict(request.headers))
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen3:1.7b"}]})
        if request.url.path.endswith("/v1/chat/completions"):
            body = json.loads(request.content)
            self.requests.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": self.reply}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                },
            )
        return httpx.Response(404)


class LlmPairingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load()

    def _llm(self, fake: FakeOpenAI, **kw) -> LLM:
        return LLM.openai_compatible(
            "http://llm.local/v1",
            "qwen3:1.7b",
            api_key="sk-test",
            transport=httpx.MockTransport(fake.handler),
            **kw,
        )

    def test_grounded_llm_answer_is_used(self):
        fake = FakeOpenAI(
            "Projectors may be borrowed for up to 7 calendar days with an approved booking. [okf-1]"
        )
        llm = self._llm(fake)
        self.assertTrue(llm.is_available(force=True))
        a = self.m.ask("How long can I borrow a projector?", llm=llm, thinking="fast")
        self.assertTrue(a.llm["synthesis_used"], a.llm)
        self.assertTrue(a.llm["fidelity_verified"], a.llm)
        self.assertIn("7 calendar days", a.text)
        sent = fake.requests[-1]
        # Standard OpenAI fields only, Qwen3 soft switch, bearer key
        self.assertNotIn("cache_prompt", sent)
        self.assertNotIn("chat_template_kwargs", sent)
        self.assertTrue(sent["messages"][-1]["content"].endswith("/no_think"))
        self.assertEqual(sent["model"], "qwen3:1.7b")
        self.assertEqual(fake.headers[-1]["authorization"], "Bearer sk-test")

    def test_fidelity_gate_rejects_invented_numbers(self):
        fake = FakeOpenAI("Projectors can be kept for 30 days. [okf-1]")
        a = self.m.ask("How long can I borrow a projector?", llm=self._llm(fake), thinking="fast")
        self.assertTrue(a.llm["synthesis_used"])
        self.assertFalse(a.llm["fidelity_verified"])
        self.assertNotIn("30 days", a.text)
        self.assertIn("7 calendar days", a.text)

    def test_decisions_are_never_rewritten_by_the_llm(self):
        fake = FakeOpenAI("Result: ordinary. [okf-2]")
        a = self.m.ask("What is the dispatch for priority 5?", llm=self._llm(fake), thinking="deep")
        self.assertIn("expedited", a.text)
        self.assertEqual(a.llm["skipped_reason"], "authoritative_lkm_result")

    def test_unreachable_llm_falls_back(self):
        def down(_req):
            raise httpx.ConnectError("refused")

        llm = LLM.ollama(transport=httpx.MockTransport(down))
        self.assertFalse(llm.is_available(force=True))
        a = self.m.ask("How long can I borrow a projector?", llm=llm)
        self.assertEqual(a.status, "answered")
        self.assertFalse(a.llm["synthesis_used"])

    def test_llamacpp_flavor_keeps_prompt_cache_fields(self):
        fake = FakeOpenAI("Projectors may be borrowed for up to 7 calendar days with an approved booking. [okf-1]")

        def handler(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            return fake.handler(request)

        llm = LLM.llamacpp("http://127.0.0.1:8092", "Qwen3-1.7B", transport=httpx.MockTransport(handler))
        self.m.ask("How long can I borrow a projector?", llm=llm, thinking="fast")
        self.assertTrue(fake.requests[-1]["cache_prompt"])
        self.assertEqual(fake.requests[-1]["chat_template_kwargs"], {"enable_thinking": False})


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load()
        cls.c = TestClient(create_app(cls.m, api_keys=["k1"]))
        cls.h = {"Authorization": "Bearer k1"}

    def test_auth_and_models(self):
        self.assertEqual(self.c.get("/health/live").status_code, 200)
        r = self.c.get("/v1/models")
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.json()["error"]["type"], "authentication_error")
        r = self.c.get("/v1/models", headers={"x-api-key": "k1"})
        self.assertEqual(r.json()["data"][0]["id"], "desk-loans")
        self.assertEqual(self.c.get("/lkm/v1/models/desk-loans", headers=self.h).json()["rules"], 2)

    def test_chat_completions_like_openai(self):
        body = {
            "model": "desk-loans",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [{"type": "text", "text": "What is the dispatch for priority 5?"}]},
            ],
            "temperature": 0.7,
            "max_tokens": 200,
            "user": "abc",
        }
        r = self.c.post("/v1/chat/completions", json=body, headers=self.h)
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual(j["object"], "chat.completion")
        self.assertIn("expedited", j["choices"][0]["message"]["content"])
        self.assertEqual(j["lkm"]["status"], "answered")
        self.assertGreater(j["usage"]["total_tokens"], 0)
        self.assertEqual(r.headers["X-LKM-Model-Digest"], self.m.digest)

        # A single loaded model answers any model name unless strict.
        body["model"] = "gpt-4o-mini"
        self.assertEqual(self.c.post("/v1/chat/completions", json=body, headers=self.h).status_code, 200)
        strict = TestClient(create_app(self.m, strict_model_names=True))
        r = strict.post("/v1/chat/completions", json=body)
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"]["type"], "not_found_error")

        r = self.c.post(
            "/v1/chat/completions",
            json={**body, "n": 2},
            headers=self.h,
        )
        self.assertEqual(r.status_code, 400)
        r = self.c.post("/v1/chat/completions", json={"model": "x", "messages": []}, headers=self.h)
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.json())

    def test_streaming(self):
        with self.c.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "desk-loans",
                "messages": [{"role": "user", "content": "How long can staff borrow a laptop?"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            headers=self.h,
        ) as r:
            self.assertEqual(r.status_code, 200)
            lines = [x for x in r.iter_lines() if x.startswith("data: ")]
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(x[6:]) for x in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        self.assertIn("14", text)
        self.assertIn("usage", chunks[-1])

    def test_evaluate_and_retrieve_endpoints(self):
        r = self.c.post(
            "/lkm/v1/evaluate",
            json={"model": "desk-loans", "goal": "dispatch", "facts": {"priority": 1}},
            headers=self.h,
        )
        self.assertEqual(r.json()["output"], {"result": "ordinary"})
        r = self.c.post(
            "/lkm/v1/retrieve",
            json={"model": "desk-loans", "query": "late return", "limit": 2},
            headers=self.h,
        )
        self.assertEqual(r.status_code, 200)
        self.assertLessEqual(len(r.json()["passages"]), 2)

    def test_openai_python_sdk_compatibility(self):
        try:
            import openai
        except ImportError:  # pragma: no cover
            self.skipTest("openai SDK not installed")
        client = openai.OpenAI(base_url="http://testserver/v1", api_key="k1", http_client=self.c)
        out = client.chat.completions.create(
            model="desk-loans",
            messages=[{"role": "user", "content": "What is the service desk?"}],
        )
        self.assertIn("equipment support team", out.choices[0].message.content)
        self.assertEqual(out.model_extra["lkm"]["status"], "answered")

    def test_multiple_models(self):
        other = LKM.load(_Built.lkm, public_key=_Built.pub, name="second")
        c = TestClient(create_app([self.m, other]))
        self.assertEqual([x["id"] for x in c.get("/v1/models").json()["data"]], ["desk-loans", "second"])
        r = c.post("/v1/chat/completions", json={"model": "missing", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r.status_code, 404)
        with self.assertRaises(ValueError):
            create_app([self.m, self.m])


class CliTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "lkm", *args],
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=120,
        )

    def test_cli_commands(self):
        k = ["--public-key", str(_Built.pub)]
        r = self._run("verify", str(_Built.lkm), *k)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)["examples"]["qualified"])
        r = self._run("eval", str(_Built.lkm), *k, "--goal", "dispatch", "--facts", '{"priority": 9}')
        self.assertEqual(json.loads(r.stdout)["output"], {"result": "expedited"})
        r = self._run("ask", str(_Built.lkm), *k, "What is the service desk?")
        self.assertIn("equipment support team", r.stdout)
        r = self._run("info", str(_Built.lkm))
        self.assertEqual(r.returncode, 2)
        self.assertIn("public_key", r.stderr)


class PackagingTests(unittest.TestCase):
    """The wheel ships only the modules listed in pyproject.toml; they must be enough."""

    def test_runtime_imports_stay_inside_the_wheel(self):
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
        shipped = {
            p.removesuffix(".py").replace("/", ".")
            for p in cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["only-include"]
            if p.startswith("logicfoundry/")
        }
        shipped = {s.removesuffix(".__init__") for s in shipped}
        heavy = ["sqlalchemy", "boto3", "fitz", "docx", "yaml", "psycopg", "jwt", "opentelemetry", "alembic", "reportlab", "PIL"]
        script = f"""
import sys, json
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {heavy!r}:
            raise ImportError('blocked heavy dependency: ' + name)
        return None
sys.meta_path.insert(0, Block())
sys.path.insert(0, {str(ROOT)!r})
import lkm
from lkm.server import create_app
m = lkm.load({str(_Built.lkm)!r}, public_key={str(_Built.pub)!r})
assert 'expedited' in m.ask('What is the dispatch for priority 5?').text
create_app(m)
print(json.dumps(sorted(n for n in sys.modules if n.startswith('logicfoundry'))))
"""
        r = subprocess.run(
            [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        used = set(json.loads(r.stdout.strip().splitlines()[-1]))
        self.assertLessEqual(used, shipped, f"not shipped in the wheel: {used - shipped}")

    def test_versions_match(self):
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(cfg["project"]["version"], lkm.__version__)
        self.assertTrue(re.fullmatch(r"\d+\.\d+\.\d+", lkm.__version__))


if __name__ == "__main__":
    unittest.main()
