"""Starts real services in one process namespace. Uses isolated temporary data."""

import contextlib, json, os, pathlib, subprocess, sys, tempfile, time
import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def wait(url):
    for _ in range(240):
        try:
            if httpx.get(url, timeout=2, trust_env=False).status_code < 500:
                return
        except httpx.RequestError:
            pass
        time.sleep(0.25)
    raise RuntimeError("Service start timed out: " + url)


def main():
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        os.environ.update(
            LF_DATA=tmp,
            LF_DEMO="1",
            LF_NO_DOTENV="1",
            LF_TEST_LOST_ACK_CASE="C-LOST",
            LF_FIXTURE_URL="http://127.0.0.1:8091",
            NO_PROXY="localhost,127.0.0.1",
            no_proxy="localhost,127.0.0.1",
        )
        from logicfoundry.manage import init, seed, token, get, put
        from logicfoundry.packs import equipment

        if not os.getenv("LF_TEST_INITIALIZED"):
            init()
        seed()

        def server(args, extra=None):
            env = {**os.environ, **(extra or {})}
            log = open(pathlib.Path(tmp) / ("log" + str(time.time())), "w")
            stack.callback(log.close)
            p = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=log)
            stack.callback(
                lambda: (p.terminate(), p.wait(timeout=10))
                if p.poll() is None
                else None
            )

        base = "http://127.0.0.1:8090"
        server(
            [sys.executable, "-m", "uvicorn", "logicfoundry.app:app", "--port", "8090"]
        )
        server(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "logicfoundry.fixture:app",
                "--port",
                "8091",
            ]
        )
        server([sys.executable, "-m", "logicfoundry.jobs"])
        wait(base + "/health/ready")
        wait("http://127.0.0.1:8091/openapi.json")
        from openai import OpenAI

        keys = {
            r: token("demo", "test-" + r, r)
            for r in ("admin", "author", "reviewer", "operator", "developer", "auditor")
        }

        def req(method, path, role="author", code=200, **kw):
            headers = {"Authorization": "Bearer " + keys[role], **kw.pop("headers", {})}
            res = httpx.request(
                method, base + path, headers=headers, trust_env=False, timeout=30, **kw
            )
            assert res.status_code == code, (
                method,
                path,
                res.status_code,
                res.text[:1000],
            )
            return res.json()

        def job(j):
            for _ in range(300):
                x = req("GET", "/lkm/v1/jobs/" + j)
                if x["status"] == "succeeded":
                    return
                assert x["status"] != "failed", x
                time.sleep(0.1)
            raise AssertionError("Job timeout")

        sdk = OpenAI(
            base_url=base + "/v1",
            api_key=keys["developer"],
            http_client=httpx.Client(trust_env=False),
        )

        def prompt(q, **kw):
            return sdk.chat.completions.create(
                model="equipment-intake:staging",
                messages=[{"role": "user", "content": q}],
                **kw,
            )

        assert len(sdk.models.list().data) == 2
        assert (
            "30"
            in prompt("What is the standard notice window?").choices[0].message.content
        )
        assert "30" in "".join(
            c.choices[0].delta.content or ""
            for c in prompt("What is the standard notice window?", stream=True)
        )
        params = equipment()["tools"]["get_portal_outage"]["parameters"]
        tools = [
            {
                "type": "function",
                "function": {"name": "get_portal_outage", "parameters": params},
            }
        ]
        c = prompt("Does C-1042 go to standard intake?", tools=tools).choices[0]
        assert c.finish_reason == "tool_calls", c
        fn = c.message.tool_calls[0]
        args = json.loads(fn.function.arguments)
        receipt = req(
            "POST",
            "/lkm/v1/tools/get_portal_outage/test",
            role="admin",
            json={"project": "lab", "arguments": args},
        )
        assert receipt["data"]["verified_outage"]
        a = req(
            "POST",
            "/lkm/v1/evaluate",
            json={
                "model": "equipment-intake:staging",
                "goal": "route_notice",
                "case_id": "C-1042",
                "mode": "live",
            },
        )
        assert a["output"] == {"route": "standard"} and any(
            x["type"] == "observation" for x in a["steps"]
        ), a
        adminsdk = OpenAI(
            base_url=base + "/v1",
            api_key=keys["admin"],
            http_client=httpx.Client(trust_env=False),
        )
        ms = [{"role": "user", "content": "Does C-1042 go to standard intake?"}]
        turn = (
            adminsdk.chat.completions.create(
                model="equipment-intake:staging", messages=ms, tools=tools
            )
            .choices[0]
            .message
        )
        ms.append(turn.model_dump(exclude_none=True))
        ms.append(
            {
                "role": "tool",
                "tool_call_id": turn.tool_calls[0].id,
                "content": json.dumps({"receipt_id": receipt["id"]}),
            }
        )
        assert (
            "standard"
            in adminsdk.chat.completions.create(
                model="equipment-intake:staging", messages=ms, tools=tools
            )
            .choices[0]
            .message.content
        )
        subprocess.run(
            ["node", "tests/sdk.mjs"],
            env={**os.environ, "LF_TEST_URL": base, "LF_TEST_KEY": keys["developer"]},
            check=True,
            cwd=ROOT,
        )
        print(
            "PASS native API, Python/JS SDKs, streaming, hosted HTTP and client-owned tool continuation",
            flush=True,
        )
        project = req(
            "POST", "/lkm/v1/projects", code=201, json={"slug": "qa", "name": "QA"}
        )
        mid = "dispatch-qa"
        req(
            "POST",
            "/lkm/v1/models",
            code=201,
            json={"slug": mid, "name": "Dispatch", "project": "qa"},
        )
        path = "/lkm/v1/models/" + mid
        with open(ROOT / "fixtures/service-desk.txt", "rb") as f:
            u = req(
                "POST", path + "/sources", code=202, files={"file": ("desk.txt", f)}
            )
        job(u["job"])
        req("POST", "/lkm/v1/sources/" + u["source"] + "/apply")

        def qualify():
            dr = req("GET", path + "/draft")
            m = dr["draft"]
            for b in m["blocks"]:
                b["disposition"] = "approved"
            m["examples"] = [
                {
                    "goal": "dispatch",
                    "facts": {"priority": 4},
                    "status": "answered",
                    "output": {"result": "expedited"},
                }
            ]
            dr = req(
                "PATCH", path + "/draft", json=m, headers={"If-Match": str(dr["rev"])}
            )
            req(
                "POST",
                path + "/reviews",
                role="reviewer",
                json={"revision": dr["rev"], "approve": True},
            )
            j = req("POST", "/lkm/v1/builds", code=202, json={"model": mid})
            job(j["id"])
            return j["id"]

        bid = qualify()
        alias = req(
            "POST",
            "/lkm/v1/deployments",
            role="operator",
            json={"build": bid, "environment": "staging", "expected_generation": 0},
        )
        ans = req(
            "POST",
            "/lkm/v1/evaluate",
            json={"model": alias["id"], "goal": "dispatch", "facts": {"priority": 4}},
        )
        assert ans["output"] == {"result": "expedited"}
        bid2 = qualify()
        req(
            "POST",
            "/lkm/v1/deployments",
            role="operator",
            json={"build": bid2, "environment": "staging", "expected_generation": 1},
        )
        req(
            "POST",
            "/lkm/v1/deployments",
            role="operator",
            code=409,
            json={"build": bid, "environment": "staging", "expected_generation": 1},
        )
        restored = req(
            "POST",
            "/lkm/v1/deployments/" + alias["id"] + "/rollback",
            role="operator",
            json={"expected_generation": 2},
        )
        assert restored["build"] == bid
        req(
            "PATCH",
            "/lkm/v1/sources/" + u["source"],
            role="admin",
            json={"readers": ["another-principal"]},
        )
        assert (
            req(
                "POST",
                "/lkm/v1/evaluate",
                json={
                    "model": alias["id"],
                    "goal": "dispatch",
                    "facts": {"priority": 4},
                },
            )["status"]
            == "needs_evidence"
        )
        req("GET", "/lkm/v1/proofs/" + ans["trace_id"], code=404)
        keys["outsider"] = token("other", "other", "admin")
        req("GET", path + "/draft", role="outsider", code=404)
        print(
            "PASS real upload, extraction, draft, approval, asynchronous build, deployment, race, rollback, access revocation and isolation",
            flush=True,
        )
        req(
            "POST",
            "/lkm/v1/deployments/equipment-intake:staging/writes",
            role="operator",
            json={"enabled": True},
        )
        payload = {
            "model": "equipment-intake:staging",
            "name": "route_case",
            "arguments": {
                "case_id": "C-1000",
                "queue": "standard",
                "expected_revision": 0,
            },
        }
        first = req(
            "POST",
            "/lkm/v1/actions",
            role="developer",
            json=payload,
            headers={"Idempotency-Key": "demo-once"},
        )
        second = req(
            "POST",
            "/lkm/v1/actions",
            role="developer",
            json=payload,
            headers={"Idempotency-Key": "demo-once"},
        )
        assert first == second and first["result"]["revision"] == 1, first
        put(
            "demo",
            "cases",
            {
                "project": "lab",
                "readers": None,
                "facts": {"incident_date": "2026-05-02", "notice_date": "2026-05-12"},
            },
            "C-LOST",
        )
        lost = {**payload, "arguments": {**payload["arguments"], "case_id": "C-LOST"}}
        pending = req(
            "POST",
            "/lkm/v1/actions",
            role="developer",
            json=lost,
            headers={"Idempotency-Key": "lost-ack"},
        )
        assert pending["status"] == "action_pending"
        reconciled = req(
            "POST",
            "/lkm/v1/receipts/" + pending["receipt"] + "/reconcile",
            role="operator",
        )
        assert (
            reconciled["status"] == "confirmed" and reconciled["data"]["revision"] == 1
        )
        print(
            "PASS lost acknowledgement reconciled to one downstream write", flush=True
        )
        print("PASS validated writes with durable downstream idempotency", flush=True)
        from amendment_journey import exercise as exercise_amendment

        exercise_amendment(req, job, ROOT)
        if "--browser" in sys.argv:
            server(
                [
                    "npm",
                    "--prefix",
                    "apps/web",
                    "run",
                    "start",
                    "--",
                    "-p",
                    "3000",
                    "-H",
                    "127.0.0.1",
                ],
                {"NEXT_TELEMETRY_DISABLED": "1"},
            )
            wait("http://127.0.0.1:3000/")
            from playwright.sync_api import sync_playwright

            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=os.getenv("CHROMIUM_PATH", "/usr/bin/chromium"),
                    args=["--no-sandbox"],
                )
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                page.goto("http://127.0.0.1:3000")
                page.get_by_role(
                    "heading", name="What would you like to know?"
                ).wait_for(timeout=30000)
                page.screenshot(path="/tmp/logicfoundry-dark.png")
                page.get_by_label("Toggle theme").click()
                assert page.locator("html").get_attribute("data-theme") == "light"
                page.screenshot(path="/tmp/logicfoundry-light.png")
                page.get_by_role("button", name="Look up a policy").click()
                page.get_by_text(
                    "The standard notice window is 30", exact=False
                ).first.wait_for()
                page.get_by_role("button", name="View evidence").click()
                page.get_by_text("Execution trace").wait_for()
                for name in [
                    "Knowledge",
                    "Model Builder",
                    "Rules & review",
                    "Evaluations",
                    "Deployments",
                    "Operations",
                ]:
                    page.locator("nav").get_by_role("button", name=name).click()
                    page.get_by_role("heading", name=name, exact=True).wait_for()
                from browser_journey import exercise

                exercise(page, ROOT)
                browser.close()
            print(
                "PASS browser chat, inspector, navigation and dark/light themes",
                flush=True,
            )


if __name__ == "__main__":
    main()
