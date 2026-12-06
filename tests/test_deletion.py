"""Deleting a model removes everything that depends on it; deleting a project removes its models first."""

from __future__ import annotations

import json
import time
import unittest

from fastapi.testclient import TestClient


def jsonl(rows):
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


FAQ = [
    {"question": "What is the return window?", "answer": "Items can be returned within 30 days."},
    {"question": "How long is shipping?", "answer": "Standard shipping takes 3 to 5 business days."},
]


class DeleteModelAndProject(unittest.TestCase):
    def setUp(self):
        from logicfoundry.app import create
        from logicfoundry.jobs import work
        from logicfoundry.storage import init, put, token

        init()
        self.t = "t-del-" + str(int(time.time() * 1000))
        put("_system", "tenants", {}, self.t)
        self.h = {"Authorization": f"Bearer {token(self.t, 'del-author', 'author')}"}
        self.other = {"Authorization": f"Bearer {token(self.t, 'someone-else', 'author')}"}
        self.c = TestClient(create("all"))
        self.work = work

    def drain(self):
        while self.work(self.t):
            pass

    def built_model(self, name, project_name):
        c, h = self.c, self.h
        res = c.post(
            "/lkm/v1/quick-models",
            headers=h,
            json={"name": name, "project_name": project_name},
        ).json()
        mid = res["model"]["id"]
        c.post(
            f"/lkm/v1/models/{mid}/sources",
            headers=h,
            files={"file": ("faq.jsonl", jsonl(FAQ), "application/jsonl")},
        )
        self.drain()
        self.assertEqual(c.post(f"/lkm/v1/models/{mid}/compile", headers=h, json={}).status_code, 200)
        qb = c.post(f"/lkm/v1/models/{mid}/quick-build", headers=h, json={})
        self.assertEqual(qb.status_code, 202, qb.text)
        self.drain()
        ask = c.post(
            "/v1/chat/completions",
            headers=h,
            json={"model": qb.json()["preview_alias"], "thinking": "off", "messages": [{"role": "user", "content": "what is the return window?"}]},
        )
        self.assertEqual(ask.status_code, 200, ask.text)
        return res["project"]["id"], mid, qb.json()["preview_alias"]

    def test_delete_model_removes_dependencies(self):
        from logicfoundry.storage import get, listing

        c, h = self.c, self.h
        pid, mid, alias = self.built_model("Returns desk", "Retail ops")
        _, keep, keep_alias = self.built_model("Shipping desk", "Retail ops")

        impact = c.get(f"/lkm/v1/models/{mid}/dependencies", headers=h).json()
        kinds = {d["kind"]: d["count"] for d in impact["dependencies"]}
        for kind in ("sources", "builds", "aliases", "jobs"):
            self.assertGreater(kinds.get(kind, 0), 0, (kind, kinds))
        self.assertEqual(impact["deployments"][0]["id"], alias)
        digest = next(b for b in listing(self.t, "builds") if b["model"] == mid)["digest"]

        self.assertEqual(c.delete(f"/lkm/v1/models/{mid}", headers=h).status_code, 422)
        gone = c.delete(f"/lkm/v1/models/{mid}", headers=h, params={"confirm": mid})
        self.assertEqual(gone.status_code, 200, gone.text)

        self.assertIsNone(get(self.t, "models", mid, True))
        for kind in ("sources", "builds", "aliases", "jobs", "history", "proofs"):
            left = [
                r for r in listing(self.t, kind)
                if r.get("model") == mid
                or (r.get("inputs") or {}).get("model") == mid
                or str(r.get("alias", "")).startswith(mid + ":")
                or (kind == "aliases" and r["id"].startswith(mid + ":"))
            ]
            self.assertEqual(left, [], kind)
        self.assertTrue(get(self.t, "revoked", digest, True))
        self.assertTrue(any(a["action"] == "model.deleted" for a in listing(self.t, "audit")))
        ask = c.post(
            "/v1/chat/completions",
            headers=h,
            json={"model": alias, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(ask.status_code, 404)
        self.assertEqual(c.get(f"/lkm/v1/models/{mid}/dependencies", headers=h).status_code, 404)

        # The other model in the project is untouched.
        self.assertTrue(get(self.t, "models", keep, True))
        self.assertTrue(get(self.t, "aliases", keep_alias, True))
        ask = c.post(
            "/v1/chat/completions",
            headers=h,
            json={"model": keep_alias, "thinking": "off", "messages": [{"role": "user", "content": "how long is shipping?"}]},
        )
        self.assertEqual(ask.status_code, 200, ask.text)

    def test_delete_project_deletes_models_first(self):
        from logicfoundry.storage import get, listing

        c, h = self.c, self.h
        pid, m1, _ = self.built_model("Claims bot", "Claims")
        _, m2, _ = self.built_model("Policy bot", "Claims")
        from logicfoundry.storage import token

        scoped = token(self.t, "claims-portal", "developer", [pid, "elsewhere"])

        impact = c.get(f"/lkm/v1/projects/{pid}/dependencies", headers=h).json()
        self.assertEqual(sorted(m["model"]["id"] for m in impact["models"]), sorted([m1, m2]))

        self.assertEqual(c.delete(f"/lkm/v1/projects/{pid}", headers=self.other, params={"confirm": pid}).status_code, 403)
        self.assertEqual(c.delete(f"/lkm/v1/projects/{pid}", headers=h, params={"confirm": "nope"}).status_code, 422)
        gone = c.delete(f"/lkm/v1/projects/{pid}", headers=h, params={"confirm": pid})
        self.assertEqual(gone.status_code, 200, gone.text)
        self.assertEqual(sorted(gone.json()["models"]), sorted([m1, m2]))

        self.assertIsNone(get(self.t, "projects", pid, True))
        for mid in (m1, m2):
            self.assertIsNone(get(self.t, "models", mid, True))
        for kind in ("sources", "builds", "aliases", "jobs", "sets", "feedback"):
            self.assertEqual([r for r in listing(self.t, kind) if r.get("project") == pid], [], kind)
        from logicfoundry.storage import auth

        self.assertEqual(auth(scoped)["projects"], ["elsewhere"])
        ws = c.get("/lkm/v1/workspace", headers=h).json()
        self.assertNotIn(pid, [p["id"] for p in ws["projects"]])

    def test_running_job_blocks_deletion(self):
        from logicfoundry.jobs import enqueue

        c, h = self.c, self.h
        res = c.post("/lkm/v1/quick-models", headers=h, json={"name": "Busy model"}).json()
        mid = res["model"]["id"]
        enqueue(self.t, "build", {"model": mid, "project": res["project"]["id"]}, "del-author")
        r = c.delete(f"/lkm/v1/models/{mid}", headers=h, params={"confirm": mid})
        self.assertEqual(r.status_code, 409, r.text)


if __name__ == "__main__":
    unittest.main()
