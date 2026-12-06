def exercise(req, job, root):
    alias = "equipment-intake:staging"
    path = "/lkm/v1/models/equipment-intake"
    ws = req("GET", "/lkm/v1/workspace")
    old = next(v for v in ws["deployments"] if v["id"] == alias)

    def route():
        return req(
            "POST",
            "/lkm/v1/evaluate",
            json={
                "model": alias,
                "goal": "route_notice",
                "mode": "simulate",
                "facts": {"elapsed_days": 42, "verified_outage": True},
            },
        )["output"]["route"]

    assert route() == "standard"
    with open(root / "fixtures/intake-amended.md", "rb") as f:
        upload = req(
            "POST", path + "/sources", code=202, files={"file": ("Amendment.md", f)}
        )
    job(upload["job"])
    req("POST", "/lkm/v1/sources/" + upload["source"] + "/apply")
    draft = req("GET", path + "/draft")
    m = draft["draft"]
    for b in m["blocks"]:
        b["disposition"] = "approved"
    for case in m["examples"]:
        if (case["facts"].get("elapsed_days") or 0) > 40:
            case["status"] = "answered"
            case["output"] = {"route": "specialist"}
    saved = req(
        "PATCH", path + "/draft", json=m, headers={"If-Match": str(draft["rev"])}
    )
    changed = req("GET", path + "/compare?baseline=" + old["build"])
    assert any(
        v["facts"].get("elapsed_days") == 42
        and v["before"]["output"] != v["after"]["output"]
        for v in changed["witnesses"]
    )
    assert route() == "standard"
    req(
        "POST",
        path + "/reviews",
        role="reviewer",
        json={"revision": saved["rev"], "approve": True},
    )
    j = req("POST", "/lkm/v1/builds", code=202, json={"model": "equipment-intake"})
    job(j["id"])
    new = req(
        "POST",
        "/lkm/v1/deployments",
        role="operator",
        json={
            "build": j["id"],
            "environment": "staging",
            "expected_generation": old["rev"],
        },
    )
    assert route() == "specialist"
    req(
        "POST",
        "/lkm/v1/deployments/" + alias + "/rollback",
        role="operator",
        json={"expected_generation": new["rev"]},
    )
    assert route() == "standard"
    print(
        "PASS day-42 source amendment, changed-case witness, independent review, atomic promotion and rollback",
        flush=True,
    )
