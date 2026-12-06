"""Runs inside tests/integration.py with a live Next.js app and API."""

import json


def exercise(page, root):
    def nav(name):
        page.locator("nav").get_by_role("button", name=name, exact=True).click()

    def tab(name):
        page.locator(".tabs").get_by_role("button", name=name, exact=True).click()

    def identity(role):
        page.locator(".profile").click()
        page.get_by_label("Demo identity").select_option(role)
        page.locator(".profile b").get_by_text("demo-" + role).wait_for()

    def result(text):
        page.locator(".panel pre").filter(has_text=text).last.wait_for(timeout=30000)

    def build():
        nav("Model Builder")
        page.locator(".stepper").get_by_role("tab", name="Build & test").click()
        page.get_by_role("button", name="Build model", exact=True).click()
        page.get_by_text("Build complete.", exact=False).wait_for(timeout=120000)

    def release(env):
        return page.locator(".panel").filter(has_text="browser-desk:" + env)

    nav("Model Builder")
    page.locator(".stepper").get_by_role("tab", name="Create").click()
    page.get_by_label("Model name", exact=True).fill("Browser desk")
    page.get_by_label("Workflow mode").select_option("governed")
    page.get_by_role("button", name="Create model", exact=True).click()
    page.get_by_role("option", name="Browser desk", exact=True).wait_for(
        state="attached"
    )
    nav("Knowledge")
    page.locator(".drop input[type=file]").set_input_files(
        str(root / "fixtures/service-desk.txt")
    )
    page.get_by_role("button", name="service-desk.txt", exact=False).click(
        timeout=30000
    )
    page.get_by_role("button", name="Apply candidates").click()
    result("Candidates added")
    nav("Rules & review")
    tab("Rules")
    editor = page.get_by_label("Typed rules, source dispositions and examples")
    editor.wait_for()
    m = json.loads(editor.input_value())
    assert len(m["rules"]) == 2
    for b in m["blocks"]:
        b["disposition"] = "approved"
    m["examples"] = [
        {
            "goal": "dispatch",
            "facts": {"priority": 4},
            "status": "answered",
            "output": {"result": "deliberately wrong"},
        }
    ]
    editor.fill(json.dumps(m))
    page.get_by_role("button", name="Save draft").click()
    result("Draft saved")
    identity("reviewer")
    tab("Review")
    page.get_by_role("button", name="Approve revision").click()
    result("Revision approved")
    build()
    nav("Evaluations")
    page.get_by_role("button", name="Run evaluation").click()
    result('"qualified": false')
    identity("author")
    nav("Rules & review")
    tab("Rules")
    m = json.loads(editor.input_value())
    m["examples"][0]["output"]["result"] = "expedited"
    editor.fill(json.dumps(m))
    page.get_by_role("button", name="Save draft").click()
    result("Draft saved")
    identity("reviewer")
    tab("Review")
    page.get_by_role("button", name="Approve revision").click()
    result("Revision approved")
    build()
    identity("operator")
    nav("Deployments")
    page.get_by_role("button", name="Deploy build").click()
    release("staging").get_by_text("Generation 1", exact=True).wait_for()
    nav("Playground")
    page.get_by_label("Deployed model").select_option("browser-desk:staging")
    msg = page.get_by_label("Message", exact=True)
    msg.fill("dispatch priority=4")
    page.get_by_label("Send message", exact=True).click()
    page.locator(".turn.assistant").get_by_text(
        "Result: expedited", exact=False
    ).wait_for()
    nav("Deployments")
    page.get_by_role("button", name="Deploy build").click()
    release("staging").get_by_text("Generation 2", exact=True).wait_for()
    release("staging").get_by_role("button", name="Roll back").click()
    release("staging").get_by_text("Generation 3", exact=True).wait_for()
