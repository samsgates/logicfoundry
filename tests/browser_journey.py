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
    def step(name):
        page.locator(".stepper.flow").get_by_role("tab", name=name).click()

    def approve():
        identity("reviewer")
        nav("Rules & review")
        step("Approve")
        page.get_by_role("button", name="Approve revision").click()
        result("Revision approved")

    def cases(expected, edit=False):
        nav("Evaluations")
        step("Prepare test cases")
        if edit:
            page.get_by_role("button", name="Edit", exact=True).first.click()
        else:
            page.get_by_role("button", name="Add a test case").click()
            page.get_by_label("priority", exact=True).fill("4")
        page.get_by_label("Expected answer (JSON)").fill(
            json.dumps({"result": expected})
        )
        page.get_by_role(
            "button", name="Update case" if edit else "Add case", exact=True
        ).click()
        page.get_by_role("button", name="Save cases to the model").click()
        result("Test cases saved")

    # Rules & review: rules read as plain language, then classify passages.
    nav("Rules & review")
    page.locator(".goalcard").filter(has_text="dispatch").first.wait_for()
    assert page.locator(".goalcard .rule").count() >= 2
    step("Classify passages")
    page.get_by_role("button", name="Use all unclassified for answers").click()
    page.get_by_role("button", name="Save classifications").click()
    result("Classifications saved")
    # Evaluations: a deliberately wrong expected answer fails the build.
    cases("deliberately wrong")
    approve()
    build()
    nav("Evaluations")
    step("Prepare test cases")
    page.get_by_role("button", name="Run evaluation").click()
    page.get_by_text("Not qualified", exact=True).wait_for(timeout=60000)
    page.locator("tr.failrow").first.wait_for()
    # Fix the expectation, approve and rebuild: now it qualifies.
    identity("author")
    cases("expedited", edit=True)
    approve()
    build()
    nav("Evaluations")
    step("Prepare test cases")
    page.get_by_role("button", name="Run evaluation").click()
    page.get_by_text("Qualified", exact=True).wait_for(timeout=60000)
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
    # Delete the model from Operations › Projects & models.
    identity("author")
    nav("Operations")
    tab("Projects & models")
    page.get_by_role("button", name="Delete model Browser desk").click()
    page.get_by_text("will stop answering", exact=False).wait_for()
    page.get_by_label("Confirm id").fill("browser-desk")
    page.get_by_role("button", name="Delete model permanently").click()
    result("Deleted model Browser desk")
    assert page.get_by_role("button", name="Delete model Browser desk").count() == 0
