import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient
from logicfoundry.artifact import pack
from logicfoundry.compose import (
    compose_decision,
    compose_retrieval,
    realize_json_output,
)
from logicfoundry.engine import evaluate
from logicfoundry.nlu import understand
from logicfoundry.packs import equipment, lending
from logicfoundry.runtime import _ensure_v2_extras
from logicfoundry.standalone import create_standalone_app
from logicfoundry.thinking import (
    hybrid_nlu_assist,
    hybrid_synthesize,
    verify_slm_output,
)


class PolicyDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = equipment()
        cls.extras = _ensure_v2_extras(cls.model, {})

    def test_policy_lookup_keeps_evidence_terms_and_cannot_escalate_to_case(self):
        q = "What happens when the portal is unavailable?"
        nlu = understand(self.model, q, nlu_data=self.extras["nlu"])
        self.assertTrue(nlu["policy_lookup"])
        self.assertEqual(nlu["route"], "retrieval")
        self.assertIn("portal", nlu["effective_query"])
        engine = Mock()
        parsed, _ = hybrid_nlu_assist(self.model, q, nlu, engine=engine)
        self.assertIsNone(parsed["goal"])
        engine.slm_understand.assert_not_called()

    def test_explicit_case_and_followups(self):
        state = {
            "case_id": "C-1000",
            "goal": "route_notice",
            "facts": {"elapsed_days": 8},
        }
        new = understand(
            self.model,
            "Does C-1042 go to standard intake?",
            nlu_data=self.extras["nlu"],
            state=state,
        )
        self.assertEqual(
            (new["case_id"], new["goal"], new["facts"]), ("C-1042", "route_notice", {})
        )
        same = understand(
            self.model,
            "Does c-1000 go to standard intake?",
            nlu_data=self.extras["nlu"],
            state=state,
        )
        self.assertEqual(same["facts"], {"elapsed_days": 8})

    def test_slm_proposals_cannot_change_recorded_or_introduce_unstated_facts(self):
        data = {"route": "clarify_goal", "facts": {"staff": False}, "new_slots": {}}
        eng = Mock()
        eng.slm_understand.return_value = {
            "goal": "loan_eligible",
            "slots": {"staff": True, "days": 2},
        }
        parsed, _ = hybrid_nlu_assist(
            lending(), "Can you check my loan?", data, engine=eng
        )
        self.assertEqual(parsed["facts"], {"staff": False})

    def test_verified_outage_changes_only_intermediate_window(self):
        a = evaluate(self.model, "route_notice", {"elapsed_days": 38})
        self.assertIsNone(a["output"])
        self.assertEqual(a["status"], "needs_evidence")
        self.assertEqual(
            [(o["value"], o["output"], o["rules"]) for o in a["conditional_outcomes"]],
            [
                (False, {"route": "specialist"}, ["notice.fallback"]),
                (True, {"route": "standard"}, ["notice.extension"]),
            ],
        )
        for opt in a["conditional_outcomes"]:
            replay = evaluate(
                self.model,
                "route_notice",
                {"elapsed_days": 38, opt["field"]: opt["value"]},
            )
            self.assertEqual(
                (replay["output"], replay["citations"]),
                (opt["output"], opt["citations"]),
            )
        for days in (30, 46):
            self.assertNotIn(
                "conditional_outcomes",
                evaluate(self.model, "route_notice", {"elapsed_days": days}),
            )
        self.assertNotIn(
            "conditional_outcomes", evaluate(self.model, "route_notice", {})
        )

    def test_other_unknowns_cannot_turn_a_possible_outcome_into_a_promise(self):
        # Staff alone cannot settle eligibility while the checklist may be incomplete.
        model = lending()
        res = evaluate(model, "loan_eligible", {"days": 8})
        for option in res.get("conditional_outcomes", []):
            self.assertFalse(option["output"]["eligible"])

    def test_gate_and_schema_preserve_facts(self):
        for text in (
            "Window is 3 days.",
            "Window is 300 days.",
            "Window is 30% [B].",
            "Window is 30 days [unknown].",
        ):
            with self.subTest(text=text):
                ok, _, _ = verify_slm_output(
                    text,
                    "[B] The window is 30 days.",
                    user_query="Is it 3 or 300 days?",
                    required_citations=["B"],
                )
                self.assertFalse(ok)
        frame = {"text": "Route: standard [B]", "citations": ["B"]}
        eng = Mock()
        for mode in ("fast", "deep", "auto"):
            out, _ = hybrid_synthesize(
                "Why?",
                frame,
                decision={"route": "standard"},
                is_decision_goal=True,
                effort=mode,
                engine=eng,
            )
            self.assertEqual(out, frame)
        eng.slm_synthesize.assert_not_called()
        a = evaluate(self.model, "route_notice", {})
        schema = {
            "type": "object",
            "properties": {"unknown": {"type": "integer"}},
            "required": ["unknown"],
        }
        rf = {"type": "json_schema", "json_schema": {"schema": schema}}
        with self.assertRaises(ValueError):
            realize_json_output(compose_decision(a), a, response_format=rf)
        schema["properties"]["unknown"]["type"] = ["null", "integer"]
        self.assertEqual(
            json.loads(realize_json_output(compose_decision(a), a, response_format=rf)),
            {"unknown": None},
        )

    def test_policy_text_preserves_the_condition_and_citation(self):
        passages = [
            {"id": "E1", "text": "For a verified outage, extend the window to 45 days."}
        ]
        frame = compose_retrieval(
            "What happens during an outage?", passages, policy_lookup=True
        )
        self.assertEqual(frame["text"], passages[0]["text"] + "  [E1]")
        eng = Mock()
        returned, meta = hybrid_synthesize(
            "Why?", frame, passages=passages, effort="deep", engine=eng
        )
        eng.slm_synthesize.assert_not_called()
        self.assertEqual(returned, frame)
        self.assertEqual(meta["skipped_reason"], "verbatim_policy_evidence")

    def test_schema_validates_constraints_and_does_not_invent_booleans(self):
        ans = evaluate(self.model, "route_notice", {"elapsed_days": 29})
        frame = compose_decision(ans)
        for field, field_schema in (
            ("eligible", {"type": "boolean"}),
            ("route", {"const": "specialist"}),
        ):
            schema = {
                "type": "object",
                "properties": {field: field_schema},
                "required": [field],
            }
            with self.assertRaises(ValueError):
                realize_json_output(
                    frame,
                    ans,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"schema": schema},
                    },
                )

    def test_conflicting_numeric_observations_can_still_agree_on_the_decision(self):
        ans = evaluate(
            self.model, "route_notice", {"elapsed_days": {"conflicting": [18, 22]}}
        )
        self.assertEqual(ans["output"], {"route": "standard"})

    def test_effective_date_parity_in_exported_model(self):
        model = equipment()
        model["blocks"][0]["valid_to"] = "2025-01-01"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.lkm"
            path.write_bytes(pack(model))
            with TestClient(create_standalone_app(path)) as c:
                for day, expected in (("2024-12-31", True), ("2025-01-01", False)):
                    search = c.post(
                        "/lkm/v1/retrieve",
                        json={
                            "model": "demo",
                            "query": "standard notice",
                            "as_of": day,
                        },
                    )
                    self.assertEqual(
                        "B1" in {p["id"] for p in search.json()["passages"]}, expected
                    )
                    for goal in ("notice_window", "route_notice"):
                        res = c.post(
                            "/lkm/v1/evaluate",
                            json={
                                "model": "demo",
                                "goal": goal,
                                "as_of": day,
                                "facts": {"elapsed_days": 20},
                            },
                        )
                        self.assertEqual(
                            res.json()["status"],
                            "answered" if expected else "needs_evidence",
                        )
