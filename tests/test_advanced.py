import copy, unittest
from logicfoundry.engine import validate, evaluate
from logicfoundry.packs import equipment, lending
from logicfoundry.documents import ref, lit, op, extract
from logicfoundry.quality import upper_error, assess
from logicfoundry.relations import analyze, close


class Advanced(unittest.TestCase):
    def test_recursive_closure_and_guard(self):
        var = lambda r, *v: {"relation": r, "terms": list(v)}
        p = {
            "facts": [
                {**var("parent", "A", "B"), "evidence_ids": ["L1"]},
                {**var("parent", "B", "C"), "evidence_ids": ["L1"]},
            ],
            "rules": [
                {
                    "id": "direct",
                    "head": var("ancestor", "?x", "?y"),
                    "body": [var("parent", "?x", "?y")],
                    "evidence_ids": ["L1"],
                },
                {
                    "id": "transitive",
                    "head": var("ancestor", "?x", "?z"),
                    "body": [var("ancestor", "?x", "?y"), var("parent", "?y", "?z")],
                    "evidence_ids": ["L2"],
                },
            ],
        }
        self.assertEqual(close(p)["ancestor"]["A", "C"], {"L1", "L2"})
        m = lending()
        m["relations"] = p
        m["goals"]["ancestor"] = {"utterances": ["is the ancestor"]}
        m["rules"].append(
            {
                "rule_id": "anc",
                "goal": "ancestor",
                "when": {
                    "op": "relation",
                    "name": "ancestor",
                    "args": [lit("A"), lit("C")],
                },
                "then": {"ancestor": True},
                "evidence_ids": ["L1", "L2"],
            }
        )
        validate(m)
        self.assertEqual(evaluate(m, "ancestor", {})["output"], {"ancestor": True})
        p["rules"][0]["head"]["terms"][1] = "?unbound"
        with self.assertRaises(ValueError):
            analyze(p)

    def test_ambiguous_unique(self):
        m = lending()
        r = copy.deepcopy(m["rules"][0])
        r["rule_id"] = "bad"
        m["rules"].append(r)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            validate(m)

    def test_currency_mismatch(self):
        m = lending()
        m["fields"]["days"]["unit"] = "USD"
        with self.assertRaisesRegex(ValueError, "Incompatible units"):
            validate(m)

    def test_okf(self):
        b = extract(
            "section.md",
            b"---\ntype: policy\n---\n# Limits\nA day means a calendar day.\n",
        )
        self.assertEqual(b[-1]["concept_type"], "policy")
        self.assertEqual(b[-1]["locator"]["section"], ["Limits"])

    def test_gate_bounds(self):
        self.assertLess(upper_error(0, 299), 0.01)
        self.assertGreater(upper_error(0, 298), 0.01)
        self.assertFalse(assess([])["qualified"])
        rows = [
            {
                "risk_group": "intake",
                "definitive": True,
                "answerable": True,
                "material_error": False,
                "correct": True,
                "requires_evidence": True,
                "complete_evidence": True,
                "challenge": True,
                "incumbent_correct": True,
                "cluster": str(i),
            }
            for i in range(300)
        ]
        self.assertTrue(assess(rows)["qualified"])
        rows[0]["critical_exception_missed"] = True
        self.assertFalse(assess(rows)["qualified"])
