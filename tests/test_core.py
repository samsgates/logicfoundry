import copy, io, itertools, json, unittest, zipfile
from pathlib import Path
from logicfoundry.artifact import pack, unpack, index, retrieve
from logicfoundry.documents import extract, candidates
from logicfoundry.window_template import infer_window
from logicfoundry.engine import evaluate, validate
from logicfoundry.packs import equipment, lending
from logicfoundry.jobs import run_suite
from logicfoundry.extensions import witnesses

ROOT = Path(__file__).resolve().parents[1] / "fixtures"


class Core(unittest.TestCase):
    def test_all_routes_and_day42(self):
        m = equipment()
        r = run_suite(m, m["examples"])
        self.assertEqual((r["passed"], r["total"]), (37, 37))

    def test_independent_domain(self):
        m = lending()
        self.assertTrue(run_suite(m, m["examples"])["qualified"])

    def test_reproducible_archive(self):
        m = equipment()
        self.assertEqual(pack(m), pack(copy.deepcopy(m)))
        self.assertEqual(unpack(pack(m))[0], m)

    def test_signature_integrity(self):
        raw = pack(lending())
        buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(buf, "w") as dst:
            for name in src.namelist():
                dst.writestr(name, b"{}" if name == "model.json" else src.read(name))
        with self.assertRaises(Exception):
            unpack(buf.getvalue())

    def test_five_file_formats_and_ocr(self):
        for file, expected in [
            ("intake-policy.md", "calendar days"),
            ("handbook.pdf", "standard intake"),
            ("scanned-glossary.pdf", "scheduled downtime"),
            ("desk-procedure.doc", "asset ID"),
            ("desk-procedure.docx", "asset ID"),
            ("service-desk.txt", "priority"),
        ]:
            with self.subTest(file=file):
                blocks = extract(file, (ROOT / file).read_bytes())
                self.assertIn(expected, " ".join(b["text"] for b in blocks))
                self.assertTrue(all(b["locator"] for b in blocks))
                if file.startswith("scanned"):
                    self.assertEqual(blocks[0]["locator"]["method"], "ocr")

    def test_compile_from_unstructured_file(self):
        blocks = extract("service-desk.txt", (ROOT / "service-desk.txt").read_bytes())
        model = {**candidates(blocks), "blocks": blocks}
        restored, _ = unpack(pack(model))
        a = evaluate(restored, "dispatch", {"priority": 4})
        self.assertEqual(a["output"], {"result": "expedited"})

    def test_threshold_change(self):
        old = equipment()
        new = copy.deepcopy(old)
        bs = extract("policy.md", (ROOT / "intake-amended.md").read_bytes())
        new.update(infer_window(bs))
        new["blocks"] = bs
        changed = witnesses(old, new)
        self.assertTrue(
            any(
                x["facts"].get("elapsed_days") == 42
                and x["before"]["output"] == {"route": "standard"}
                and x["after"]["output"] == {"route": "specialist"}
                for x in changed
            )
        )

    def test_rank_respects_visible_set(self):
        m = equipment()
        res = retrieve(m, index(m["blocks"]), "outage notice", {"B1"})
        self.assertEqual([v["id"] for v in res], ["B1"])

    def test_derived_cycle(self):
        m = lending()
        m["fields"]["days"]["derive"] = {"op": "ref", "path": "case.days"}
        with self.assertRaises(ValueError):
            validate(m)

    def test_missing_rule_dependency(self):
        m = equipment()
        m["rules"].pop()
        with self.assertRaises(ValueError):
            validate(m)

    def test_bound(self):
        self.assertEqual(
            evaluate(equipment(), "route_notice", {"elapsed_days": 38}, limit=1)[
                "status"
            ],
            "limit_reached",
        )

    def test_dates(self):
        a = evaluate(
            equipment(),
            "route_notice",
            {
                "incident_date": "2026-05-02",
                "notice_date": "2026-06-09",
                "verified_outage": True,
            },
        )
        self.assertEqual(a["output"], {"route": "standard"})
