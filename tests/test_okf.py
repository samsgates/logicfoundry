import copy
import unittest
from unittest.mock import patch, MagicMock

from logicfoundry.artifact import index, pack, retrieve, unpack
from logicfoundry.engine import evaluate
from logicfoundry.okf import (
    convert_to_okf,
    is_okf_markdown,
    okf_candidates,
    parse_okf,
)

SAMPLE_OKF = """---
type: policy
title: Warranty & Return Policy
description: Covers warranty duration, return windows, and dispatch escalation.
tags:
  - warranty
  - returns
aliases:
  send back: return window
sources:
  - warranty.pdf
---

## Return Window
- **Summary:** Customers may return unopened hardware within 30 days of delivery for a full refund.
- **Keywords:** refund, return window, unopened hardware, 30 days
- **Details:** Return window means 30 calendar days from the verified delivery date. Returns require original packaging, proof of purchase and an RMA code.
- **Questions:**
  - What is the return window?
  - Can I get a refund on unopened hardware?

## Priority Dispatch Rules
- **Summary:** Urgent warranty claims with priority above 3 receive expedited dispatch.
- **Keywords:** dispatch, urgent, expedited, priority
- **Details:**
  For dispatch, if priority is at most 3, return ordinary.
  For dispatch, if priority is above 3, return expedited.
- **Questions:**
  - How are urgent warranty claims dispatched?
"""


class OkfTests(unittest.TestCase):
    def test_is_okf_markdown(self):
        self.assertTrue(is_okf_markdown("doc.md", SAMPLE_OKF.encode()))
        self.assertFalse(is_okf_markdown("doc.txt", SAMPLE_OKF.encode()))
        self.assertFalse(is_okf_markdown("plain.md", b"# Just a heading\nBody.\n"))

    def test_parse_okf_and_candidates(self):
        meta, blocks = parse_okf(SAMPLE_OKF, source_name="warranty.pdf")
        self.assertEqual(meta["type"], "policy")
        self.assertEqual(meta["title"], "Warranty & Return Policy")
        self.assertEqual(meta["aliases"], {"send back": "return window"})
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0]["title"], "Return Window")
        self.assertIn("refund", blocks[0]["tags"])
        self.assertIn("warranty", blocks[0]["tags"])

        cands = okf_candidates(meta, blocks)
        self.assertIn("dispatch", cands["goals"])
        self.assertIn("define_return_window", cands["goals"])
        self.assertIn("okf_return_window", cands["goals"])
        self.assertEqual(cands["aliases"], {"send back": "return window"})

        model = {
            "format": "lkm/1.0",
            "fields": cands["fields"],
            "goals": cands["goals"],
            "rules": cands["rules"],
            "blocks": blocks,
            "aliases": cands["aliases"],
            "tools": {},
            "issues": [],
            "examples": [],
        }
        # Byte-reproducible signed .lkm artifact
        raw = pack(model)
        self.assertEqual(raw, pack(copy.deepcopy(model)))
        restored, db = unpack(raw)

        # Executable decision rule still evaluates deterministically
        ans = evaluate(restored, "dispatch", {"priority": 5})
        self.assertEqual(ans["status"], "answered")
        self.assertEqual(ans["output"], {"result": "expedited"})

        # OKF-powered retrieval ranks Return Window first using aliases + tags + stemming
        visible = {b["id"] for b in restored["blocks"]}
        hits = retrieve(restored, db, "how to send back hardware for refunds", visible)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["title"], "Return Window")

        # Tag and concept_type filters
        filtered = retrieve(
            restored, db, "warranty", visible, concept_type="policy", tags=["expedited"]
        )
        self.assertEqual([h["title"] for h in filtered], ["Priority Dispatch Rules"])

    def test_convert_to_okf_with_mocked_deepseek(self):
        fake_resp = MagicMock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": f"```markdown\n{SAMPLE_OKF}\n```"}}]
        }
        with patch("logicfoundry.okf.httpx.post", return_value=fake_resp) as mock_post:
            out = convert_to_okf(
                "warranty.pdf",
                [{"id": "1.0", "text": "Raw warranty text", "locator": {"page": 1}}],
                api_key="test-key",
            )
        mock_post.assert_called_once()
        self.assertEqual(out["provider"], "deepseek")
        self.assertEqual(out["meta"]["type"], "policy")
        self.assertEqual(len(out["blocks"]), 2)


if __name__ == "__main__":
    unittest.main()
