"""Call an `lkm serve` endpoint with the official OpenAI Python SDK.

    lkm serve examples/lkm/desk-loans.lkm --llm none --api-key change-me
    python examples/lkm/client_openai.py
"""

import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LKM_URL", "http://127.0.0.1:8095/v1"),
    api_key=os.getenv("LKM_SERVER_KEY", "change-me"),
)

for question in (
    "What is the dispatch for priority 5?",
    "How long can I borrow a projector?",
    "What is the late return procedure?",
):
    r = client.chat.completions.create(
        model="desk-loans",
        messages=[{"role": "user", "content": question}],
    )
    meta = r.model_extra.get("lkm", {})
    print(f"Q: {question}\nA: {r.choices[0].message.content}")
    print(f"   status={meta.get('status')} citations={meta.get('citations')}\n")
