# lkm: run LogicFoundry models anywhere

`lkm` is the Python library and command line tool for running an exported
LogicFoundry **Logical Knowledge Model** (`.lkm` file) outside the platform. Load
the file on any server, pair it with a small language model such as **Qwen3**,
and serve it behind an **OpenAI-compatible API** that existing LLM clients and
SDKs can call without changes.

```text
                 ┌──────────────────────────── your server ───────────────────────────┐
 OpenAI client   │  lkm serve                                                         │
 (curl, SDKs,  ──┼─► /v1/chat/completions ─► LKM engine ──────────────► answer + [IDs]  │
 LangChain…)     │                             │  rules, NLU, hybrid search,            │
                 │                             │  composer (deterministic, CPU)         │
                 │                             ▼                                        │
                 │                     small LLM (optional) ── Fidelity Gate ──┘        │
                 │                     Qwen3 via llama.cpp / Ollama / vLLM / any API    │
                 └────────────────────────────────────────────────────────────────────┘
```

The library runs the **same engine code** as the platform (`logicfoundry.engine`,
`nlu`, `rank`, `compose`, `thinking`), so an exported build makes the same
decisions, cites the same evidence and follows the same input-authority rules as
on the platform. Platform-only features (case records, connectors, sessions) are
covered in [section 12](#12-limits-and-compatibility).

**Contents**

1. [Install](#1-install)
2. [Five-minute quick start](#2-five-minute-quick-start)
3. [Get your model out of LogicFoundry](#3-get-your-model-out-of-logicfoundry)
4. [Python API](#4-python-api)
5. [Pair a small LLM (Qwen3 and others)](#5-pair-a-small-llm-qwen3-and-others)
6. [Serve an OpenAI-compatible API](#6-serve-an-openai-compatible-api)
7. [Call the API from clients](#7-call-the-api-from-clients)
8. [Deploy](#8-deploy)
9. [Security and production checklist](#9-security-and-production-checklist)
10. [Reference: CLI, environment variables, endpoints](#10-reference)
11. [Troubleshooting](#11-troubleshooting)
12. [Limits and compatibility](#12-limits-and-compatibility)
13. [For maintainers](#13-for-maintainers)

---

## 1. Install

Requirements: Python 3.10 or newer, on Linux, macOS or Windows. No GPU, database or
Docker is needed.

The library is built from this repository as the `logicfoundry-lkm` package.

```bash
# Option A: install straight from the repository (needs read access to it)
pip install "logicfoundry-lkm[serve] @ git+https://github.com/samsgates/logicfoundry"

# Option B: build a wheel once, then copy it to any server
git clone https://github.com/samsgates/logicfoundry && cd logicfoundry
pip install build && python -m build --wheel          # writes dist/logicfoundry_lkm-1.0.0-py3-none-any.whl
pip install "dist/logicfoundry_lkm-1.0.0-py3-none-any.whl[serve]"
```

| Install | Gives you | Dependencies |
|---|---|---|
| `logicfoundry-lkm` | Python API, `lkm` CLI (info, verify, eval, ask, chat) | `cryptography`, `jsonschema`, `httpx` |
| `logicfoundry-lkm[serve]` | Also the HTTP server (`lkm serve`, `create_app`) | adds `fastapi`, `uvicorn`, `pydantic` |

The wheel contains only the runtime part of LogicFoundry. It does not install the
platform's database, object storage, document parsers or UI.

Check the install:

```bash
lkm --help
python -c "import lkm; print(lkm.__version__)"
```

## 2. Five-minute quick start

The repository ships a small signed sample model, `examples/lkm/desk-loans.lkm`, and
its public key, `examples/lkm/desk-loans.pub`. It covers an equipment desk: laptop and
projector loan periods, a late-return procedure, and a `dispatch` decision rule
(priority up to 3 is `ordinary`, above 3 is `expedited`).

```bash
cd examples/lkm
export LKM_PUBLIC_KEY=$(cat desk-loans.pub)

lkm verify desk-loans.lkm                     # signature, hashes and packed examples
lkm info desk-loans.lkm                       # goals and fields
lkm eval desk-loans.lkm --goal dispatch --facts '{"priority": 5}'
lkm ask desk-loans.lkm "How long can I borrow a projector?"
lkm chat desk-loans.lkm                       # interactive terminal chat
```

Serve it as an API. Without an LLM the answers are fully deterministic:

```bash
lkm serve desk-loans.lkm --llm none --port 8095
```

In another terminal:

```bash
curl -s http://127.0.0.1:8095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"desk-loans","messages":[{"role":"user","content":"What is the dispatch for priority 5?"}]}'
```

Now pair it with Qwen3. The first run downloads the llama.cpp server binary and
Qwen3-1.7B Q4_K_M (about 1.1 GB) into `~/.cache/lkm`, then starts it on CPU:

```bash
lkm serve desk-loans.lkm --port 8095            # --llm managed is the default for serve
```

## 3. Get your model out of LogicFoundry

You need two things from the platform: the `.lkm` file and the public key that
signed it.

**The .lkm file.** In the workspace, open **Build → Model Builder → Export** and
click **Download `<model>.lkm`**, or go to **Ship → Operations → Use outside
LogicFoundry**, which lists every build with a download link. Over the API:

```bash
curl -H "Authorization: Bearer $LF_KEY" -o loans.lkm \
  https://logicfoundry.example.com/lkm/v1/builds/<build-id>/export
```

**The public key.** Every `.lkm` file carries an Ed25519 signature over its manifest,
and each member file is hashed. `lkm` refuses a signed file unless you tell it
which key to trust. Copy the key from **Ship → Operations → Use outside
LogicFoundry**, or:

```bash
curl -H "Authorization: Bearer $LF_KEY" https://logicfoundry.example.com/lkm/v1/signing-key
# {"algorithm":"ed25519","public_key":"oJANS0aF...","key_id":"default","environment_variable":"LKM_PUBLIC_KEY",...}
```

Give it to `lkm` in any of these forms:

| Form | Example |
|---|---|
| Environment variable | `export LKM_PUBLIC_KEY=oJANS0aF...` |
| CLI flag | `--public-key oJANS0aF...` or `--public-key /etc/lkm/platform.pub` |
| Python | `LKM.load("loans.lkm", public_key="oJANS0aF...")` |
| PEM | `public_key=open("platform.pem").read()` |

The public key is not a secret. Never copy the platform's **private** signing key
(`LF_SIGNING_KEY`) to a serving host.

> A workspace running without `LF_PUBLIC_KEY` signs with a per-installation
> development key; the Operations screen says so. Files from a development
> workspace verify only with that workspace's key. Production workspaces set
> `LF_SIGNING_KEY` / `LF_PUBLIC_KEY` (see OPERATIONS.md), so every file they export
> verifies with one stable key.

For local experiments only, `verify=False` (CLI `--no-verify`) skips the signature
check. Member hashes are still checked, so a damaged file is still rejected.

## 4. Python API

```python
import lkm

model = lkm.load("loans.lkm", public_key="oJANS0aF...")   # same as lkm.LKM.load(...)
print(model)            # LKM(name='loans', format='lkm/2.0', goals=[...])
```

### Inspect

```python
model.info()        # name, digest, format, domain, goals, fields, rule and block counts
model.goals         # {"dispatch": {...}, ...}   (decision and reference goals)
model.fields        # {"priority": {"type": "integer"}, ...}
model.digest        # SHA-256 of the file; also returned in every API response
model.self_test()   # re-runs the decision examples packed in the file
```

### Decide: `evaluate`

Runs the typed rule engine for one goal with the facts you supply. No language
understanding is involved, so this is the right call for systems that already
have structured data.

```python
r = model.evaluate("dispatch", {"priority": 5})
r["status"]      # "answered" | "missing" | "clarify" | "conflict" | "unsupported"
r["output"]      # {"result": "expedited"}
r["citations"]   # ["okf-2"]  source block IDs
r["steps"]       # the rules that fired
r["missing"]     # fields still needed when status is "missing"

model.evaluate("dispatch", {"priority": 5}, as_of="2026-01-31")   # policy date
```

Input authority works as on the platform. A **derived** field (for example
`elapsed_days`, computed from `incident_date` and `notice_date`) cannot be
supplied directly: pass its source facts and the engine derives it, or the call
raises `lkm.AuthorityError` (HTTP 403 on the server). Use `mode="simulate"` for
what-if analysis that sets derived values directly. Connector-backed fields
(live lookups on the platform) are accepted from `evaluate`, because outside the
platform your calling system takes the connector's place.

```python
model.evaluate("route_notice", {"incident_date": "2026-05-01", "notice_date": "2026-05-20"})
model.evaluate("route_notice", {"elapsed_days": 20}, mode="simulate")
```

### Search: `retrieve`

```python
for p in model.retrieve("late return", limit=3):
    print(p["id"], round(p["score"], 3), p["text"][:80])
```

Options: `limit`, `as_of` (only evidence valid on that date), `concept_type`, `tags`.

### Ask and chat

```python
a = model.ask("How long can I borrow a projector?")
print(a.text)          # the reply, with source IDs such as [okf-1]
a.status               # answered | clarify | missing | unsupported | conflict | escalated
a.goal, a.citations, a.facts, a.missing, a.output, a.dialogue_act
a.llm                  # whether a paired LLM wrote the text and passed the Fidelity Gate
a.to_dict()

# multi-turn: pass the conversation, the last message must be from the user
a = model.chat([
    {"role": "user", "content": "dispatch"},
    {"role": "assistant", "content": "Please provide priority."},
    {"role": "user", "content": "priority is 2"},
])
```

`ask(...)` and `chat(...)` take these keyword arguments:

| Argument | Values | Effect |
|---|---|---|
| `llm` | an `lkm.LLM` or `None` | Pair a small LLM (section 5). `None` is fully deterministic. |
| `thinking` | `auto`, `fast`, `deep`, `off` | Override the LLM's default effort for this call. |
| `style` | `normal`, `concise`, `detailed`, `bullets` | Presentation. System messages "Be concise", "Be detailed" and "Use bullet points" set it too. |
| `response_format` | `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {...}}` | Structured output, the same shape as OpenAI's. |
| `strict_system` | `False` (default) or `True` | With `True`, system messages other than the presentation hints raise `LKMError`. By default they are ignored. |

JSON output:

```python
import json
a = model.ask("How long can staff borrow a laptop?", response_format={"type": "json_object"})
json.loads(a.text)   # {"status": "answered", "answer": "...", "citations": [...], ...}
```

An LKM answers only from its compiled knowledge. A question outside it returns
`status="unsupported"` with a short list of topics it does cover; it never guesses.

Chat text is treated as the weakest source: values the user states for derived or
connector-backed fields are ignored, and the model asks for the source facts
instead (for example "What are the incident date and the notice date?").

### Errors

| Exception | When |
|---|---|
| `lkm.SignatureRequired` | A signed file was loaded without a public key. |
| `cryptography.exceptions.InvalidSignature` | The file was signed by a different key. |
| `logicfoundry.engine.Invalid`, `zipfile.BadZipFile` | The file is damaged or not an `.lkm`. |
| `lkm.LKMError` | A request cannot be answered as sent (no user message, bad JSON schema, bad date). |
| `lkm.AuthorityError` | `evaluate` received a derived field directly (subclass of `LKMError`). |

`LKM` objects are safe to share between threads; load each file once at start-up
and reuse it.

## 5. Pair a small LLM (Qwen3 and others)

### What the LLM does, and what it never does

The LKM is always the source of truth. The paired model only helps with language:

| Stage | When the LLM is used | Guard |
|---|---|---|
| Understanding | The CPU classifier is unsure which goal a long question means | The LLM can only pick an existing goal; extracted values must match the question and pass the field's type check. |
| Search | Hybrid search scores are borderline | The LLM only rewrites the query; results still come from the model's own index. |
| Wording | A knowledge answer can be phrased more naturally | **Fidelity Gate**: every number, date, ID and decision value in the LLM's text must appear in the cited evidence, and quantitative sentences must match a source sentence. Otherwise the deterministic answer is returned. |
| Decisions | Never | Rule outcomes and authored reference answers are final and are never reworded. |

If the LLM is down, slow or wrong, the request still succeeds with the
deterministic LKM answer. `Answer.llm` (and the `lkm.llm` field of API responses)
tells you what happened:

```python
a.llm
# {'paired': True, 'model': 'qwen3:1.7b', 'thinking': 'auto', 'understanding_used': False,
#  'synthesis_used': True, 'fidelity_verified': True, 'skipped_reason': None, 'violations': []}
```

### Thinking modes

| Mode | Behaviour |
|---|---|
| `auto` (default) | Use the LLM only where it adds something (ambiguous intent, weak search, wording). |
| `fast` | Always offer knowledge answers to the LLM for wording, no reasoning trace. |
| `deep` | Like fast, but lets the model reason first (Qwen3 thinking). Slower. |
| `off` | Pure LKM, the LLM is never called. |

Set the default on the `LLM` (`thinking="fast"`) or `--thinking`, and override it per
request (`thinking=` in Python, `"thinking": "deep"` in the API body).

### Option A: let lkm run Qwen3 for you (llama.cpp, CPU)

```python
from lkm import LKM, LlamaCppServer

model = LKM.load("loans.lkm", public_key=KEY)
with LlamaCppServer("Qwen3-1.7B") as llm:        # downloads on first use, then starts llama-server
    print(model.ask("Can staff keep a laptop for two weeks?", llm=llm).text)
```

```bash
lkm llm setup --llm-model Qwen3-1.7B   # pre-download (good for Docker images)
lkm llm models                         # known names
lkm serve loans.lkm --llm managed --llm-model Qwen3-1.7B
```

`LlamaCppServer` arguments: `model`, `quant` (`Q4_K_M`), `host`, `port` (8092),
`home` (download cache, default `$LKM_HOME` or `~/.cache/lkm`), `ctx_size` (4096),
`threads` (default: physical cores minus one), `auto_download`, `thinking`,
`extra_args` (passed to `llama-server`). It reuses a server already answering on
the same port.

Model choices (all GGUF, CPU-friendly):

| `model` | Size (Q4_K_M) | Notes |
|---|---|---|
| `Qwen3-0.6B` | ~0.4 GB | Fastest, fine for wording short answers. |
| `Qwen3-1.7B` (default) | ~1.1 GB | Best balance on a 4–8 core CPU. |
| `Qwen3-4B` | ~2.5 GB | Better phrasing and understanding, ~2–3x slower. |
| `Qwen3.5-0.8B` | ~0.5 GB | The platform's own default engine. |
| `org/repo:QUANT` | | Any Hugging Face GGUF repository, e.g. `unsloth/Qwen3-8B-GGUF:Q4_K_M`. |
| `/path/model.gguf` | | A local GGUF file. |

Set `HF_TOKEN` for gated repositories. The llama.cpp binary download supports
Linux and macOS (x64 and arm64); on Windows, install llama.cpp yourself and set
`LF_LLAMA_SERVER` to `llama-server.exe`, or use Option C.

### Option B: a llama-server you already run

```bash
llama-server -m Qwen3-1.7B-Q4_K_M.gguf --alias Qwen3-1.7B --port 8092 --jinja
```

```python
llm = lkm.LLM.llamacpp("http://127.0.0.1:8092", "Qwen3-1.7B")
```

```bash
lkm serve loans.lkm --llm llamacpp --llm-url http://127.0.0.1:8092
```

This flavor sends llama.cpp's prompt-cache fields for the lowest CPU latency.

### Option C: Ollama

```bash
ollama pull qwen3:1.7b
```

```python
llm = lkm.LLM.ollama("qwen3:1.7b")                        # http://127.0.0.1:11434
llm = lkm.LLM.ollama("qwen3:4b", base_url="http://gpu-box:11434")
```

```bash
lkm serve loans.lkm --llm ollama --llm-model qwen3:1.7b
```

### Option D: any OpenAI-compatible server (vLLM, LM Studio, SGLang, TGI, hosted APIs)

```python
llm = lkm.LLM.openai_compatible(
    "http://vllm:8000/v1", "Qwen/Qwen3-1.7B", api_key="token-if-needed", thinking="auto"
)
```

```bash
export LKM_LLM_API_KEY=...
lkm serve loans.lkm --llm openai --llm-url http://vllm:8000/v1 --llm-model Qwen/Qwen3-1.7B
```

Any model works (Llama, Phi, Gemma, Mistral, a hosted model). For Qwen3 models the
library adds Qwen3's `/no_think` switch outside `deep` mode, which works on every
server. Only standard Chat Completions fields are sent, so strict hosted APIs
accept the request. Use `timeout_scale=` to allow more time for slow servers
(default 2.0 for Ollama and generic servers).

Check a connection:

```python
llm.status()      # {'model': ..., 'url': ..., 'flavor': ..., 'thinking': ..., 'live': True}
llm.benchmark()   # one grounded test completion with latency and tokens/s
```

## 6. Serve an OpenAI-compatible API

### From the command line

```bash
lkm serve loans.lkm \
  --host 0.0.0.0 --port 8095 \
  --public-key "$LKM_PUBLIC_KEY" \
  --api-key "$LKM_SERVER_KEY" \
  --llm ollama --llm-model qwen3:1.7b
```

Several models in one server, each addressed by the `model` field:

```bash
lkm serve claims.lkm loans=loans-v7.lkm --llm none     # names: "claims" and "loans"
```

The name defaults to the file name without `.lkm`; use `name=file.lkm` to choose
one. With a single model loaded, any `model` value is accepted, so clients with a
hard-coded model name keep working; `--strict-model-names` turns that off.

### From Python (your own app, gunicorn, tests)

```python
# app.py
import os
from lkm import LKM, LLM, create_app

model = LKM.load("/models/loans.lkm", public_key=os.environ["LKM_PUBLIC_KEY"])
app = create_app(
    model,                                      # or a list of LKM objects
    llm=LLM.ollama("qwen3:1.7b"),               # or None
    api_keys=[os.environ["LKM_SERVER_KEY"]],    # optional bearer auth
    cors_origins=["https://portal.example.com"],
)
```

```bash
uvicorn app:app --host 0.0.0.0 --port 8095 --workers 2
```

`create_app` options: `llm`, `api_keys`, `cors_origins`, `strict_model_names`,
`strict_system`, `allow_derived_inputs` (treat every evaluate call as `simulate`),
`title`. Mount it inside an existing FastAPI app with
`main_app.mount("/lkm", app)` if you like.

### Endpoints

| Method and path | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, with streaming. |
| `GET /v1/models`, `GET /v1/models/{name}` | OpenAI model list. |
| `POST /lkm/v1/evaluate` | Typed decision: `{"model", "goal", "facts", "as_of", "mode"}` (`mode`: `inspect` or `simulate`). |
| `POST /lkm/v1/retrieve` | Ranked passages: `{"model", "query", "limit", "as_of", "concept_type", "tags"}`. |
| `GET /lkm/v1/models/{name}` | Goals, fields and counts (`LKM.info()`). |
| `GET /lkm/v1/models/{name}/capabilities` | Formats and goals the model supports. |
| `GET /health/live`, `GET /health/ready` | Liveness and readiness, never need a key. Include LLM status. |
| `GET /docs` | Interactive OpenAPI page. |

### Chat request

Standard OpenAI body. Extra OpenAI fields (`temperature`, `max_tokens`, `top_p`,
`user`, `seed`...) are accepted and ignored, because an LKM's answer does not
depend on sampling. Message `content` can be a string or a list of text parts.

```json
{
  "model": "loans",
  "messages": [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Can staff keep a laptop for two weeks?"}
  ],
  "stream": false,
  "response_format": {"type": "json_object"},
  "thinking": "auto"
}
```

`thinking` is an LKM extension (`auto`, `fast`, `deep`, `off`).

### Chat response

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1767000000,
  "model": "loans",
  "system_fingerprint": "lkm-2e9bb085c0ad",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "... [okf-1]"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42},
  "lkm": {"status": "answered", "goal": "knowledge_retrieval", "citations": ["okf-1"], "missing": [], "llm": {...}}
}
```

* `lkm` carries the answer status, citations and LLM/Fidelity Gate details. OpenAI
  SDKs ignore it; read it with `response.model_extra["lkm"]` in Python.
* `usage` is an estimate (about 4 characters per token), because the LKM does not
  tokenize.
* Headers: `X-LKM-Model-Digest` (SHA-256 of the served file) and `X-LKM-Status`.

Streaming (`"stream": true`) sends standard `chat.completion.chunk` events and
`data: [DONE]`. The final chunk with `finish_reason: "stop"` also carries `lkm`.
`"stream_options": {"include_usage": true}` adds a usage chunk.

Errors use the OpenAI envelope: `{"error": {"message", "type", "code"}}` with
400 (bad request), 401 (missing or wrong key), 403 (derived fact supplied to
`/lkm/v1/evaluate`) and 404 (unknown model).

## 7. Call the API from clients

curl:

```bash
curl -s http://127.0.0.1:8095/v1/chat/completions \
  -H "Authorization: Bearer $LKM_SERVER_KEY" -H "Content-Type: application/json" \
  -d '{"model":"loans","messages":[{"role":"user","content":"How long can I borrow a projector?"}]}'
```

OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8095/v1", api_key="your-lkm-server-key")
r = client.chat.completions.create(
    model="loans",
    messages=[{"role": "user", "content": "What is the dispatch for priority 5?"}],
    extra_body={"thinking": "auto"},
)
print(r.choices[0].message.content)
print(r.model_extra["lkm"]["citations"])

for chunk in client.chat.completions.create(model="loans", stream=True,
        messages=[{"role": "user", "content": "What is the late return procedure?"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

OpenAI JavaScript SDK:

```js
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "http://127.0.0.1:8095/v1", apiKey: process.env.LKM_SERVER_KEY });
const r = await client.chat.completions.create({
  model: "loans",
  messages: [{ role: "user", content: "How long can staff borrow a laptop?" }],
});
console.log(r.choices[0].message.content);
```

LangChain:

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(base_url="http://127.0.0.1:8095/v1", api_key="your-lkm-server-key", model="loans")
print(llm.invoke("What is the service desk?").content)
```

Any tool that lets you set an OpenAI base URL (Open WebUI, LibreChat, Flowise,
n8n, Dify...) works the same way: base URL `http://host:8095/v1`, the server key as
the API key, and the model name from `/v1/models`.

Structured decisions without language understanding:

```bash
curl -s http://127.0.0.1:8095/lkm/v1/evaluate -H "Content-Type: application/json" \
  -H "Authorization: Bearer $LKM_SERVER_KEY" \
  -d '{"model":"loans","goal":"dispatch","facts":{"priority":5}}'
```

## 8. Deploy

### Docker

`examples/lkm/Dockerfile` builds a small image (copy your `.lkm` next to it):

```bash
# from the repository root
docker build -f examples/lkm/Dockerfile -t lkm-server .
docker run -p 8095:8095 \
  -e LKM_PUBLIC_KEY="$(cat examples/lkm/desk-loans.pub)" \
  -e LKM_API_KEYS=change-me \
  -v $PWD/examples/lkm:/models:ro \
  lkm-server serve /models/desk-loans.lkm --host 0.0.0.0 --llm none
```

For `--llm managed` inside a container, mount a cache volume at `/cache`
(`LKM_HOME=/cache` in the image) so the GGUF download survives restarts, or run
`lkm llm setup` in a derived image.

### Docker Compose with Ollama

`examples/lkm/compose.yaml` runs the LKM server next to Ollama:

```bash
cd examples/lkm
LKM_PUBLIC_KEY=$(cat desk-loans.pub) LKM_API_KEYS=change-me docker compose up -d
docker compose exec ollama ollama pull qwen3:1.7b
curl -H "Authorization: Bearer change-me" http://127.0.0.1:8095/health/ready
```

### systemd

```ini
# /etc/systemd/system/lkm.service
[Unit]
Description=LKM server
After=network-online.target

[Service]
User=lkm
Environment=LKM_PUBLIC_KEY=oJANS0aF...
Environment=LKM_API_KEYS=change-me
Environment=LKM_HOME=/var/lib/lkm
ExecStart=/opt/lkm/venv/bin/lkm serve /opt/lkm/models/loans.lkm --host 127.0.0.1 --port 8095 --llm managed
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

### Sizing

* The LKM itself is light: tens of MB of RAM per model and a few milliseconds of CPU
  per deterministic answer.
* The LLM dominates cost. Qwen3-1.7B Q4_K_M needs about 1.5 GB RAM; expect roughly
  10–30 tokens/s on 4–8 modern CPU cores. Run one LLM per host and point every
  server worker at it.
* With `uvicorn --workers N` each worker loads its own copy of the models; use
  `--llm ollama|llamacpp|openai` (a shared LLM server) rather than `managed` with
  more than one worker.
* Put TLS, request-size limits and rate limits in your reverse proxy (nginx,
  Caddy, a cloud load balancer).

### Updating a model

Export the new build, verify it, then swap the file and restart:

```bash
lkm verify loans-v8.lkm && mv loans-v8.lkm /opt/lkm/models/loans.lkm && systemctl restart lkm
```

Every response carries `X-LKM-Model-Digest`, so you can confirm which build is live.

## 9. Security and production checklist

- [ ] Always verify signatures: set `LKM_PUBLIC_KEY` to the platform's production key. Do not use `--no-verify`.
- [ ] Run `lkm verify model.lkm` in your deployment pipeline; it fails if a packed example no longer passes.
- [ ] Require a key on the server (`--api-key` / `LKM_API_KEYS`); `/health/*` stays open for probes.
- [ ] Bind to `127.0.0.1` behind a reverse proxy, or terminate TLS in front of `0.0.0.0`.
- [ ] Keep the platform's private signing key (`LF_SIGNING_KEY`) off serving hosts.
- [ ] Restrict CORS to the origins that need it.
- [ ] Industry profiles travel inside the file: PII redaction before text reaches the LLM, escalation triggers and disclaimers apply in `lkm` exactly as on the platform.
- [ ] If you use a hosted LLM, only redacted question text and cited evidence are sent to it; check that this fits your data policy, or keep the LLM local.

## 10. Reference

### CLI

```text
lkm info FILE                       goals, fields, metadata
lkm verify FILE                     signature + hashes + packed examples (exit 1 if an example fails)
lkm eval FILE --goal G --facts JSON [--as-of DATE]
lkm retrieve FILE QUERY [--limit N]
lkm ask FILE QUESTION [--json] [LLM options]
lkm chat FILE [LLM options]         interactive; /reset, /quit
lkm serve FILE [name=FILE ...] [--host] [--port] [--api-key K]... [--cors ORIGIN]...
          [--strict-model-names] [--strict-system] [LLM options]
lkm llm setup|status|models [--llm-model M] [--home DIR]

Trust options (all file commands): --public-key KEY|PATH, --no-verify
LLM options: --llm managed|llamacpp|ollama|openai|none   (serve default: managed; ask/chat default: none)
             --llm-model, --llm-url, --llm-api-key, --llm-port (8092), --llm-ctx (4096),
             --home, --no-download, --thinking auto|fast|deep|off
```

`python -m lkm ...` works the same as `lkm ...`. Inside the platform repository,
`python -m logicfoundry.manage serve model.lkm` is the platform's shortcut to the
same server, trusting the workspace key and the platform's Thinking Engine.

### Environment variables

| Variable | Used for |
|---|---|
| `LKM_PUBLIC_KEY` | Trusted signing key (falls back to `LF_PUBLIC_KEY`). |
| `LKM_API_KEYS` | Comma-separated server keys for `lkm serve`. |
| `LKM_HOST`, `LKM_PORT` | Default bind address for `lkm serve`. |
| `LKM_LLM`, `LKM_LLM_MODEL`, `LKM_LLM_URL`, `LKM_LLM_API_KEY` | Defaults for the LLM options. |
| `LKM_THINKING` | Default thinking mode. |
| `LKM_HOME` | Download cache for llama.cpp and GGUF files (default `~/.cache/lkm`). |
| `HF_TOKEN` | Hugging Face token for gated GGUF repositories. |
| `LF_LLAMA_SERVER` | Path to an existing `llama-server` binary. |
| `LF_LLAMA_CPP_TAG` | llama.cpp release to download. |
| `THINKING_THREADS` | CPU threads for the managed llama-server. |

### Python

```text
lkm.load(source, *, name=None, public_key=None, verify=True) -> LKM
LKM.load(...)                         same
LKM.info() / capabilities() / self_test()
LKM.evaluate(goal, facts=None, *, as_of=None, mode="inspect") -> dict
LKM.retrieve(query, *, limit=8, as_of=None, concept_type=None, tags=None) -> list[dict]
LKM.ask(question, **chat_kwargs) -> Answer
LKM.chat(messages, *, llm=None, thinking=None, response_format=None, style=None, strict_system=False) -> Answer
LKM.name, .digest, .format, .goals, .fields, .signature_verified, .model (raw definition)

lkm.LLM(base_url, model, *, api_key=None, flavor="openai", thinking="auto", timeout_scale=1.0, headers=None)
lkm.LLM.openai_compatible(base_url, model, *, api_key=None, thinking="auto", timeout_scale=2.0)
lkm.LLM.ollama(model="qwen3:1.7b", *, base_url="http://127.0.0.1:11434", thinking="auto")
lkm.LLM.llamacpp(base_url="http://127.0.0.1:8092", model=None, *, thinking="auto")
LLM.status() / is_available(force=False) / benchmark() / close()

lkm.LlamaCppServer(model="Qwen3-1.7B", quant="Q4_K_M", *, host, port=8092, home=None, ctx_size=4096,
                   threads=None, auto_download=True, thinking="auto", extra_args=None, progress=print)
LlamaCppServer.install() / start() -> LLM / stop() / known_models(); usable as a context manager

lkm.create_app(models, *, llm=None, api_keys=None, cors_origins=None, strict_model_names=False,
               strict_system=False, allow_derived_inputs=False, title=None) -> FastAPI
lkm.serve(models, *, host="127.0.0.1", port=8095, log_level="info", **create_app_kwargs)
```

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `This .lkm file is signed. Pass public_key=...` | Set `LKM_PUBLIC_KEY` or `--public-key` (section 3). |
| `InvalidSignature` | The file was signed by another workspace or a development key. Copy the key from the workspace that exported it. |
| `Invalid bundle members or size`, `Corrupt artifact`, `Bad CRC-32` | The file was damaged in transfer or is not an `.lkm`. Download it again. |
| Answers never mention the LLM (`synthesis_used: false`) | `thinking` is `off`, the LLM is not reachable (`GET /health/ready` shows `llm.live`), or the answer is a rule decision (never reworded). |
| `fidelity_verified: false` | The LLM changed a number, date or ID; the deterministic answer was returned. Try a larger model or `--thinking off`. |
| `--llm managed` warns and serves without an LLM | The download or start failed (offline host, unsupported OS). Run `lkm llm setup` to see the error, or use Ollama / an existing server. |
| Slow first LLM answer | The model is loading. Later answers reuse llama.cpp's warm prompt cache. |
| `401 Invalid or missing API key` | Send `Authorization: Bearer <key>` or `x-api-key`. |
| `404 The model 'x' does not exist` | Several models are loaded (or `--strict-model-names`); use a name from `/v1/models`. |
| Answers differ from the platform Playground | Compare `X-LKM-Model-Digest` with the build you expect; the Playground may be on a newer build. Conversations that rely on stored case records or connector lookups on the platform need those facts supplied explicitly in `lkm`. |
| `403 Input requires stronger authority` | A derived field was sent to `/lkm/v1/evaluate`. Send its source facts, or `"mode": "simulate"` for what-if analysis. |

## 12. Limits and compatibility

* Answers come only from the model's compiled knowledge and rules. Out-of-scope
  questions get `status: "unsupported"`, not a general LLM answer.
* Not supported: tool/function calling (`tools` is ignored), `n > 1`, embeddings,
  audio and images. Server-side sessions are not kept; send the conversation in
  `messages` as with any OpenAI API.
* Connector-backed fields (live lookups registered on the platform) are not called
  by the library; supply those values as facts through `evaluate`. Chat text
  cannot set them.
* Platform case records (`case_id` facts stored in the workspace), server-side
  chat sessions, tool calls and the platform's per-tenant quotas and audit log do
  not exist outside the platform.
* `.lkm` formats `lkm/1.0` and `lkm/2.0` load. v1 files are compiled in memory at
  load time (slower start, same answers).

## 13. For maintainers

* Package: `pyproject.toml` builds `logicfoundry-lkm` with hatchling. The wheel
  contains `lkm/` and only the dependency-light engine modules listed under
  `[tool.hatch.build.targets.wheel] only-include`.
* `lkm/model.py` holds the chat pipeline the standalone server used to carry in
  `logicfoundry/standalone.py`; that module is now a thin platform wrapper around the
  library, so there is one implementation.
* Shared helpers moved to dependency-free modules: `logicfoundry/common.py`
  (hashing, canonical JSON, `.env` lookup) and `logicfoundry/serving.py`
  (extras compilation, presentation hints, decision test runner). The platform
  imports them from there.
* `ThinkingEngine` accepts explicit `model`, `api_key`, `mode`, `flavor`
  (`llamacpp` or `openai`) and `transport`, so the library can pair any server
  without environment variables. The platform's env-configured `ENGINE` is unchanged.
* The platform exposes `GET /lkm/v1/signing-key` for the public key.
* `python -m logicfoundry.manage serve` now runs through the library
  (`logicfoundry/standalone.py`). It keeps its previous contract: strict system
  prompts and derived facts accepted on `/lkm/v1/evaluate`. Chat on that server now
  ignores user-stated derived or connector values, matching the platform runtime.
* Tests: `tests/test_lkm_library.py` (API, LLM pairing against a fake OpenAI server,
  server, CLI, and a check that the library imports nothing outside the wheel's
  module list with the platform's heavy dependencies blocked).
* `scripts/build_sample_lkm.py` regenerates `examples/lkm/desk-loans.lkm` and its key.
