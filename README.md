# LogicFoundry

LogicFoundry turns domain policies into executable, versioned decisions on a CPU. Ask what a policy says to see cited evidence. Ask what to do with a case to apply its rules to the case facts, inspect the deciding rule, or find out which observation is still needed.

For example, a notice arriving on day 38 sits between a 30-day window and a 45-day outage exception. LogicFoundry can show the standard and specialist outcomes conditional on a verified outage. It can then consult an authorized connector and record the resulting decision against the deployed model digest. A conventional retrieval-augmented assistant sends relevant passages to its language model to interpret. LogicFoundry adds a reviewed executable policy at the cost of encoding, testing, and maintaining that policy.

See the [paired RAG comparison](docs/POLICY_COMPARISON.md) for the workload, results, and reproduction command.

## Launch the local workspace

Install Docker with Compose v2. From the directory containing this file, run:

```sh
docker compose up --build -d
docker compose logs -f initialize
```

Open **http://localhost:3000** after initialization succeeds. The local deployment seeds **Equipment intake** and **Equipment loans** and signs you in as a demo author. The profile menu at the bottom of the sidebar switches between author, reviewer, operator, developer, auditor and administrator. This local stack binds the web service to loopback. It includes development identities and credentials. The production configuration is described in [the operations guide](docs/OPERATIONS.md).

Click **Look up a policy** to see a cited answer. Click **Evaluate a case** for a live lookup of the verified portal outage affecting C-1042. Open **Inspect** to see source identifiers, observations, rule applications and results. Use the model selector to switch to the second domain. A fresh model has its own rules, sources, test suite and API identifier.

### Run without Docker

Use Linux or macOS with Python 3.12, Node 22 or 24, npm, Make, LibreOffice Writer (the `soffice` executable), Tesseract with English language data, and fonts for OCR. The packaged Python environment uses PyMuPDF for PDF layout and Tesseract for scanned pages. The Word pipeline converts binary DOC locally. All model inference is CPU-only. Dependency installation requires package access on a fresh machine. Prebuilt images with their fixtures and CPU assets can subsequently run without model downloads.

```sh
make bootstrap
make migrate
make seed
make thinking-setup   # downloads llama.cpp + THINKING_MODEL (Qwen3.5-0.8B GGUF)
make dev
```

## SLM + LKM Hybrid Intelligence (`llama.cpp` + `THINKING_MODEL`)

LogicFoundry pairs its deterministic Logical Knowledge Model (verified OKF v2, typed rule engine, hybrid BM25F + doc2query + TF-IDF retrieval, learned reranker, and Fidelity Gate) with a fast CPU Small Language Model (`THINKING_MODEL=Qwen3.5-0.8B` in `.env`) served locally via `llama.cpp`:

- **At build time**, an optional DeepSeek API call structures source documents and can propose training questions. The local compiler also accepts supported source patterns and native OKF. The authoring interface exposes source anchors and verification warnings.
- **At runtime**, local Qwen can assist with intent, query expansion, and prose on retrieval answers. A typed result is rendered from the LKM. General policy questions recognized by the router quote compiled passages. Other generated responses have checks for material values and citation IDs. The proof inspector shows which stages ran.
- **6-step Model Builder:** Open **Model Builder** in the sidebar to `Create → Knowledge (OKF) → Compile → Build → Playground → Export` (`.lkm` or OKF `.zip`), or serve any exported `.lkm` standalone via `.venv/bin/python -m logicfoundry.manage serve model.lkm --port 8095`.

## Run a model outside LogicFoundry (`lkm` Python library)

The `lkm` library (`pip install "logicfoundry-lkm[serve]"`, built from this repository's `pyproject.toml`) loads an exported `.lkm` file on any server, pairs it with a small LLM (Qwen3 on llama.cpp by default, or Ollama, vLLM, LM Studio or any OpenAI-compatible API), and serves an OpenAI-compatible `/v1/chat/completions` API. It reuses the platform's engine modules, so decisions and citations match the platform.

```bash
export LKM_PUBLIC_KEY=$(cat examples/lkm/desk-loans.pub)
lkm verify examples/lkm/desk-loans.lkm
lkm serve examples/lkm/desk-loans.lkm --port 8095            # Qwen3-1.7B on CPU, downloaded on first run
lkm serve examples/lkm/desk-loans.lkm --llm none             # deterministic LKM only
```

In the workspace, **Ship → Operations → Use outside LogicFoundry** gives the download links, the signing key and copy-ready commands. The complete guide is [docs/LKM_LIBRARY.md](docs/LKM_LIBRARY.md).

The developer profile uses SQLite and local content-addressed blobs. The Compose profile uses PostgreSQL, MinIO, separate control and runtime services, an asynchronous worker, and a durable fixture connector. Both use the same compiler, evaluator and public interfaces. The Node frontend on port 3000 proxies same-origin API calls. The local Python API on port 8090 also serves interactive OpenAPI documentation at /docs.

## Turn a training dataset into an LKM

Instead of fine-tuning a model on a domain dataset, upload the dataset itself. Question/answer, instruction (Alpaca), prompt/completion, OpenAI chat and ShareGPT records in `.jsonl`, `.json`, `.csv` or `.tsv` compile into cited knowledge sections without training. Paraphrases with the same answer are merged, conflicting answers are flagged for review, and a held-out slice of paraphrases measures accuracy on unseen questions. Pick a domain profile (medical, banking, ecommerce, insurance, telecom) for terminology, PII redaction, escalation hand-offs and disclaimers. Try it with `fixtures/banking-faq.jsonl`. See [Enterprise domains](docs/ENTERPRISE.md).

## Build a model from a document

1. In **Model studio → Projects**, enter a name and create a model in the active project. You can also create a separate project.
2. In **Knowledge**, upload `fixtures/service-desk.txt`. Open the completed conversion and click **Apply candidates**. Two threshold clauses become executable rules, and a definition becomes a reference goal.
3. In **Model studio → Review**, inspect the source passages alongside their linked rules. Classify each passage and save dispositions as the author. In **Editor**, add the case below to the `examples` array and save the draft.
4. Switch to the reviewer identity, select **Review**, approve the revision and compile the build. A failed example gives the candidate a nonqualified status. Change the draft, review and compile again to publish a correction.
5. Open **Evaluations**, select the build and run the suite. **Find changed cases** compares a candidate draft with a selected baseline, including threshold-adjacent inputs.
6. Switch to the operator identity, open **Deployments**, select the qualified build and deploy to staging. In **Playground**, select its alias and enter `dispatch priority=4`. The expected result is expedited. The deployed model is independent of subsequent draft edits.

```json
{"goal":"dispatch","facts":{"priority":4},"status":"answered","output":{"result":"expedited"}}
```

The intake fixture also supports document-driven generation across a base window, verified extension and fallback. A reviewer remains responsible for mapping passages outside the built-in extraction patterns. The draft's issues and passage dispositions expose remaining work. The writable model format supports additional evidence, rules, terms and decision tables without modifying the runtime.

## Developer quickstart

Create a developer key in **Operations** as an administrator. For a single-machine development installation you can alternatively issue one with `.venv/bin/python -m logicfoundry.manage key`. Export it as `LF_API_KEY`. Use just the base origin, without the /v1 suffix, for native /lkm/v1 endpoints.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:3000/v1", api_key=os.environ["LF_API_KEY"])
reply = client.chat.completions.create(
    model="equipment-intake:staging",
    messages=[{"role":"user","content":"What is the standard notice window?"}],
)
print(reply.choices[0].message.content)
```

```sh
curl -sS http://localhost:3000/lkm/v1/evaluate \
  -H "Authorization: Bearer ${LF_API_KEY}" -H 'Content-Type: application/json' \
  -d '{"model":"equipment-intake:staging","goal":"route_notice","case_id":"C-1042","mode":"live"}'
```

The case spans 38 days from incident to notice. With a fresh positive outage receipt, the result is standard intake. In inspect mode the engine asks for the observation. See [integration contracts](docs/API.md) for search, proof access, streaming, tool continuations, live writes and idempotency.

## Source map

| Location | Contents |
|---|---|
| apps/web/app | Next.js workspace, theme system, generated API types and browser API client |
| logicfoundry/engine.py, relations.py, lint.py | Pure typed evaluator, finite positive relational reasoning and compile-time diagnostics |
| logicfoundry/documents.py, converter.py, window_template.py | PDF/OCR, DOC/DOCX, Markdown/OKF, TXT and source-linked candidate generation |
| logicfoundry/artifact.py | Deterministic signed .lkm archives, digest validation, FTS5 indexing and ranking |
| logicfoundry/control.py, jobs.py, lifecycle.py | Registry, authoring, review, asynchronous compilation, evaluation and releases |
| logicfoundry/runtime.py, connectors.py, extensions.py | Serving, conversations, tool selection, HTTP adapters, receipts, reconciliation and shadow comparison |
| logicfoundry/access.py, storage.py, migrations | Authentication, resource policy, tenant isolation and transactional storage |
| schemas, fixtures, tests | OpenAPI, model schema, two reference models, six sample source files, boundary cases and acceptance tests |
| scripts, ops, .github/workflows | Setup, fixture generation, backup, restore, benchmark, release CI and deployment configuration |

The original implementation contract is included in [PRD.md](PRD.md). [Verification and qualification](verification/ACCEPTANCE.md) identifies tested behavior, deployment assumptions and conditions that require customer data.

