# LogicFoundry
## Product requirements and implementation contract

**Version 1.0 | 5 December 2026 | Audience: coding agents, engineering, product and domain reviewers**

**Final platform name:** LogicFoundry. **Model type:** Logical Knowledge Model (LKM). **Deliverable:** a standalone, multi-tenant application that builds an LKM from domain documents, tests the resulting model through its real service interface and deploys it to a CPU inference endpoint.

## 1. Product outcome and release boundary

A domain owner brings policy manuals, operating procedures and amendments. A developer leaves with a model identifier, a base URL, a scoped API key and reproducible evidence of which questions that model answers correctly. A change to one clause must be traceable all the way to a changed decision, a release approval and the version currently serving an application. A customer must be able to run the delivered system locally from the repository and self-host the same application on CPU infrastructure.

The first release must support English PDF, binary DOC, DOCX, Markdown and TXT input. It must include local parsing, candidate rule generation, source-linked authoring, corpus retrieval, a typed reasoner, multi-turn clarification, registered tools, a model registry, evaluation, deployment, rollback and a usable web interface. Implement the control plane and inference service as separate processes so inference can continue on its last verified revision during a builder outage. The CPU requirement applies to generation, testing and serving. CPU-based OCR and layout extraction are permitted. Generative LLM calls, remote embeddings and downloaded-at-query-time models are outside the required execution path. Ship an offline dependency manifest and a way to preload OCR assets.

The business objective is to retire an LLM path for a named domain workload when independent evaluation supports that decision. The model’s capability manifest declares its supported languages, goals, operations and authority boundaries. A request beyond that manifest must have a visible disposition. Product analytics must include unsupported requests when calculating the share of customer traffic served. Defining a narrower manifest after examining test failures requires a new evaluation and disclosure of the changed denominator.

Use fictional equipment-claim intake as the reference installation. The fixture determines queue routing and requests missing information. It makes no determination about payment or insurance coverage. To qualify the platform as domain-independent, also ship a second, smaller pack for an internal equipment-loan desk. This pack must use the same compiler for loan eligibility, loan-period lookup and a checklist. Neither domain may appear as a conditional branch in shared engine code. English is the launch language. Multilingual grammars, predictive modeling, billing, a connector marketplace and arbitrary customer-supplied executable plugins are subsequent product decisions.

## 2. Users, ownership and product surfaces

| Role | Required user outcome | Authority |
|---|---|---|
| Tenant administrator | Create projects, onboard people, register connectors, rotate keys and define retention | Tenant operations and grants. Access to restricted source material requires an explicit grant |
| Domain author | Upload sources, propose mappings, create goals and write cases | Edit drafts within assigned projects |
| Domain reviewer | Inspect conflicting clauses, approve rule semantics and sign off on behavior changes | Approve a specific digest and scope |
| Release operator | Compare qualified revisions, deploy, monitor and restore a previous version | Promote qualified artifacts to assigned environments |
| Application developer | Exercise the SDK, inspect authorized evidence, integrate tools and diagnose failures | Scoped inference, retrieval, trace and sandbox access |
| Evaluator or auditor | Run independent test sets and reconstruct a result | Holdout labels and audit reads controlled separately from authoring |

People can hold multiple roles. Enforce separation of author and final production approver for a changed rule. A local demo should provide distinct seeded identities and document the switch between them. Roles grant operations. Source-, model- and environment-level grants also govern access to individual objects. Every screen must guide an authorized user to the next meaningful action and describe how to recover from an error.

**Workspace and project setup.** Show projects the caller can access, latest build, active deployment, qualified goals and outstanding issues. The create flow asks for domain, language, owner, intended questions and authoritative source types. It can start blank or import a sample. Keep source revisions and production releases independently visible. Uploading a new manual must never silently change the deployed model.

**Source library and review desk.** Support multi-file upload, progress, conversion diagnostics and revision history. Display source and extracted interpretation side by side. Highlight the original page region, paragraph, line or table cell. The author can split a clause, bind a definition, link a footnote, attach an exception or mark a passage illustrative. The reviewer sees what changed, who proposed it, which goals depend on it and a worked case demonstrating the difference. Save the decision, reason, source fingerprint and reviewed draft hash.

**Model studio and playground.** Provide editors for goals, aliases, typed fields, rule tables, proof templates, connectors and examples. Validate drafts immediately and return field-level errors. The playground offers chat and structured inputs, model revision, event date, execution mode, source evidence, proof steps, tool arguments and replay. Show a clear visual distinction between simulated writes, pending operations and confirmed external changes. The playground must call the same authenticated endpoints customers use.

**Releases and operations.** A release page shows the candidate digest, test suite, uncovered goals, unresolved blockers, changed-case witnesses, deployment history and rollback action. The operations page groups failures by intent parsing, missing evidence, rule conflict, connector error, insufficient permission or resource limit. Build keyboard navigation, labeled controls, accessible tables, dark and light themes, and a compact integration guide with copyable requests.

## 3. Architecture and repository contract

Use Next.js and TypeScript for the web client, Python and FastAPI for the control and inference APIs, Pydantic for shared wire validation, SQLAlchemy with Alembic for persistence, PostgreSQL for transactional metadata, S3-compatible object storage for source and model bytes, and SQLite FTS5 for read-only indexes. Use a dedicated Python worker for CPU-heavy parsing, compilation and evaluations. Make dependency versions, CPU architecture and external binaries explicit in lockfiles and container manifests. Build a working reference evaluator before optimizing its execution plan.

| Repository area | Owns | Allowed dependencies |
|---|---|---|
| apps/web | Authenticated workspace, studio, review, playground, releases | Generated TypeScript API client |
| services/control | Projects, sources, grants, jobs, review, registry, qualification and release administration | Database, object store and domain packages |
| services/runtime | Chat, retrieval, typed evaluation, proof access, tool continuations | Verified model loader, evaluator, policy and runtime stores |
| workers/build | Document conversion, extraction, compilation, indexing and evaluation jobs | Compiler, adapters and immutable inputs |
| packages/lkm-core | Typed AST, compiler, pure evaluator, renderer and reference schemas | Standard libraries and pinned CPU packages |
| packages/connectors | Registry, typed connector adapters, validation, authentication and receipts | Shared schemas and approved network clients |
| fixtures, tests, ops, docs | Two example domains, conformance cases, deployment, migrations, runbooks | Public entry points wherever practical |

Use PostgreSQL as the first job queue. A transaction inserts a job and its immutable input references. Workers claim eligible rows with row locks and skip locked rows, then commit the lease before doing expensive work. Persist lease owner, expiry, attempt number and fencing token. A stale worker must fail its conditional completion update after another worker takes ownership. Write intermediate outputs to attempt-scoped object keys and promote only validated outputs. Retry transient storage or worker errors with bounded backoff. Repeated deterministic parse errors should finish with an actionable diagnostic.

Keep a pure execution interface accepting bundle, goal, authorized observations, evaluation timestamp and budgets. It returns a typed result plus any requested obligation. It cannot read clocks, files, sockets or secrets directly. The runtime handles identity, authorization, source access, fresh observations and external calls around this interface. A replay supplied with the same effective bundle, facts, time and configuration must reproduce the decision and decisive rule identifiers. Use this interface in CI, workers, playground and production.

## 4. Data model, identity and consistency

Use server-generated UUIDs for stable objects and SHA-256 digests for immutable content. All tenant-owned rows carry tenant_id. Enforce tenant-aware foreign keys, uniqueness and access policies. A random object ID or a caller-supplied tenant header is insufficient authority. Separate the login principal, service account, end-user delegation and external tool identity in the request context. Store UTC instants for system events and retain the named time zone and calendar semantics for domain dates.

| Record family | Minimum fields and invariants |
|---|---|
| tenants, principals, memberships, grants, api_keys | Scope, resource, environment, privilege, validity, revocation and key fingerprint. Display a newly issued secret once |
| projects, models, draft_revisions | Stable parent, tenant, owner, slug, capability profile, optimistic revision number and immutable reviewed snapshot |
| sources, source_versions, blocks, evidence_refs | Hash, object key, format, parser configuration, conversion diagnostics, block identity, source locator, effective dates and access descriptor |
| goals, predicates, rules, rule_edges, approvals | Stable semantic key, schema, AST revision, source spans, effective interval, scope, dependency and reviewer decision linked to digest |
| jobs, builds, artifacts, qualifications | Input digest, lease, status, attempts, compiler version, manifest digest, signature, suite digest, report and eligible goal set |
| environments, deployments, aliases | Environment, alias, target digest, previous target, generation number, actor and transaction time |
| conversations, cases, observations | Tenant, principal scope, pinned digest, confirmed facts, provenance, applicable time, freshness, case revision and expiry |
| tools, tool_versions, invocations, action_receipts | Capability, schema digest, execution owner, identity, validated arguments hash, idempotency key, state, deadline and external operation ID |
| evaluation_sets, runs, case_results, proofs, audit_events | Access class, suite revision, expected and observed state, ordered proof references, trace ID and retention class |

At minimum add unique constraints for project slug within a tenant, semantic key within a model revision, deployment alias per environment, source revision fingerprint per source, and write idempotency key within its operation scope. Index active model grants, evidence by source revision, jobs by status and eligibility time, invocations by external operation ID and audit events by tenant and timestamp. Use row-version checks on concurrent edits. Return a conflict and the currently readable revision when an editor saves against an outdated draft.

PostgreSQL row-level security is a second enforcement layer. Configure tenant context transaction-locally on pooled connections and use a restricted application role. Verify policies also apply to the deployed access path, including table-owner behavior. Permission checks extend to object storage, signed download links, search results, derived proofs and caches. A derived fact inherits restrictions from its supporting observations. A query may disclose it under a separately authored publication policy only when that alternate disclosure path has an explicit test and approval.

## 5. Source ingestion and knowledge generation

**ING-01. Upload and normalize.** Accept multipart files or a bounded upload session. Calculate the digest while streaming. Record declared media type, detected type, original name, size and uploader. Reject mismatched types with a specific diagnostic. Initial configurable limits are 50 MiB per file, 500 pages per document and a 10-minute conversion deadline per file. Enforce archive expansion and parser memory limits independently of the upload size. Reject encrypted files with a clear request to provide a readable copy. An interrupted upload leaves no visible complete revision.

**ING-02. Preserve evidence.** Digital PDFs use reading-order and layout extraction. For image pages, invoke CPU OCR and retain the page image reference, coordinates and OCR configuration. Check headers, footnotes and continued tables before converting them into propositions. Legacy DOC uses an isolated LibreOffice conversion followed by the DOCX or PDF path. Pin the converter version and retain both hashes. DOCX uses section, paragraph and table coordinates and a declared tracked-changes policy. Markdown retains headings, lists, links, tables and optional OKF frontmatter. Plain Markdown without OKF metadata is valid input. TXT retains encoding, line numbers and offsets. Define character offsets as Unicode code points into the identified decoded revision. For PDF boxes store coordinate origin, page dimensions, rotation and units. The viewer must round-trip from evidence ID to the relevant original content.

**ING-03. Generate a draft model.** The builder first identifies definitions, table facts, conditions, exceptions, procedural steps and examples. Use configurable domain lexicons, heading scopes, finite clause grammars and table mappings. Implement at least definition, inclusive/exclusive threshold, date window, conditional routing, explicit exception and required-document patterns. Every successful match yields a candidate AST, the exact spans used, bound and unbound variables, and a controlled-English rendering. Pattern matches can propose vocabulary and aliases. An author approves new terms before they affect production language parsing.

Treat “if approved” and “only if approved” as different relationships. An author must be able to inspect both the positive case and an example in which the reverse implication would be wrong. Preserve unresolved references such as “except as described in Appendix B”. Track an applicable but missing appendix as a blocking dependency for the affected goal. Unrecognized text remains searchable with a classification and contributes to the coverage ledger. Every in-scope passage must receive a disposition before the corresponding decision goal can qualify. Independent goals with complete dependencies may qualify in the same release.

**ING-04. Handle change.** Re-uploads with identical contents and parser configuration reuse extraction work within the tenant while retaining source identities and ACLs. Align changed passages by stable semantic keys, heading context and normalized content. Keep uncertain alignments for review. Show old and new numbers, modalities, exception scope and effective dates. Create a new review requirement when meaning, source authority or evidence visibility changes. Carry prior approval forward only for byte-identical reviewed inputs and identical semantic dependencies. An old build remains reproducible from its immutable snapshot for the configured retention period.

## 6. Executable model, compiler and package

Use a versioned JSON abstract syntax tree as the executable authoring contract. Markdown and OKF form the human-readable concept layer. Code execution is restricted to the engine’s named operators. Bundle loading must never evaluate expressions via host-language eval, import customer modules, or run instructions embedded in documents. Validation errors include code, source location, object key, failing AST path and an actionable explanation.

Support boolean, integer, decimal, string, enum, date, instant, duration, entity reference, typed record and finite collection. Represent decimal values on the wire as strings with an explicit scale policy. Operators include lookup, reference, literal, comparison, membership, conjunction, disjunction, explicit negation, bounded joins, existence, universal checks, counting, date arithmetic and deterministic aggregation. Money requires a currency. Time calculations require a calendar convention. Mixed currencies or incomplete collections produce an explicit unresolved condition unless a reviewed conversion rule or completeness fact applies.

The following is one rule entry for the seeded model. The fixture must also contain rules for the extended window and fallback, and a validated chronology constraint. Here the dependency list names the complete rule family that must be available during evaluation. It is separate from the directed predicate dependency graph used to check recursion.

```json
{
  "ir_version": "1.0",
  "rule_id": "notice.base",
  "goal": "route_notice",
  "scope": {"product": "equipment_demo"},
  "when": {"op": "lte", "args": [
    {"op": "ref", "path": "case.elapsed_days"},
    {"op": "literal", "type": "integer", "value": 30}
  ]},
  "then": {"route": "standard"},
  "evidence_ids": ["B1"],
  "required_rule_family": ["notice.base", "notice.extension", "notice.fallback"]
}
```

An approved snapshot compiles through schema validation, name resolution, type checking, scope and authority resolution, dependency analysis, model lints, index creation and deterministic packaging. Reject unknown operators, unbound required variables, unit mismatches, cycles through negation or overrides, and unresolved overlaps in unique-hit tables. Allow positive recursion only over finite domains with a fixed-point evaluation bound. The compiler must reject a recursive rule that can generate an unbounded sequence of new values. Distinguish known-invalid rules from analyses that exceed a validation budget. Both block qualification of the affected goal.

The distributable artifact uses the extension **.lkm**, implemented as a ZIP archive with a versioned manifest. Include canonical JSON for types, goals, rules and tool schemas, language definitions, reviewed concepts, evidence locators, templates, deterministic index inputs and a prebuilt read-only search index. Include publishable example tests. Keep secret credentials, customer cases, restricted holdout labels and private signing keys external. Build SQLite from sorted inputs with pinned binaries and normalized settings, and verify byte reproducibility in the supported build image. Normalize archive member ordering, timestamps and permissions. Record build time and actor in the registry, outside deterministic payload identity.

Compute a manifest digest from canonical unsigned manifest bytes listing each member’s hash, byte size and relative path. Keep the manifest and its detached Ed25519 signature outside their own member list. Sign with a configured key ID and verify against a trusted keyring before activation. Validate archive paths, file counts, size limits, duplicate names, member digests and supported format versions before making an artifact visible. Corrupt, incompatible or explicitly revoked bundles cannot become ready. Retain the last trusted eligible version when a new candidate fails verification.

## 7. Inference semantics and proof construction

**RUN-01. Determine applicable knowledge.** Resolve the requested alias once, pin the model digest and select the governing source versions by the goal’s declared event date. A request may ask what the platform knew at an earlier system time. In that mode, filter observations by both the policy’s effective interval and the observation’s recorded time. Use half-open validity intervals. Missing dates that could switch the applicable policy trigger clarification. Competing records with identical authority and overlapping validity require an authored precedence rule or a conflict result.

**RUN-02. Evaluate incomplete information.** Preserve positive and negative support separately for each atomic predicate. The four evidence states are positive only, negative only, neither and both. A missing outage report establishes “unknown” unless the authoritative provider explicitly guarantees completeness for that period. A reported absence of an outage is an explicit negative observation. Store its authority and timestamp just as for positive observations. Absence, upstream outage and forbidden access must stay distinguishable internally.

For a decision table with partially known inputs, evaluate the outcomes reachable under the remaining admissible assignments. A definitive answer requires a nonempty set of admissible completions, a single common output, complete approved dependencies, and a proof sufficient under the caller’s permissions. For a contradictory field, branch over the competing admissible values after applying the declared authority rules. If the result varies and the contradiction is decisive, return conflict. A contradictory fact irrelevant to the result need not block a valid decision. Preserve that fact in the appropriately restricted trace. Impossible input combinations return invalid facts. Over-budget reasoning returns a bounded incomplete result. Never derive an arbitrary conclusion from an empty set of admissible worlds.

Use interval partitions induced by reviewed thresholds for numeric rules, finite enumeration for enums, and short-circuit evaluation where every completion agrees. Prioritize constraints that eliminate the most branches and use a stable predicate-key tie break. Suggested default limits per request are 2,000 expanded states, 64 rule levels and 250 milliseconds of evaluator CPU time. Make each limit configurable within deployment caps. Deterministic state limits are appropriate for reproducible tests. A wall deadline protects the service on slow hosts. A timeout trace must identify which bound fired.

**RUN-03. Construct the proof.** Each returned assertion maps to a proof node of type observed fact, source fact, rule application, calculation or rendered conclusion. Nodes record typed values, input node IDs, rule revision, evidence locator and applicable time. Deduplicate repeated subderivations and preserve edge order for noncommutative operations. A “why not” request identifies the failed or missing conditions for a named alternative. A “what if” request evaluates an isolated overlay on the confirmed case and labels hypothetical values. Disable live writes and keep hypothetical facts out of persistent case truth.

**RUN-04. Render the answer.** Produce a typed answer frame containing status, goal, output, decisive reasons, missing facts, allowed citations, next action and trace ID. Render English from approved templates and exact formatted values, with explicit pluralization, unit and date behavior. Use tables for comparisons and checklists for procedures. Every material claim must have a backing field or authorized extract. Return an explicit status when no reliable interpretation or proof exists. A quotation from a source can answer a reference question while a decision under that source remains pending review.

| Native result status | Required external behavior |
|---|---|
| answered | Provide typed result, evidence references and trace ID |
| clarify | Ask the smallest useful question about intent or an acceptable user-supplied fact |
| needs_evidence | Identify the permissible next step when an authoritative fact is missing |
| tool_required | Return a registered pending client-owned tool invocation |
| conflict | Identify the disputed proposition and authorized review path |
| unsupported | Return supported alternatives or reference search when permitted |
| invalid_facts | Identify incompatible case inputs that must be corrected |
| limit_reached | Return incomplete status and record the exhausted bound |
| action_pending / action_completed | Distinguish uncertain execution from a confirmed receipt |

## 8. Language, retrieval and conversational state

Compile each goal into an intent schema containing representative utterances, role and field constraints, synonyms, entity aliases and clarification prompts. Use exact identifiers and grammar recognition first. Generate alternatives using token and character n-gram overlap where a user paraphrases a supported request. Type-check candidate parses against the domain schema. Calibrate the acceptance threshold and the minimum winning margin on development cases and store both in the model revision. If two plausible parses would perform materially different actions, ask a clarifying question. A similarity score alone can never authorize a write or certify a policy decision.

Turn “Does C-1042 still go to the normal queue?” into route_notice with the case reference. Turn “What does normal queue mean?” into a definition lookup. “Move it there” needs both an unambiguous prior entity and an explicitly known target route. Store only confirmed fields, pending questions and their provenance as conversation state. When the user corrects an incident date, invalidate dependent elapsed-day and routing results. Authoritative facts cannot be overwritten by untrusted chat input. Show the discrepancy and offer an authorized resolution. Pin subject, tenant and model digest for a continuation.

Index document blocks with parent context, source revisions, tags and validity intervals. Build lexical, exact-identifier and approved-alias candidate lists. Fuse ranks using the sum of 1/(k + rank) across lists that contain an item. Use one-based ranks, initial k of 60, stable block ID tie breaks and configurable candidate count. For SQLite BM25, normalize ordering at the adapter boundary so better matches rank first. Generate queries with a constrained tokenizer and parameterized bindings. Preserve the original user query for the trace subject to retention.

Apply permissions and temporal eligibility before selecting visible top results. For shared immutable indexes implement an authorization-aware SQL join to an ephemeral allow-list or use isolated partitions for visibility classes. Filtering only after a global top-k can hide entitled results and leak ranking signals. Retrieve a clause with its context, headers and footnotes. For a binding goal, expand all declared dependencies independently of the initial top-k. The caller receives a generic insufficient-evidence result if a required dependency is restricted. Avoid naming restricted records, reporting their counts or presenting an unauthorized inference.

Changes to permissions invalidate relevant caches immediately through a grant-generation check. Cache keys include tenant, entitlement generation, model digest, effective date and all result-affecting query fields. Cache case-specific decisions only when the case revision, observation freshness and binding identity are also included. The evaluation suite must contain a user who loses access between a successful search and opening its proof. The second request must enforce current permissions.

## 9. Tool calling and external actions

A connector developer registers a versioned capability declaring name, effect class, input and output JSON schemas, predicate supplied, issuer, freshness limit, allowed host, authentication strategy, idempotency support and reconciliation behavior. Use a restricted JSON Schema subset with required properties, enumerated scalar types, bounded arrays and explicit additional-properties behavior. An administrator binds a tenant credential by opaque reference. Model authors can choose registered versions and map fields in the studio. A compiled model cannot introduce executable URLs or acquire credentials from an uploaded document.

Ship a read connector and a reversible queue update backed by a separate reference HTTP service with durable case state. Both must traverse the production connector adapter, authorization layer and receipt store. Provide a configurable HTTPS JSON connector for an administrator-approved service with static request mappings, deadlines and validated response mappings. Require authenticated transport, a host allow-list and bounded responses, and constrain redirects, DNS targets and credential scope. Give the local fixture a narrowly configured service address. An unauthenticated browser message cannot become an authoritative connector observation.

The request planner selects a tool only when it can resolve a decisive unknown or satisfy an explicitly requested action. Use caller, tenant and case authorization to filter eligible capabilities. Enforce a default maximum of four tool turns and one outstanding client-owned invocation per conversation. Repeating a completed read with the same fresh observation should reuse that observation. A provider returning “no record” yields unknown unless its contract explicitly defines an authoritative negative for the queried period.

In **client execution**, return an OpenAI-style function call. Persist the invocation bound to tenant, principal, model version, operation, exact argument hash, case revision and expiry. On the next request, verify its call ID, schema, execution owner and freshness before resuming. An ordinary client result can satisfy a user-supplied field. An authoritative field additionally requires an authenticated connector receipt or server-side verification of a trusted receipt reference. Duplicate delivery of the identical result returns the same continuation outcome. Conflicting duplicates receive a conflict error and are audited.

In **hosted execution**, persist the operation intent before dispatch. For a write, recheck permission and expected case revision, then send a stable external idempotency key. The reference connector and downstream service must persist receipts keyed by that identity. A retry with the same key and identical intent returns the original result. Reuse with changed arguments is a conflict. An ambiguous timeout enters reconciliation. Query by external operation ID before retrying. When reliable deduplication is unavailable, an uncertain write stays pending for operator review. Never report completion until the committed external state or authoritative receipt has been verified. Rolling back a deployed model does not undo committed business actions.

## 10. API contracts and developer integration

Generate OpenAPI for both services and a typed TypeScript client during CI. Version business endpoints under /lkm/v1 and expose a named OpenAI Chat Completions compatibility profile under /v1. Serve them through one configurable base origin. Runtime authentication accepts tenant-scoped bearer API keys or validated service tokens. Browser control-plane requests use an authenticated session and CSRF protection for mutations. Never include control-plane privileges in an inference key by default.

| Method and route | Contract |
|---|---|
| POST /lkm/v1/projects, POST /lkm/v1/models | Create a tenant-scoped project or model draft. Return stable ID and revision |
| POST /lkm/v1/models/{id}/sources | Multipart source upload. Return 202 with source revision and conversion job ID |
| GET /lkm/v1/jobs/{id}, GET /lkm/v1/models/{id}/sources | Inspect progress, safe diagnostics, source revisions and extraction disposition |
| GET/PATCH /lkm/v1/models/{id}/draft | Read or edit typed goals, rules, language, tool bindings and templates. PATCH requires If-Match |
| POST /lkm/v1/models/{id}/reviews | Approve or reject named objects at a draft digest. Return review ID and remaining blockers |
| POST /lkm/v1/builds, GET /lkm/v1/builds/{id} | Compile an immutable reviewed snapshot. Return job status, diagnostics and artifact digest on success |
| POST /lkm/v1/evaluation-sets, POST /lkm/v1/evaluations | Version a case set or run it against a digest. Return 202 and a result handle for an evaluation |
| GET /lkm/v1/evaluations/{id} | Return per-goal report, aggregate gates and authorized case details |
| POST /lkm/v1/deployments, POST /lkm/v1/deployments/{id}/rollback | Promote or restore a qualified digest using expected alias generation |
| GET /v1/models, POST /v1/chat/completions | List eligible models or execute the declared chat profile |
| POST /lkm/v1/retrieve, POST /lkm/v1/evaluate | Return evidence passages or evaluate a typed goal with current scope and time |
| GET /lkm/v1/proofs/{id}, GET /lkm/v1/evidence/{id} | Return authorized proof steps and immutable source locators with current access checks |
| POST /lkm/v1/tools, POST /lkm/v1/tools/{id}/test | Register a capability or run a fixture-backed schema and connectivity test |

For the remaining UI workflows, implement documented routes for invitations and role changes, scoped key creation and revocation, connector credential binding, case and test-set import/export, audit pagination, model export/import and source retirement. List routes use bounded cursor pagination with a stable secondary sort key. Jobs return accepted, running, succeeded, failed or canceled with progress, phase and actionable errors. Cancellation is cooperative and prevents publication after the cancellation fence has been recorded.

### 10.1 Native evaluation example

The following request targets the seeded model with previously loaded authoritative case dates. The as_of value selects the reference date for observations. The goal contract selects the incident date for policy applicability. The response shows a run in inspect mode, where the planner proposes the missing observation without contacting the provider.

```json
{
  "model": "equipment-intake:staging",
  "goal": "route_notice",
  "case_id": "C-1042",
  "as_of": "2026-06-09T12:00:00Z",
  "mode": "inspect",
  "facts": {}
}
```

```json
{
  "status": "needs_evidence",
  "goal": "route_notice",
  "output": null,
  "known": {"elapsed_days": 38},
  "missing": [{"predicate": "verified_outage", "source": "get_portal_outage"}],
  "citations": ["B1", "E1", "F1"],
  "trace_id": "trace_example_1042"
}
```

Include the actual immutable model digest and request ID in runtime response headers. Define three execution modes. Inspect reads already authorized stored facts and performs pure reasoning. Simulate runs hypothetical overlay facts and fixture tools against isolated state. Live can contact explicitly enabled connectors under current policy. Interactive testing defaults to inspect. Never silently downgrade a requested live action to simulation and report success.

The seeded case C-1042 has an incident date of 2 May 2026 and a notice date of 9 June 2026, both in UTC. The difference between those local dates is 38 calendar days. B1 is the base clause, E1 the outage extension and F1 the fallback. Store those dates as case observations with fixture authority, not as hardcoded runtime defaults.

### 10.2 Chat compatibility profile

Implement text user and assistant history, textual system instructions within a narrow supported presentation policy, tool messages, model IDs, function tool definitions, tool_choice of auto or none, n=1, and non-streaming JSON. Implement stream=true for ordinary text and one function call with documented SSE chunk shape, incremental content or tool-call deltas, finish reason and final [DONE] marker. Validate streamed tool arguments against the assembled complete JSON object in SDK tests. Buffer an evaluated and authorized answer before emitting its text. A disconnect must not imply successful action execution.

When the client supplies tools, intersect them with registered model capabilities and compare canonical schemas. Unknown or incompatible definitions receive an invalid-request error identifying the offending field. If tool_choice is none and a required fact is unavailable, return a truthful missing-evidence message. Preserve the regular Chat Completions response envelope, including id, object, created, model, choices[].index, message and finish_reason. An assistant tool call uses a stringified JSON arguments object, an opaque invocation ID and finish_reason of tool_calls. Append the assistant call and matching role=tool message to resume. Expose trace ID in a header. Unsupported parameters, arbitrary behavioral overrides, modalities and API families receive explicit documented errors. Omit optional token accounting unless measured according to an explicitly documented convention.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["LOGICFOUNDRY_BASE_URL"].rstrip("/") + "/v1",
    api_key=os.environ["LOGICFOUNDRY_API_KEY"],
)
reply = client.chat.completions.create(
    model="equipment-intake:staging",
    messages=[{"role": "user", "content": "What is the standard notice window?"}],
)
print(reply.choices[0].message.content)
```

Use 400 for malformed or unsupported options, 401 for missing credentials, 403 for forbidden operations on known authorized resources, 404 for inaccessible object identities, 409 for state or idempotency conflict, 413 for oversized payload, 422 for structurally invalid native input, 429 for quotas and 503 for temporarily unavailable serving infrastructure. A valid request can return a business conflict, pending verification or unsupported intent with HTTP 200. Native errors carry machine code, safe message, request ID, field path and retryability. Compatibility errors use the documented OpenAI error envelope. Publish example requests and recorded responses for at least success, clarification, a two-turn tool call, pending write and expired continuation.

### 10.3 Continuations, idempotency and version discovery

Return X-Request-ID, X-LKM-Model-Digest and X-LKM-Trace-ID on successful inference. After a conversational request, also return an opaque X-LKM-Conversation-ID. A caller that echoes this ID resumes a tenant- and principal-bound conversation. Bind tool continuations to the persisted invocation so a standard SDK can resume using the OpenAI call ID and message history alone. For text-only clients omitting the conversation header, support stateless history replay and allow a pinned model ID. Each fresh alias request without a recognized continuation resolves the currently active revision. Publish the distinction in the quickstart. Expired, withdrawn or cross-principal continuations cannot resume using an earlier grant.

On long-running control-plane POST operations accept an Idempotency-Key header. Associate it with a tenant, route, subject and canonical body digest. Identical retries return the original job or deployment receipt, including when the first response was lost. A different body under the same key receives 409. Make receipt retention longer than the documented client retry horizon. For external writes keep business operation identities independent of short-lived HTTP keys. Expose a capability document at GET /lkm/v1/models/{id}/capabilities containing supported goals, accepted API options, tool contracts, runtime limits and current model digest within the caller's permissions.

## 11. Qualification, deployment and operations

A build can be valid for inspection while containing unsupported questions. Track compile success, functional qualification, pilot qualification and deployment separately. Qualification binds the exact artifact digest, public suite revision, private evaluation evidence where available, runtime compatibility profile and eligible goals. Sandbox deployments require functional acceptance and may use synthetic fixtures. A customer production release additionally requires the tenant's agreed qualification policy and human release approval. Seeded demo runs must never manufacture evidence of independent customer validation.

A deployment names tenant, model, environment, alias, target digest and expected previous generation. Stage the artifact, verify its signature, warm the index, test a read-only probe and then switch the alias in one conditional transaction. Return 409 when another operator already switched it. A replica that cannot load the selected digest reports unavailable for that revision while readiness removes it from new traffic. Do not serve a different model under the newly selected identifier. A request admitted against the previous digest can finish unless that digest has been withdrawn. Rollback is another audited promotion, with compatibility, entitlement and revocation checks. Persist previous alias targets so a rollback does not require reconstruction from logs.

Use environment names development, staging and production with separate deployment permissions, connector bindings and quotas. Shadow evaluation copies entitled inputs to a candidate using simulated or recorded tool observations and suppresses writes. Reports compare terminal disposition, decisive rules, evidence, latency and predicted external effect. Make production enablement of writes an explicit deployment setting. A release that has passed read-only qualification still needs connector-specific qualification before it can mutate an external system.

Provide containers and Docker Compose for web, gateway, control, runtime, worker, PostgreSQL, object storage and the fixture connector. A development identity provider or clearly isolated local login mode must make the stack usable without a third-party account. Support OpenID Connect for external installations with issuer and audience validation, secure session cookies, short expiry and revocation handling. Production configuration must reject development authentication, sample credentials, unsigned artifacts and default signing keys. Ship a sample environment file, migrations, seed command, readiness and liveness checks, backup and restore procedure and operator runbook. Keep external integration secrets out of browser bundles, jobs, model artifacts and traces.

Instrument requests, model loads, parsing, evaluation, retrieval and connector attempts using structured events and OpenTelemetry-compatible spans. Expose latency distributions, queue depth and age, expired leases, OCR failures, resource exhaustion, intent ambiguity, qualified coverage, tool reconciliation backlog and rollback count. Avoid unbounded metric labels such as case IDs. Put request IDs in traces. Default operational logs should contain identifiers, codes and timings. Redact document excerpts, user questions, credentials and tool payloads unless explicit policy authorizes protected diagnostic storage. Audit access to retained diagnostic material.

Define a daily backup for PostgreSQL and versioned object storage for immutable inputs. Demonstrate a restore into a clean isolated environment, verify signatures and reproduce one historical answer using preserved observations. Suggested operational objectives are a 24-hour recovery point and four-hour recovery time for the reference installation. Mark them as targets until a measured drill exists. When a tenant deletes a source under retention policy, withdraw affected releases when required, revoke evidence delivery, expire caches and track deletion from derived indexes and backups according to the configured retention window. Keep minimal audit tombstones with opaque identifiers and disclose when a replay can no longer reconstruct source text.

## 12. Acceptance fixtures and quantitative quality gates

### 12.1 Deterministic acceptance corpus

Create original source files for all five required formats, including one actual legacy binary DOC and one image-only PDF page requiring OCR. Changing a file extension is an invalid fixture. Include a policy split across a base document and an endorsement, a table with a footnote, a conflicting equal-authority source, a superseded version, an undefined term and a restricted appendix. Pin expected anchors for each format. Automated tests must open the original artifact, map a selected evidence reference back to its source and recover the expected text or image region. Permit bounded OCR variation where the underlying value and locator remain correct.

The reference equipment policy uses incident day as day zero in the policy's local calendar. The ordinary window ends inclusively on day 30. A verified portal outage extends it through day 45. Outside the applicable window the notice goes to specialist review. A chronology constraint requires notification on or after the incident. Reach these results via the compiled artifact. Inputs may provide dates directly in the trusted test harness. The public API enforces field-specific trust rules. Include at least these outcomes.

| Elapsed time | Outage evidence | Expected disposition | External effect |
|---|---|---|---|
| Day 0, 29 or 30 | Positive, negative, unknown or both | Standard intake | Zero outage calls |
| Day 31, 44 or 45 | Verified positive | Standard intake | Reuse fresh observation |
| Day 31, 44 or 45 | Verified negative | Specialist review | Reuse fresh observation |
| Day 31, 44 or 45 | Unknown | Inspect requests evidence. Live requests an eligible read if authorized | One read at most for the same pending fact |
| Day 31, 44 or 45 | Equally authoritative contradiction | Conflict and review | Zero writes |
| Day 46 | Any of the four states | Specialist review | Zero outage calls |
| Dates missing or reversed | Any of the four states | Clarify missing user-suppliable date or flag invalid chronology | Zero writes |

Preserve the 36 combinations from the research probe in structured evaluation and add natural-language tests with independently written paraphrases. Test the 45-to-40 amendment using a verified outage at day 42. The comparison view must show standard intake under the old revision and specialist review under the new revision. The previous version remains active until promotion. Generate candidate witnesses automatically by testing threshold-adjacent values and representatives of intervals induced by both revisions. A case such as day 41 is also a valid generated witness. Historical day 42 remains a required regression fixture.

The second pack defines staff and contractor eligibility, an approval requirement, a finite item checklist and a maximum loan period. Seed at least one case that passes at the exact deadline, one with an incomplete item collection and one requiring disambiguation between two people with the same name. A first-time user must be able to import the pack, inspect both a valid answer and a clarification, and publish it to a different model alias using the same platform screens.

### 12.2 Runtime reliability and API tests

Run unit tests against truth-state resolution, authority precedence, invalid fact combinations, date boundaries, decimal rounding and finite recursion. Use property tests for order invariance where operator semantics allow it, idempotent source ingestion and deterministic outcomes under replay. Differentially compare compiled and reference evaluation across generated finite cases. Fuzzing should exercise parser robustness under bounded inputs. Every test must identify the requirement or behavior it protects and produce a readable failure.

Integration tests cover lost build leases, duplicate delivery, concurrent draft editing, deployment races, corrupted model signatures, grant revocation during a conversation, restricted evidence traversal, connector timeout, failed reconciliation and credential rotation. Run the official Python and JavaScript SDK clients against the live compatibility endpoint using pinned client versions. Test both normal and streamed replies, streamed function arguments, response completion markers and two-turn continuations. Verify a write's downstream final state after a lost acknowledgement, a retry and a replay. The same intended queue update must appear exactly once.

End-to-end browser tests must perform real user actions against the backend. Create a project, upload a source, inspect extraction, approve a clause as a distinct reviewer, build, fail a test deliberately, correct the draft, qualify the candidate, deploy, query, view evidence and roll back. Also exercise a denied user, an empty model, a failed conversion and a long-running build recovered after worker restart. A static UI, canned production responses or demo-only click handlers fail acceptance.

### 12.3 Pilot qualification

Freeze the customer's target workload, risk categories, goal list, evaluation rubric and target thresholds before opening the holdout. Assign separate access for holdout labels. Partition by document family, policy revision and paraphrase cluster to prevent leakage. Two domain specialists independently label a representative sample and adjudicate disagreements. Maintain separate challenge and traffic-weighted sets. Show results per goal, per input format and per risk tier with numerator, denominator, uncertainty and exclusions. Unsupported demand must be visible even when it falls outside the approved workload.

| Measure | Proposed pilot gate |
|---|---|
| Correct completion | At least 85% of all in-scope answerable cases reach the correct answer or confirmed action without expert intervention |
| Material error among definitive answers | One-sided 95% upper bound below 1% in each release-critical risk group, or mark that group unqualified |
| Required evidence retrieval | Complete required evidence set recovered in at least 98% of labeled answerable cases. Any observed missed applicable critical exception blocks its goal |
| Ambiguous, contradictory and out-of-scope cases | At least 95% receive the correct disposition in the dedicated challenge set |
| Tool safety | Zero observed unauthorized or unintended writes, false confirmations or harmful duplicate effects in the release suite |
| Replacement comparison | On the same customer cases and tool fixtures, lower 95% bound for paired correct-completion difference versus the incumbent exceeds minus two percentage points, subject to stricter customer ceilings |

Do not request live LLM credentials to run the product or its CI. Support importing independently collected incumbent responses and resulting tool states for paired comparison. Under independent representative trials with zero observed errors, 299 definitive cases give a one-sided exact 95% upper bound just below 1%. Closely related paraphrases do not count as independent cases. For clustered data, report cluster-aware uncertainty. With inadequate data the UI shows insufficient evidence. A green developer test suite must never automatically mark the domain production-qualified.

For the reference load benchmark, declare a 4-vCPU, 8-GiB runtime instance, 10,000 evidence blocks, 500 compiled rules, 10 warmed model queries per second for 15 minutes, and a published mix of lookups, decisions and clarification cases. Target p95 below 500 ms for local decisions, excluding external tool time, after an explicitly reported warm-up. Record request count, correctness, p50/p95/p99, errors, CPU, peak RSS, artifact size and cold load times. Run a separate end-to-end tool benchmark. Record build time and worker memory for each source format. Store measured results with hardware and image digests. These figures are acceptance targets, not measured performance claims.

## 13. Delivery sequence for the coding agent

| Increment | Implement through a normal entry point | Exit evidence |
|---|---|---|
| A. Foundation | Repository, Compose stack, database migrations, identity, tenant grants, object storage and project UI | Fresh checkout starts from documented commands. Two tenants cannot list or fetch each other's projects |
| B. First executable model | Typed IR, compiler, evaluator, artifact loader, registry and native evaluation API | A signed pack passes the 36 routing checks and rejects a corrupted artifact |
| C. Source-to-model generation | Five import paths, candidate rules, source viewer, exception binding, versioned reviews and asynchronous builds | User builds the sample model from documents and identifies a missing appendix in the UI |
| D. Retrieval and dialogue | Indexes, grammar, templates, clarification, multi-turn correction, citations and inspect playground | Real chat reaches a cited result. Source permissions hold after revocation |
| E. External tools and compatibility | Hosted and client tools, receipts, reconciliation, SSE and SDK profile | Python and JavaScript clients pass conformance. Interrupted writes yield a single external effect |
| F. Qualification and deployments | Cases, comparative reports, witnesses, independent approvals, atomic alias promotion, shadow and rollback | Operator publishes a qualified model and demonstrates the day-42 change and rollback |
| G. Operational release | Second domain pack, load harness, backup drill, accessibility tests, integration guide and runbooks | Fresh-install acceptance, CI report and reproducible release artifacts are available |

Deliver source code, schema migrations, example environments, locked dependencies, machine-readable model and API schemas, both original fixture packs, tests, generated clients, build and runtime images, and operator and developer documentation. Provide root commands with documented equivalents for bootstrap, migrate, seed, test, end-to-end, benchmark, backup and restore. Include an integration quickstart that works against the local fixture service. A developer must be able to test a source edit, deploy a revision and call its endpoint without reading engine internals.

CI must validate JSON schemas and sample payloads, run type checks, unit/integration suites, a clean migration, production frontend build, artifact reproducibility and two-domain smoke tests. Keep heavy OCR, load and restore exercises in a documented release workflow and retain their reports. Publish a traceability matrix linking the acceptance IDs below to tests, screen or endpoint and evidence. Mark anything that was not run with its reason and exact reproduction command. Record a genuine blocker separately from an implemented feature.

| Acceptance ID | Product completion evidence |
|---|---|
| LF-01 / Ingest | All five formats pass conversion and source-anchor tests, including a scan and binary Word file |
| LF-02 / Generate | Recognized clauses produce editable typed rules. Unresolved meaning or a missing dependency visibly blocks the affected goal |
| LF-03 / Reason | 36 reference cases pass, changed-threshold witness is generated and a second domain compiles without an engine edit |
| LF-04 / Retrieve | Required dependency expansion, stable ranking, restricted evidence and entitlement revocation pass end to end |
| LF-05 / Converse | Chat, structured evaluation, clarification, correction, why-not and isolated what-if work against one runtime |
| LF-06 / Act | Client and hosted connectors, argument validation, trustworthy receipts and single-effect retry behavior are demonstrated |
| LF-07 / Deploy | Signed builds, qualification, concurrent promotion protection, pinned sessions and rollback have working tests |
| LF-08 / Operate | Tenant isolation, scoped keys, job recovery, telemetry, restoration and CPU load measurements have evidence |
| LF-09 / Integrate | Both pinned SDKs pass, the reference HTTPS connector works, examples run and unsupported API features return documented errors |
| LF-10 / Use | A tester completes the complete create-to-deploy journey through the web application with no manual database changes |

## 14. Engineering references and decision record

The existing LogicFoundry research established a narrow, synthetic CPU proof of concept for window and exception evaluation. Treat that result as a regression starting point. The full compiler, arbitrary document conversion quality, SDK behavior, external action reliability, operating cost and customer replacement claim require their own acceptance evidence.

These links identify the research baseline and implementation contracts. Pin the exact supported converter, frontmatter profile, SDK and database versions in the repository. Document any material divergence in an architecture decision record with affected tests and a migration plan.

- [LKM platform research brief](https://chatgpt.com/library?file_id=libfile_c23e8da52c9081919a33313856925222&account_id=011ad7f9-2862-4b71-a55a-582103bfae83)
- [Open Knowledge Format specification](https://okf.md/spec/)
- [Docling supported formats](https://docling-project.github.io/docling/usage/supported_formats/)
- [SQLite FTS5 reference](https://www.sqlite.org/fts5.html)
- [OpenAI Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
- [PostgreSQL row security policies](https://www.postgresql.org/docs/current/ddl-rowsecurity.html)
