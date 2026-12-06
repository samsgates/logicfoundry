# Integration guide

The machine-readable API contracts are in schemas/control.openapi.json, schemas/runtime.openapi.json and schemas/all.openapi.json. Model input types are in schemas/model.schema.json. Refresh generated contracts with `python -m scripts.specs` and then run `npx openapi-typescript ../../schemas/all.openapi.json -o app/api.generated.ts` from apps/web. The browser's evaluation and retrieval client imports the generated wire types.

## Query modes and status

Specify the model alias, goal and optionally case_id on POST /lkm/v1/evaluate. Inspect uses existing observations and returns missing obligations. Live enables registered reads. Simulate accepts hypothetical overlays without changing stored case facts or downstream systems. Request why_not with the candidate output object to inspect competing rule conditions. A valid query can return a clarification, an unresolved conflict or a limit status with HTTP 200. API authentication, object access and deployment races use HTTP errors.

Every timed policy should specify its effective_date_field on the goal. Case observations accept valid_from, exclusive valid_to, recorded_at (server assigned) and authority. As-of queries filter observations at the requested time. known_at additionally limits what was recorded when reconstructing historical knowledge. Store new observations through the operator endpoint with expected_revision. A competing equal-authority value creates the explicit conflicting state. Immutable base case facts belong to the initial case snapshot.

Use POST /lkm/v1/retrieve with model, query, optional as_of and limit for source search. Results include text, block identifier, ranking score and an original locator. Source permissions are checked before top-k selection. A policy decision additionally checks the rule family's required evidence. The chat trace header links to /lkm/v1/proofs/{trace_id}. /lkm/v1/evidence/{id}?model={alias} resolves a source within a deployed model. Proof and evidence endpoints recheck permissions at read time.

## Conditional decisions and structured replies

An unresolved decision may include `conditional_outcomes`. Each entry contains a `field`, a possible `value`, the resulting `output`, and its supporting `rules` and `citations`. The top-level output remains null. The evaluator emits an entry only when the outcome holds across every admissible completion for that value. A large or unbounded value space, another decisive unknown, or an incomplete rule match can leave some or all options absent.

For the equipment-intake fixture, 38 elapsed days and an unknown verified outage yield `needs_evidence`. A true observation supports the standard route and a false observation supports the specialist route. Neither option authorizes a write. Historical lookups respect inclusive start dates and exclusive end dates for evidence.

For a typed decision, `response_format.type=json_schema` projects the computed result into the caller's schema. Absent optional fields are omitted. An unknown required value can be represented by null when the schema permits it. A schema that requires an unsupported value produces a client error. Clients can use `json_object` to receive the standard status, output, missing facts, citations and conditional outcomes.

## Chat and tools

The supported Chat Completions profile covers text messages, n=1, auto/none tool choice, one function call per response and SSE streaming. Supply strictly matching registered function names and argument schemas. Unsupported options fail explicitly. Text instructions may request concise output, English or citations. Put domain behavior in the reviewed model. The session header X-LKM-Conversation-ID pins the revision and confirmed local state. An invocation ID pins a client-owned tool continuation even if its caller omits the session header.

A client offering get_portal_outage supplies this parameters object:

```json
{"type":"object","properties":{"case_id":{"type":"string"}},"required":["case_id"],"additionalProperties":false}
```

Send “Does C-1042 go to standard intake?” and retain the returned assistant message, including its tool_calls array. Execute the tool with its validated JSON arguments. Append a role=tool message with the matching tool_call_id and JSON-string content. A client assertion cannot satisfy verified_outage. The reference installation accepts a receipt from the trusted connector ledger with matching principal, case, arguments and validity. For service-managed authoritative reads simply omit client tools and allow local execution. The integration suite demonstrates both paths. Reusing a continuation with a different payload gives a conflict. The streaming tests reconstruct function arguments from delta fragments before parsing.

For direct external actions POST /lkm/v1/actions with the following body and an Idempotency-Key header. An operator must enable writes for the alias through /lkm/v1/deployments/{alias}/writes. The API checks the current route, case access, effect permission, capability schema and target revision. The fixture's initial downstream revision is zero.

```json
{"model":"equipment-intake:staging","name":"route_case","mode":"live","arguments":{"case_id":"C-1000","queue":"standard","expected_revision":0}}
```

Chat accepts explicit write intent as `execute route_case {"case_id":"C-1000","queue":"standard","expected_revision":0}`. A binding in the client's tools array requests client execution. Otherwise hosted execution requires the same idempotency header as the native endpoint. On a lost acknowledgement inspect the pending receipt. POST /lkm/v1/receipts/{id}/reconcile performs a read-only check of the reference downstream system. Generic endpoints without a reconciliation contract require operator confirmation. Replaying an already confirmed operation with identical intent reuses the receipt. Changing the arguments under the same key is a conflict.

## Examples of errors and control flows

A request with tool_choice=none can return a question or an evidence request. It can never authorize the missing lookup. A stale ETag when patching a draft returns 409. In an SDK continuation a changed case revision, withdrawn model, expired call or mismatched receipt cannot authorize an action. A 503 emitted by upstream during a write can leave the effect uncertain. The client receives an action_pending outcome and must avoid making a new business operation with a fresh key.

The detailed build lifecycle is upload → conversion job → apply candidates → edit draft with If-Match → approve exact revision → submit build → poll job → run evaluation → promote using expected_generation. Creating a build with an Idempotency-Key deduplicates retries of that snapshot. Deployments use optimistic alias generation. After a timeout fetch deployment history before attempting another promotion. A production sign-off requires an independently owned private evaluation, risk-sliced judgments, paired baseline results and explicit reviewer attestation.

## Datasets and domain profiles

POST /lkm/v1/models/{id}/sources also accepts .jsonl, .ndjson, .json, .csv and .tsv training datasets (up to LF_MAX_DATASET_MB, default 200). The source's verification.dataset object reports records, sections, merged paraphrases, duplicates, conflicts and held-out questions. Builds report unseen_top1_accuracy and unseen_recall_at_5 in the scorecard. GET /lkm/v1/domains lists the domain profiles. Set one with "domain" on POST /lkm/v1/quick-models or PATCH /lkm/v1/models/{id}/settings; an unknown value returns 422. An escalated chat turn returns status answered with goal escalation and output.escalation naming the trigger. See [ENTERPRISE.md](ENTERPRISE.md).

Import a dataset with POST /lkm/v1/models/{id}/imports (provider huggingface with dataset and an optional file, or config, split and max_rows; or provider url with an https url). The import job's result names the new source and its conversion job. GET /lkm/v1/imports/huggingface?dataset= lists a dataset's files and splits. GET and PUT /lkm/v1/sources/{id}/structure read and set a dataset's column mapping; PUT queues a new conversion. POST /lkm/v1/sources/{id}/structure/suggest asks DeepSeek for a mapping without saving it. DELETE /lkm/v1/sources/{id} removes a source and everything compiled from it from the draft.
