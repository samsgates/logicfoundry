# Acceptance record

This distribution includes working platform source, compiled-fixture generators, public test fixtures and the PRD. The matrix below maps product behavior to executable checks. The tests use synthetic customer data. Production performance and replacement claims require independent tenant qualification.

| PRD target | Executed check | Evidence |
|---|---|---|
| LF-01 ingest | Read PDF, image-only PDF with Tesseract, binary Word through LibreOffice, DOCX table structure, Markdown and TXT | core-tests.txt, fixtures/ |
| LF-02 generate | Convert a new source, apply candidate rules, classify passages, approve the revision and build the package | browser-e2e.txt, tests/integration.py |
| LF-03 reason | All 36 routing combinations, separate day-42 case, second-domain decisions, recursive graph closure, unknown inputs, currency mismatches, overlap detection and proof budgets | core-tests.txt |
| LF-04 retrieve | Restrict search before ranking, revoke evidence access and verify that a previously readable trace becomes unavailable | core-tests.txt, infrastructure.txt |
| LF-05 converse | Query hosted chat and native evaluation, request signed evidence, continue a tool call and inspect a proof in the browser | browser-e2e.txt |
| LF-06 act | Authoritative read, streamed function call assembly, client result verification, write retry, lost acknowledgement and downstream state reconciliation | infrastructure.txt |
| LF-07 release | Compile a changed source, review a day-42 witness, verify staging is unchanged, promote and roll back. Concurrent stale alias update returns a conflict | browser-e2e.txt, tests/amendment_journey.py |
| LF-08 operate | Clean dependency install, actual PostgreSQL with forced row policies, S3 protocol using Moto, backup to a fresh location, signature and decision replay | clean-install-tests.txt, infrastructure.txt, restore.txt |
| LF-09 integrate | Official Python and JavaScript SDKs, text and tool streaming, two-turn request, JSON evidence, OpenAPI generation, TypeScript build | apps/web/app/api.generated.ts, browser-e2e.txt, frontend-build.txt |
| LF-10 use | Browser creates a new model, uploads a document, deliberately fails an example, corrects it, switches identities, qualifies, deploys, queries and rolls back. Dark/light rendering and inspector checked in Chromium | tests/browser_journey.py, browser-e2e.txt, theme-dark.png, theme-light.png |

## Reproduction

Run make test, then make e2e with Chromium and Python Playwright available. Set CHROMIUM_PATH if your browser binary lives outside /usr/bin/chromium. Test scripts use temporary storage and nonprivileged loopback services. For the optional infrastructure test, install pgserver and moto[server] into a separate test environment along with the application dependencies, then run python tests/infrastructure.py. This harness creates a real temporary PostgreSQL instance and uses the restricted application role for the service calls. Moto is an S3-compatible test server. The Compose stack uses MinIO.

The load harness uses a 10,000-block, 500-rule synthetic corpus and real HTTP requests. The 15-minute result measures the implementation during development. A separate shorter smoke run measures the final service configuration after instrumentation and admission limits were added. Hardware allocation is recorded in each JSON result. These measurements are not a certification on a dedicated 4-vCPU / 8-GiB customer instance.

## Qualification boundaries

- Docker Compose and Dockerfiles are supplied. Docker was unavailable in the build environment. Service-level PostgreSQL, S3-protocol, SDK and browser tests were run separately. The supplied CI workflow includes an actual Compose build and startup smoke test.
- Customer identity-provider interoperability, firewall settings, production credentials, backup retention, recovery objectives and external connector behavior require verification on the deployment infrastructure.
- The source recognizers cover defined clause families. Ambiguous and unsupported domain prose enters human review. Static overlap analysis is bounded and supplemented by runtime conflict checks and independently authored cases.
- Version 1 uses a consolidated tenant-scoped SQL catalog with optimistic revisions and object-typed JSON records. It uses generated API contracts and a structured JSON editor for advanced domain rules. An author must reconcile retained source revisions when a policy is superseded.
- The worker accepts a private suite and computes pilot gates from independent case judgments. Synthetic examples do not establish customer accuracy, completion, non-inferiority or production eligibility. The release dossier and authentic independent labels must be supplied by the customer.


## Final runtime smoke measurement

The final 60-second HTTP run completed 600 of 600 requests correctly with 0 errors. Median latency was 8.512 ms, p95 was 43.79 ms and p99 was 109.842 ms. See final-load-smoke.json for corpus, mix, timing scope and host details.
