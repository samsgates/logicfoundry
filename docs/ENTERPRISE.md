# Enterprise domains: dataset to LKM, without fine-tuning

LogicFoundry's premise is that a small language model (Qwen 0.8B on CPU) plus a compiled Logical Knowledge Model can do the job a domain fine-tuned LLM is usually trained for. The LKM holds the domain knowledge, cited and versioned. The small model only helps understand the question and phrase the answer, and the Fidelity Gate rejects any generated number or citation that the evidence does not support.

This page covers the three pieces that make that work for regulated and high-volume industries.

## 1. Upload the dataset you would have fine-tuned on

Upload a `.jsonl`, `.ndjson`, `.json`, `.csv` or `.tsv` file to a model's sources, exactly like a document. Nothing is trained. The file compiles into knowledge sections in seconds.

| Record shape | Example keys | Becomes |
|---|---|---|
| Question and answer | `question`/`answer`, `query`/`response`, `q`/`a` | FAQ section |
| Instruction tuning (Alpaca) | `instruction`, optional `input`, `output` | FAQ section, input appended to the question |
| Prompt and completion | `prompt`/`completion` | FAQ section |
| OpenAI chat fine-tuning | `messages: [{role, content}]` | One FAQ section per user/assistant turn; the system prompt is ignored |
| ShareGPT | `conversations: [{from, value}]` | Same as chat |
| Table rows without Q/A columns | product catalogue, tariff plan, fee schedule, formulary | Fact section titled by its `name`/`title`/`plan`/`sku` column, with generated attribute questions |

Optional `category`, `topic`, `intent` or `label` columns become section tags.

What the compiler does with the records:

- **Merges paraphrases.** Questions that share the same answer become one section, and every phrasing becomes doc2query training data for retrieval. This is where a dataset's value goes, instead of into model weights.
- **Removes duplicates** and counts them.
- **Flags conflicts.** The same question with two different answers is reported as a review warning on compile. The compiler never picks one silently.
- **Keeps provenance.** Every section records the dataset rows it came from (`locator.rows`), so a cited answer can be traced to the training record.
- **Extracts executable rules.** Answers phrased as decision rules ("For dispatch, if priority is above 3, return expedited.") become typed rules. Other answers stay retrieval passages, so thousands of FAQs don't swamp intent routing.
- **Holds out a validation slice.** About one in four multi-phrasing sections keeps its last paraphrase out of the index (up to 200). The build scorecard reports `unseen_top1_accuracy` and `unseen_recall_at_5` on those questions, the equivalent of a fine-tuning run's validation accuracy. Set `LF_DATASET_HOLDOUT=0` to index everything.

Size limits are `LF_MAX_DATASET_MB` (default 200) and `LF_MAX_DOCUMENT_MB` (default 50). Datasets above 2,000 sections are not rendered as one editable OKF document; fix the data and upload again instead.

Benchmark the path on your hardware with `LF_DATA=$(mktemp -d) python -m scripts.dataset_benchmark --pairs 20000`.

### Import instead of upload

On the Knowledge screen, **Import a dataset** pulls a dataset straight from Hugging Face (`owner/name` or its URL) or from any HTTPS link to a `.jsonl`, `.json`, `.csv` or `.tsv` file. **Look up** lists the dataset's files and its viewer splits. Pick a file, or pick a split and a row limit, which is fetched through the Hugging Face dataset viewer 100 rows at a time.

The download runs in the background worker and becomes an ordinary source that records its origin. The worker only follows `https://` links, refuses private, loopback and cloud-metadata addresses (checked again on every redirect) and enforces `LF_MAX_DATASET_MB`. Set `LF_DATASET_HOSTS` to restrict imports to an allow-list of hosts. `HF_TOKEN` is used for gated or private datasets and is only ever sent to huggingface.co.

API: `GET /lkm/v1/imports/huggingface?dataset=owner/name`, then `POST /lkm/v1/models/{id}/imports` with `{"provider": "huggingface", "dataset": "...", "file": "..."}` or `{"provider": "huggingface", "dataset": "...", "config": "...", "split": "...", "max_rows": 20000}` or `{"provider": "url", "url": "https://..."}`. It returns an `import` job whose result names the new source and its conversion job.

### Structure first, then a deterministic conversion

Before converting, Python profiles the first 500 records: each column's type, fill rate, length, uniqueness and how often it ends in a question mark. From that it picks a **column mapping**:

- the question column or columns, the answer, optional context and category (`qa`);
- or the column holding conversation turns (`chat`);
- or, for catalogues and price lists, the column that names each row (`table`).

Known column names give 95% confidence. Unfamiliar names ("Ticket subject", "Agent reply") are mapped from the statistics with lower confidence. When confidence is below 70% and `DEEPSEEK_API_KEY` is set, DeepSeek is asked to choose the column roles. It sees the column profile and three truncated sample rows. Its answer must name real columns or it is discarded. **It never writes, summarises or rephrases knowledge**: the conversion itself always copies the data verbatim in Python.

The source panel shows the profile and mapping. A person can change the roles and click **Apply mapping and convert**, ask DeepSeek for a suggestion to review, or reset to automatic detection. API: `GET`/`PUT /lkm/v1/sources/{id}/structure` and `POST /lkm/v1/sources/{id}/structure/suggest`.

### Edit an existing model's knowledge

- **Remove** a source (`DELETE /lkm/v1/sources/{id}`): its sections, and every rule, goal, issue and example that cites them, leave the draft. The approval is cleared. The source record is kept for audit, and deployed builds keep working until you rebuild and deploy.
- **Replace** a file by uploading a new version with the same name. Once the new version is ready, recompiling drops the old version's sections (`sources_replaced` in the compile report).
- **Recompile and build** on the Knowledge screen compiles every current source, builds, and publishes the result to the model's preview alias in one step.

## 2. Pick a domain profile

Each model has a `domain`: `general`, `medical`, `banking`, `ecommerce`, `insurance` or `telecom`. Set it when creating the model (`POST /lkm/v1/quick-models` with `"domain": "banking"`) or later (`PATCH /lkm/v1/models/{id}/settings`). `GET /lkm/v1/domains` lists the profiles and what each one does.

The profile is stored in the draft, so it is part of the reviewed and signed snapshot. Changing it clears the approval. Exported `.lkm` files carry it, and the standalone server applies it too.

| Behaviour | What it does |
|---|---|
| Terminology | Maps customer phrasing to canonical terms (APR, EOB, RMA, MNP, Rx…). Matching is whole-word. The model's own aliases win over the profile's. |
| Redaction | Before text reaches the small language model, and before a proof is stored, removes card numbers (Luhn-checked), IBANs, SSNs, e-mails, phone numbers, account, member and policy numbers, and per domain MRNs, dates of birth and IMEIs. Evidence passages are stored verbatim. |
| Escalation | Emergencies (medical), fraud and lost or stolen cards (banking), legal threats and formal complaints (insurance), account takeover (e-commerce) and emergency-calling faults (telecom) get a fixed hand-off message. No retrieval or language model runs for them. All profiles hand off crisis and self-harm messages. |
| Stricter abstention | Medical adds 0.08 and banking and insurance add 0.05 to the answerability threshold, so the assistant says it doesn't know more often rather than guess. |
| Disclaimer | Medical, banking and insurance append a disclaimer to answered replies. |

The escalation messages and disclaimers live in `logicfoundry/domains.py`. Review them with your compliance team before going live; they are starting points, not legal text.

## 3. Scale

Earlier builds re-read every source record once per knowledge block on each request, scanned every block for each TF-IDF query and trained the reranker against the whole corpus. A 300-section model answered in about 2.6 seconds, and 20,000 sections took over six minutes to train the reranker. Now:

- Source visibility is checked once per source, not once per block.
- TF-IDF search uses an inverted index built once per loaded model and kept out of the artifact. Lists for very common features keep their 2,048 strongest postings; smaller models score exactly as before.
- Retrieval skips the per-query SQL id filter when every block is visible and uses indexed tag and identifier lookups.
- The reranker (ten weights) trains on a deterministic sample of at most 600 sections.

The artifact still stores TF-IDF vectors as JSON, so it grows by roughly 5 MB per 1,000 sections. For very large corpora, split the knowledge into several models by product line or department.
