# Evaluating policy answers against RAG

LogicFoundry is for teams that must apply a written policy to a case and explain the result to someone else. Retrieval answers questions about the wording. A reviewed rule can also calculate a deadline, apply an exception, identify a decisive missing observation and record the evidence behind the result. That extra capability requires an author to encode or review the rules and supply independent tests.

## A decision that changes with one fact

The equipment-intake policy allows 30 calendar days for standard intake and extends the window to 45 days for a verified portal outage. A notice arriving on day 38 needs a verified outage observation. Both assistants can read the same clauses. A RAG assistant asks its language model to interpret them for this case. LogicFoundry evaluates the possible values of the observation and records the rules and sources for each conditional result. It can use a trusted connector to resolve the observation in live mode. A definitive answer on day 30 or 46 requires no outage lookup.

Changing the extension to 40 days creates a regression case. The same notice on day 42 with a confirmed outage changes from standard intake to specialist. Compare builds to see which cases change before moving the deployment alias.

## What the comparison measures

The fixture contains 20 public synthetic questions across equipment intake, an amended intake policy, and equipment lending. It covers inclusive boundaries, exceptions, missing and conflicting facts, an amendment, eligibility, reference lookups and general policy explanations. Several cases share the same rule family. This is a repeatable smoke benchmark. Customer accuracy, long-document retrieval, authoring cost, and domain transfer require separate measurement.

- The hybrid arm calls the hosted chat handler with automatic thinking, a fresh conversation, and JSON output. Each synthetic case gets an isolated database record. Connector execution is disabled for both arms so missing verified facts stay missing.
- The baseline receives the same question and authoritative facts, the output contract, an unrelated worked example, and source passages ordered by the product retriever. The remaining passages from the short policy are appended, giving the generator access to all the evidence. A JSON grammar constrains the response. The baseline can answer, ask for clarification, report conflict, request evidence, or abstain.
- Each typed case requires the expected status, field value and type. The two prose examples use required terms. Those checks can miss errors of meaning. Citation scoring checks coverage of the labeled source IDs and rejects unknown IDs. A wrong definitive answer is an incorrect response that claimed to have answered. Runtime and malformed-response errors count in the denominator.
- Timing covers a local, single-client, warm-server run. The hybrid timer includes the proof read. Baseline timing starts after passage retrieval. These figures describe this harness. They do not include the cost to compile a policy, model startup, or production concurrency.

## Observed results

Both runs used CPU llama.cpp build 13024, four inference threads, a 4,096-token context, Q4_K_M GGUF models, and a zero reasoning budget. LogicFoundry used Qwen3.5-0.8B in auto mode. The same 20 labeled cases were used for both comparisons. The two LogicFoundry runs agreed on every scored outcome.

| System | Correct status and answer | Incorrect definitive answers | Required source IDs covered | Median measured time |
|---|---:|---:|---:|---:|
| LogicFoundry + Qwen3.5-0.8B | 20/20 | 0 | 20/20 | 18.9 ms and 17.4 ms |
| RAG + Qwen3.5-0.8B | 11/20 | 8 | 16/20 | 923.0 ms |
| RAG + Qwen3.5-4B | 9/20 | 3 | 10/20 | 3,246.7 ms |

The small RAG model got both direct reference lookups right. On day 38 with a missing outage record it chose standard intake. LogicFoundry requested the record and exposed both possible routes. On the two amendment cases, each RAG baseline returned the same route before and after the policy change. LogicFoundry changed the outcome for the same day-42 facts. The larger generator issued fewer wrong definitive answers and requested evidence on several answerable cases.

The hybrid system used the small model for one query expansion per run and used zero synthesis calls. Most of this fixture exercises authored rules. The numbers measure the end-to-end benefit of having those rules on this workload. They do not measure a general improvement in Qwen, end-to-end document induction, or a replacement rate for another application's RAG deployment. Independent customer evaluation should measure time spent authoring, coverage of unseen wording, wrong definitive answers, abstentions on answerable cases, and time to update a policy.

[20-case fixture](../fixtures/paired-policy-cases.json) · [0.8B comparison with all responses](../verification/paired-policy-qwen-08b.json) · [4B comparison with all responses](../verification/paired-policy-qwen-4b.json)

## Reproduce the run

Set up the Python environment and the local thinking server as described in the repository README. Run the comparison from the repository root. The script uses a temporary SQLite database and synthetic cases.

```sh
.venv/bin/python -m scripts.compare_policy_answers --out paired-results.json
```

To compare against a larger local generator, start a second llama-server and pass its base URL and model alias.

```sh
.venv/bin/python -m scripts.compare_policy_answers \
  --rag-url http://127.0.0.1:8093 --rag-model Qwen3.5-4B --out paired-results-4b.json
```

The report includes each arm’s response, measured latency, verdict, source checks and the test-set digest. Use independently labeled cases for customer evaluations. Keep the outcome labels and historical decisions out of the retrieval corpus. Include ordinary document questions as well as cases where the correct disposition is to request evidence.
