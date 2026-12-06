"use client";
import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Check,
  Copy,
  Download,
  KeyRound,
} from "lucide-react";
import { json, root, Row, Space } from "./client";
import { Tip } from "./guide";

/**
 * Ship → Operations → "Use outside LogicFoundry".
 * A step-by-step guide to the `lkm` Python library: download a build, copy the
 * signing key, install, pair a small LLM and serve an OpenAI-compatible API.
 * The complete guide lives in docs/LKM_LIBRARY.md.
 */

const GUIDE_URL =
  "https://github.com/samsgates/logicfoundry/blob/main/docs/LKM_LIBRARY.md";

type LlmChoice = "managed" | "ollama" | "openai" | "none";
type ClientChoice = "curl" | "python" | "js" | "inproc";

const LLM_LABELS: [LlmChoice, string][] = [
  ["managed", "Qwen3 on this server (llama.cpp)"],
  ["ollama", "Ollama"],
  ["openai", "Any OpenAI-compatible LLM"],
  ["none", "LKM only (no LLM)"],
];

const CLIENT_LABELS: [ClientChoice, string][] = [
  ["curl", "cURL"],
  ["python", "Python (OpenAI SDK)"],
  ["js", "JavaScript (OpenAI SDK)"],
  ["inproc", "Python, in-process"],
];

function Snippet({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="copybox">
      <button
        className="outline copybtn"
        onClick={() =>
          navigator.clipboard?.writeText(text).then(() => {
            setCopied(true);
            setTimeout(() => setCopied(false), 1600);
          })
        }
      >
        {copied ? <Check size={13} /> : <Copy size={13} />}
        {copied ? "Copied" : "Copy"}
      </button>
      <pre>{text}</pre>
    </div>
  );
}

function Step({
  n,
  title,
  tip,
  children,
}: {
  n: number;
  title: string;
  tip?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="panel pad libstep">
      <h2>
        <span className="libnum">{n}</span> {title} {tip && <Tip text={tip} />}
      </h2>
      {children}
    </div>
  );
}

export default function LibraryGuide({
  space,
  mid,
}: {
  space: Space;
  mid: string;
}) {
  const [key, setKey] = useState<Row | null>(null),
    [keyErr, setKeyErr] = useState(""),
    [llm, setLlm] = useState<LlmChoice>("managed"),
    [client, setClient] = useState<ClientChoice>("curl"),
    [buildId, setBuildId] = useState("");

  useEffect(() => {
    json(root + "/signing-key")
      .then(setKey)
      .catch((e) => setKeyErr(e.message));
  }, []);

  const builds = [...space.builds].sort((a, b) =>
    a.model === mid && b.model !== mid
      ? -1
      : b.model === mid && a.model !== mid
        ? 1
        : 0,
  );
  const build = builds.find((b) => b.id === buildId) || builds[0];
  const name = build?.model || mid || "my-model";
  const pub = key?.public_key || "<PUBLIC_KEY>";

  const serve: Record<LlmChoice, string> = {
    managed: `# Downloads llama.cpp + Qwen3-1.7B (about 1.1 GB) into ~/.cache/lkm on first run,
# then serves the model with Qwen3 phrasing answers from verified evidence.
lkm serve ${name}.lkm --host 0.0.0.0 --port 8095 \\
  --api-key "$LKM_SERVER_KEY" \\
  --llm managed --llm-model Qwen3-1.7B`,
    ollama: `ollama pull qwen3:1.7b

lkm serve ${name}.lkm --host 0.0.0.0 --port 8095 \\
  --api-key "$LKM_SERVER_KEY" \\
  --llm ollama --llm-model qwen3:1.7b --llm-url http://127.0.0.1:11434`,
    openai: `# vLLM, LM Studio, SGLang, TGI or a hosted API. Any model works.
export LKM_LLM_API_KEY=<key-if-needed>
lkm serve ${name}.lkm --host 0.0.0.0 --port 8095 \\
  --api-key "$LKM_SERVER_KEY" \\
  --llm openai --llm-url http://vllm-host:8000/v1 --llm-model Qwen/Qwen3-1.7B`,
    none: `# Deterministic answers only: no LLM, a few milliseconds per answer on CPU.
lkm serve ${name}.lkm --host 0.0.0.0 --port 8095 \\
  --api-key "$LKM_SERVER_KEY" --llm none`,
  };

  const clients: Record<ClientChoice, string> = {
    curl: `curl -s http://YOUR-SERVER:8095/v1/chat/completions \\
  -H "Authorization: Bearer $LKM_SERVER_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${name}","messages":[{"role":"user","content":"Ask a domain question"}]}'

# Typed decision without language understanding
curl -s http://YOUR-SERVER:8095/lkm/v1/evaluate \\
  -H "Authorization: Bearer $LKM_SERVER_KEY" -H "Content-Type: application/json" \\
  -d '{"model":"${name}","goal":"<goal>","facts":{}}'`,
    python: `from openai import OpenAI

client = OpenAI(base_url="http://YOUR-SERVER:8095/v1", api_key="<LKM_SERVER_KEY>")
r = client.chat.completions.create(
    model="${name}",
    messages=[{"role": "user", "content": "Ask a domain question"}],
    extra_body={"thinking": "auto"},          # auto | fast | deep | off
)
print(r.choices[0].message.content)
print(r.model_extra["lkm"])                   # status, citations, LLM + Fidelity Gate details`,
    js: `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://YOUR-SERVER:8095/v1",
  apiKey: process.env.LKM_SERVER_KEY,
});
const r = await client.chat.completions.create({
  model: "${name}",
  messages: [{ role: "user", content: "Ask a domain question" }],
});
console.log(r.choices[0].message.content);`,
    inproc: `import lkm

model = lkm.load("${name}.lkm", public_key="${pub}")
print(model.info()["goals"])
print(model.evaluate("<goal>", {}))                 # typed decision
print(model.ask("Ask a domain question").text)      # deterministic answer

llm = lkm.LLM.ollama("qwen3:1.7b")                  # or lkm.LlamaCppServer().start()
print(model.ask("Ask a domain question", llm=llm).text)

app = lkm.create_app(model, llm=llm)                # FastAPI app for uvicorn/gunicorn`,
  };

  return (
    <>
      <div className="panel pad">
        <div className="row between">
          <div>
            <h2 style={{ margin: 0 }}>Run your model on your own servers</h2>
            <p className="muted" style={{ margin: "6px 0 0" }}>
              The <code>lkm</code> Python library loads an exported{" "}
              <code>.lkm</code> file on any machine, pairs it with a small
              language model such as Qwen3, and serves an OpenAI-compatible API.
              It runs the same engine and input rules as this workspace.
            </p>
          </div>
          <a
            className="outline"
            href={GUIDE_URL}
            target="_blank"
            rel="noreferrer"
          >
            <BookOpen size={15} /> Complete guide
          </a>
        </div>
      </div>

      <Step
        n={1}
        title="Download the model file"
        tip="A .lkm file is one signed archive: rules, knowledge, search index, CPU classifiers and answer composer."
      >
        {builds.length ? (
          <div className="liblist">
            <label>
              Build
              <select
                value={build?.id || ""}
                onChange={(e) => setBuildId(e.target.value)}
              >
                {builds.map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.model} · {String(b.digest || "").slice(0, 12)} ·{" "}
                    {b.status}
                  </option>
                ))}
              </select>
            </label>
            {build && (
              <a
                className="primary"
                href={root + "/builds/" + build.id + "/export"}
                download={`${build.model}.lkm`}
              >
                <Download size={15} /> Download {build.model}.lkm
              </a>
            )}
          </div>
        ) : (
          <p className="muted">
            No builds yet. Build a model in Model Builder → Build & test first.
          </p>
        )}
      </Step>

      <Step
        n={2}
        title="Copy the signing key"
        tip="lkm checks the file's Ed25519 signature with this public key before loading it. The key is public; never copy the private signing key to a serving host."
      >
        {key ? (
          <>
            <p className="muted libkey">
              <KeyRound size={14} /> Ed25519 · key id <b>{key.key_id}</b> · set
              it as <code>LKM_PUBLIC_KEY</code> or pass{" "}
              <code>--public-key</code>
            </p>
            <Snippet text={`export LKM_PUBLIC_KEY=${pub}`} />
            {key.development_key && (
              <div className="warnbox">
                <b>
                  <AlertTriangle size={13} /> Development signing key
                </b>
                <small>
                  This workspace signs with a per-installation development key.
                  Files verify only with this key. Set LF_SIGNING_KEY and
                  LF_PUBLIC_KEY in production so every export verifies with one
                  stable key.
                </small>
              </div>
            )}
          </>
        ) : (
          <p className="muted">
            {keyErr
              ? `Could not read the key (${keyErr}). Ask an administrator for LF_PUBLIC_KEY.`
              : "Loading…"}
          </p>
        )}
      </Step>

      <Step
        n={3}
        title="Install the library and check the file"
        tip="Python 3.10+. The [serve] extra adds the HTTP server. No database, GPU or Docker needed."
      >
        <Snippet
          text={`pip install "logicfoundry-lkm[serve] @ git+https://github.com/samsgates/logicfoundry"

lkm verify ${name}.lkm      # signature, hashes and the packed test cases
lkm info ${name}.lkm        # goals and fields
lkm ask ${name}.lkm "Ask a domain question"`}
        />
        <small className="muted">
          No access to the repository from the server? Build a wheel once with{" "}
          <code>python -m build --wheel</code> and copy it over.
        </small>
      </Step>

      <Step
        n={4}
        title="Serve it with a small LLM"
        tip="The LLM only helps with wording and understanding. Every number, date and ID it writes must match the cited evidence (Fidelity Gate), and rule decisions are never reworded. If the LLM is down, answers fall back to the deterministic LKM."
      >
        <div className="tabs">
          {LLM_LABELS.map(([k, label]) => (
            <button
              key={k}
              className={llm === k ? "sel" : ""}
              onClick={() => setLlm(k)}
            >
              {label}
            </button>
          ))}
        </div>
        <Snippet text={serve[llm]} />
        <small className="muted">
          Endpoints: <code>/v1/chat/completions</code> (streaming),{" "}
          <code>/v1/models</code>, <code>/lkm/v1/evaluate</code>,{" "}
          <code>/lkm/v1/retrieve</code>, <code>/health/ready</code>. Serve
          several files at once with <code>lkm serve a.lkm b.lkm</code>.
        </small>
      </Step>

      <Step
        n={5}
        title="Call it like any LLM API"
        tip="Any tool that accepts an OpenAI base URL works: SDKs, LangChain, Open WebUI, n8n, Dify."
      >
        <div className="tabs">
          {CLIENT_LABELS.map(([k, label]) => (
            <button
              key={k}
              className={client === k ? "sel" : ""}
              onClick={() => setClient(k)}
            >
              {label}
            </button>
          ))}
        </div>
        <Snippet text={clients[client]} />
      </Step>

      <Step n={6} title="Before you go live">
        <ul className="libchecklist">
          <li>
            Keep signature checks on: set LKM_PUBLIC_KEY, never use --no-verify.
          </li>
          <li>
            Run <code>lkm verify</code> in your deployment pipeline. It fails
            when a packed test case no longer passes.
          </li>
          <li>
            Require a server key (--api-key) and put TLS in front of the server.
          </li>
          <li>
            Run one LLM per host and point every worker at it (Ollama or an
            existing llama-server) when you scale out.
          </li>
          <li>
            Every response carries <code>X-LKM-Model-Digest</code>, so you can
            confirm which build is live.
          </li>
        </ul>
      </Step>
    </>
  );
}
