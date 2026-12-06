"use client";
import { useEffect, useRef, useState } from "react";
import { CircleHelp, Info, X } from "lucide-react";

type Guide = {
  summary: string;
  steps: string[];
  tips?: string[];
};

/**
 * One quick guide per screen. Keep each guide short: what the screen is for,
 * the few steps a user takes there, and where the next step lives.
 */
export const GUIDES: Record<string, Guide> = {
  Playground: {
    summary:
      "Chat with a deployed model. Answers come from the model's rules and source evidence (LKM), optionally phrased by the small language model (SLM).",
    steps: [
      "Pick a deployed model in the bar above the chat.",
      "Ask a question, or click one of the suggested prompts.",
      "Click “View evidence” under an answer to open the Inspector with the cited passages and the evaluated rules.",
      "Use the thumbs to save a good answer as a test case or flag a bad one for review.",
    ],
    tips: [
      "Think mode: Auto lets the system decide, Deep runs the full SLM reasoning pass, LKM only skips the SLM.",
      "Switch Text to JSON to get structured output, the same as an LLM's response_format.",
      "Start a fresh conversation with “New chat” in the sidebar.",
    ],
  },
  "Model Builder": {
    summary:
      "The guided path from documents to a working model. Each step shows a check mark when it's done.",
    steps: [
      "Create: name the model, pick its industry (medical, banking, insurance…) and Simple or Governed mode.",
      "Knowledge: add documents or a training dataset on the Knowledge screen. No fine-tuning needed.",
      "Compile: turn the documents into concepts, rules and synthetic questions.",
      "Build & test: train the CPU model, read its quality score, then test it in the Playground.",
      "Export: download the portable .lkm file or copy the API snippet. To run it on your own servers, see Ship → Operations → Use outside LogicFoundry.",
    ],
    tips: [
      "Switch between existing models with the model picker at the top of the screen.",
      "The industry profile adds domain terminology, redacts personal data, escalates emergencies or fraud and appends the required disclaimer. Change it under Create → Continue an existing model.",
      "Unseen-question scores test the build on dataset questions held out from compilation.",
      "Governed models need an approved revision in Rules & review before they can be built.",
    ],
  },
  Knowledge: {
    summary:
      "The single place to add, import, correct and remove what your model learns from.",
    steps: [
      "Drop documents (PDF, DOC, DOCX, Markdown, TXT) or training datasets (JSONL, CSV, TSV, JSON) on the upload area.",
      "Or import a dataset from Hugging Face (dataset id or URL) or any HTTPS link to a dataset file.",
      "Click a source to see its evidence blocks. For datasets, check the detected structure: which column is the question, the answer and the category. Correct it and apply.",
      "Remove a source you no longer want, or upload a newer version of a file to replace the old one.",
      "Click “Recompile and build” to publish the updated model to its preview alias.",
    ],
    tips: [
      "Structure detection is done in Python. DeepSeek, when configured, only suggests column roles and never writes knowledge.",
      "Datasets show how many records became sections, how many paraphrases were merged, and any questions with conflicting answers.",
      "Removing a source does not change deployed builds until you rebuild and deploy.",
      "“% anchored” is how much of the OKF text is quoted verbatim from the original document. Higher is safer.",
    ],
  },
  "Rules & review": {
    summary:
      "Check what the model will decide and sign off on it. Follow the four steps across the top of the screen.",
    steps: [
      "Check the rules: each goal lists its rules in plain language (If … then …) with the source passages they cite.",
      "Classify passages: mark each source passage “Use for answers”, “Example only”, “Reference” or “Exclude”, then save. Authors do this.",
      "Approve: a reviewer who did not make the revision approves it once every check on the list is green.",
      "Build: open Model Builder › Build & test to build the approved revision.",
    ],
    tips: [
      "Simple-mode models approve every passage automatically when you build, so this screen is optional for them.",
      "With demo identities, switch between author and reviewer in the profile menu at the bottom of the sidebar.",
      "Any edit creates a new revision that needs approval again.",
      "Power users can edit the full definition as JSON under “Advanced”.",
    ],
  },
  Evaluations: {
    summary:
      "Prove a build answers correctly before you deploy it. Only qualified builds (every test case passes) can be deployed.",
    steps: [
      "Choose a build. The newest is selected. “What changed since this build?” lists cases the current draft answers differently.",
      "Prepare test cases: each case is a goal, its inputs, and the answer you expect. Add, edit or remove cases with the form.",
      "Run the evaluation and read the results table. Failed rows show what the model answered instead.",
      "Use “Try one case” to explore an answer, then “Add as test case” to keep it.",
    ],
    tips: [
      "Thumbs-up answers in the Playground are added to the test cases automatically.",
      "“Save cases to the model” keeps your cases for future builds. It creates a new revision.",
    ],
  },
  Deployments: {
    summary:
      "Release a build to development, staging or production, and roll back if needed.",
    steps: [
      "Pick the build and the target environment.",
      "Click “Deploy build”. Each deploy increases the environment's generation number.",
      "Use “Roll back” on a release to restore the previous build.",
    ],
    tips: [
      "Deploying needs the operator role. Switch identity in the profile menu when using demo accounts.",
      "To download a build as a file, use Model Builder → Export.",
    ],
  },
  Operations: {
    summary:
      "Run the workspace: engine health, background jobs, access, API keys, connectors, and your models on other servers.",
    steps: [
      "Health: start or benchmark the local SLM engine (llama.cpp) and watch worker jobs.",
      "Access & keys: grant people a role on this project, create API keys and read the audit log.",
      "Projects & models: see every project and model, and delete a model (with its sources, builds, deployments and evaluations) or a whole project (its models are deleted first).",
      "Connectors: register an HTTP tool that rules can call (administrator only).",
      "Use outside LogicFoundry: download a build, copy the signing key, then install the lkm Python library and run `lkm serve model.lkm` to serve it as an OpenAI-compatible API with Qwen3 or any small LLM.",
    ],
    tips: [
      "lkm runs the same engine and input rules as this workspace, so an exported build makes the same decisions on your server.",
      "Pair it with Qwen3 on llama.cpp (downloaded for you), Ollama, vLLM or any OpenAI-compatible API, or run it with no LLM at all.",
      "The complete guide is docs/LKM_LIBRARY.md in the repository, linked from the tab.",
      "Deleting asks you to type the id and lists exactly what will be removed. Only the project owner or an administrator can delete a project.",
    ],
  },
};

const SEEN = "lf-guide-seen";

/** The help icon shown in the top bar of every screen. */
export function HelpButton({ page }: { page: string }) {
  const [open, setOpen] = useState(false);
  const [fresh, setFresh] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const guide = GUIDES[page];

  useEffect(() => {
    setOpen(false);
    const seen: string[] = JSON.parse(localStorage.getItem(SEEN) || "[]");
    setFresh(!seen.includes(page));
  }, [page]);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  function toggle() {
    if (!open && fresh) {
      const seen: string[] = JSON.parse(localStorage.getItem(SEEN) || "[]");
      localStorage.setItem(SEEN, JSON.stringify([...seen, page]));
      setFresh(false);
    }
    setOpen(!open);
  }

  if (!guide) return null;
  return (
    <div className="helpwrap" ref={box}>
      <button
        className={"icon helpbtn " + (fresh ? "fresh" : "")}
        aria-label="Quick guide"
        aria-expanded={open}
        title="Quick guide for this screen"
        onClick={toggle}
      >
        <CircleHelp size={18} />
      </button>
      {open && (
        <div className="guide" role="dialog" aria-label={page + " quick guide"}>
          <div className="row between">
            <b>{page} · Quick guide</b>
            <button
              className="icon"
              aria-label="Close guide"
              onClick={() => setOpen(false)}
            >
              <X size={15} />
            </button>
          </div>
          <p>{guide.summary}</p>
          <ol>
            {guide.steps.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ol>
          {guide.tips && (
            <ul>
              {guide.tips.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

/** A small (i) icon with a hover / focus tooltip, placed next to headings. */
export function Tip({ text }: { text: string }) {
  return (
    <span className="tip" tabIndex={0} aria-label={text} data-tip={text}>
      <Info size={13} />
    </span>
  );
}
