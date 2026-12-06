"""CPU-native NLU engine: spelling normalization, dialogue-act & intent classifiers,
typed slot extraction, and multi-turn conversation context tracking.

Zero external ML dependencies and zero runtime LLM calls. All trained weights are
100% deterministic, fast (<2ms per query on CPU), and JSON-serializable inside .lkm.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from difflib import SequenceMatcher
from typing import Any

from .engine import refs

MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "ninety": 90, "hundred": 100,
}

# Domain-agnostic seed examples for the CPU dialogue-act classifier.
DIALOGUE_ACT_SEEDS: dict[str, list[str]] = {
    "definition": [
        "what is a standard notice",
        "define service desk",
        "what does normal queue mean",
        "meaning of portal outage",
        "explain what expedited means",
        "definition of notice window",
        "what is meant by specialist review",
        "what does this term mean",
        "can you define rma",
        "explain the concept of",
        "what is an authoritative receipt",
    ],
    "decision": [
        "does C-1042 go to standard intake",
        "where should this notice go",
        "route this notice",
        "can I borrow equipment",
        "am I eligible for a loan",
        "check eligibility for staff",
        "dispatch priority=4",
        "evaluate case priority 5",
        "which queue does this case belong to",
        "should this be expedited or ordinary",
        "approve or reject this request",
        "classify this claim",
        "determine the routing for this case",
    ],
    "yes_no": [
        "can I return opened hardware",
        "is it allowed to extend the window",
        "do I need manager approval",
        "are contractors allowed to borrow laptops",
        "is this covered under warranty",
        "am I permitted to submit late",
        "does this qualify for a refund",
        "will this be accepted",
        "is a receipt mandatory",
        "can customers request expedited shipping",
    ],
    "procedure": [
        "how do I submit a claim",
        "steps to request a refund",
        "what is the process for returning hardware",
        "how to borrow equipment",
        "procedure for escalating an incident",
        "walk me through the intake process",
        "how can I apply for an extension",
        "give me the step by step instructions",
        "how does the return procedure work",
        "guide me through submitting notice",
    ],
    "list": [
        "what documents do I need",
        "which documents are required",
        "checklist for equipment loan",
        "what is required for returns",
        "list all required items",
        "what are the requirements",
        "what items must be included",
        "show me the checklist",
        "what do I need to bring",
        "list the supported options",
    ],
    "compare": [
        "compare standard intake and specialist review",
        "what is the difference between ordinary and expedited",
        "standard vs specialist queue",
        "how does option a differ from option b",
        "difference between laptop and projector loans",
        "compare the two policies",
        "which is faster ordinary or expedited",
        "contrast base window and extended window",
    ],
    "why": [
        "why did this go to specialist",
        "why not standard intake",
        "why was my request rejected",
        "explain why it returned expedited",
        "what is the reason for this decision",
        "how did you reach that conclusion",
        "why is this ineligible",
    ],
    "what_if": [
        "what if elapsed days is 42",
        "what if priority was 5",
        "suppose there was a verified outage",
        "hypothetically if days were 20",
        "what would happen if I were staff",
        "if the notice arrived after 35 days",
    ],
    "lookup": [
        "what is the standard notice window",
        "how long do I have to report an incident",
        "what is the maximum loan period",
        "how many days can I keep a laptop",
        "when does the warranty expire",
        "what is the return policy",
        "tell me about late returns",
        "policy on portal outages",
        "find details about notice deadlines",
        "give me information on priority rules",
        "what are the rules for refunds",
    ],
    "greeting": [
        "hi",
        "hello",
        "hey there",
        "good morning",
        "good afternoon",
        "thanks",
        "thank you",
        "help",
        "what can you do",
        "who are you",
    ],
    "out_of_scope": [
        "write me a poem about cats",
        "tell me a funny joke",
        "what is the weather in paris today",
        "give me a recipe for chocolate cake",
        "who won the world cup in 2022",
        "translate hello world into japanese",
        "solve this differential equation",
        "compose a song about summer",
        "stock price of apple today",
    ],
}


def clean_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def featurize(text: str) -> Counter[str]:
    """Extract word unigrams, word bigrams, and bounded char 3/4-grams."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    feats: Counter[str] = Counter()
    for t in tokens:
        feats["w:" + t] += 1.0
        if len(t) >= 3:
            padded = "#" + t + "#"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        feats["c:" + padded[i : i + n]] += 0.5
    for i in range(len(tokens) - 1):
        feats["b:" + tokens[i] + "_" + tokens[i + 1]] += 1.2
    return feats


class LinearTextClassifier:
    """Deterministic L2-regularized multinomial softmax classifier over sparse TF-IDF n-grams."""

    def __init__(
        self,
        labels: list[str],
        idf: dict[str, float],
        weights: dict[str, dict[str, float]],
        bias: dict[str, float],
    ) -> None:
        self.labels = labels
        self.idf = idf
        self.weights = weights
        self.bias = bias

    @classmethod
    def train(
        cls,
        samples: list[tuple[str, str]],
        *,
        epochs: int = 70,
        lr: float = 1.4,
        l2: float = 1e-3,
    ) -> "LinearTextClassifier":
        labels = sorted({lab for _, lab in samples})
        if not labels:
            return cls([], {}, {}, {})
        if len(labels) == 1:
            return cls(labels, {}, {labels[0]: {}}, {labels[0]: 1.0})

        raw_feats = [featurize(txt) for txt, _ in samples]
        df: Counter[str] = Counter()
        for f in raw_feats:
            for k in f:
                df[k] += 1
        n_docs = len(samples)
        idf = {
            k: round(math.log((n_docs + 1.0) / (c + 1.0)) + 1.0, 6)
            for k, c in df.items()
        }

        vectors: list[tuple[dict[str, float], int]] = []
        label_idx = {lab: i for i, lab in enumerate(labels)}
        for f, (_, lab) in zip(raw_feats, samples):
            vec = {k: v * idf[k] for k, v in f.items() if k in idf}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vectors.append(({k: v / norm for k, v in vec.items()}, label_idx[lab]))

        k_cls = len(labels)
        w: list[dict[str, float]] = [defaultdict(float) for _ in range(k_cls)]
        b: list[float] = [0.0] * k_cls
        inv_n = 1.0 / max(1, len(vectors))

        for _ in range(epochs):
            grad_w: list[dict[str, float]] = [defaultdict(float) for _ in range(k_cls)]
            grad_b = [0.0] * k_cls
            for vec, y in vectors:
                logits = [
                    b[c] + sum(val * w[c].get(fk, 0.0) for fk, val in vec.items())
                    for c in range(k_cls)
                ]
                m_log = max(logits)
                exps = [math.exp(x - m_log) for x in logits]
                denom = sum(exps) or 1.0
                for c in range(k_cls):
                    diff = (exps[c] / denom) - (1.0 if c == y else 0.0)
                    grad_b[c] += diff
                    gw = grad_w[c]
                    for fk, val in vec.items():
                        gw[fk] += diff * val
            for c in range(k_cls):
                b[c] -= lr * grad_b[c] * inv_n
                wc = w[c]
                gwc = grad_w[c]
                # L2 decay on existing weights
                for fk in list(wc.keys()):
                    wc[fk] *= 1.0 - lr * l2
                for fk, gv in gwc.items():
                    wc[fk] -= lr * gv * inv_n

        compact_w: dict[str, dict[str, float]] = {}
        compact_b: dict[str, float] = {}
        for c, lab in enumerate(labels):
            compact_b[lab] = round(b[c], 6)
            compact_w[lab] = {
                fk: round(val, 6)
                for fk, val in sorted(w[c].items())
                if abs(val) >= 1e-4
            }
        return cls(labels, idf, compact_w, compact_b)

    def predict(self, text: str) -> list[tuple[str, float]]:
        if not self.labels:
            return []
        if len(self.labels) == 1:
            return [(self.labels[0], 1.0)]
        f = featurize(text)
        vec = {k: v * self.idf[k] for k, v in f.items() if k in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vec = {k: v / norm for k, v in vec.items()}
        logits: list[float] = []
        for lab in self.labels:
            wc = self.weights.get(lab) or {}
            score = self.bias.get(lab, 0.0) + sum(
                val * wc.get(fk, 0.0) for fk, val in vec.items()
            )
            logits.append(score)
        m_log = max(logits)
        exps = [math.exp(x - m_log) for x in logits]
        denom = sum(exps) or 1.0
        ranked = [
            (lab, round(exps[i] / denom, 6)) for i, lab in enumerate(self.labels)
        ]
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": self.labels,
            "idf": self.idf,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "LinearTextClassifier":
        if not data:
            return cls([], {}, {}, {})
        return cls(
            list(data.get("labels") or []),
            dict(data.get("idf") or {}),
            dict(data.get("weights") or {}),
            dict(data.get("bias") or {}),
        )


def _build_domain_vocab(model: dict[str, Any], compiled: dict[str, Any]) -> dict[str, int]:
    """Collect domain vocabulary frequencies for bounded SymSpell correction."""
    counts: Counter[str] = Counter()
    texts: list[str] = []
    for b in model.get("blocks") or []:
        texts.append(str(b.get("text") or ""))
        texts.append(str(b.get("title") or ""))
        texts.append(str(b.get("summary") or ""))
        texts.append(" ".join(str(t) for t in (b.get("tags") or [])))
        texts.append(" ".join(str(q) for q in (b.get("questions") or [])))
    for gid, g in (model.get("goals") or {}).items():
        texts.append(gid.replace("_", " "))
        texts.extend(str(u) for u in (g.get("utterances") or []))
    for k, v in (model.get("aliases") or {}).items():
        texts.extend([str(k), str(v)])
    for fname, fspec in (model.get("fields") or {}).items():
        texts.append(fname.replace("_", " "))
        texts.extend(str(a) for a in (fspec.get("aliases") or []))
        texts.extend(str(v) for v in (fspec.get("values") or []))
    for ent in (compiled.get("graph") or {}).get("entities") or []:
        texts.extend(str(n) for n in (ent.get("names") or []))

    for txt in texts:
        for tok in re.findall(r"[a-z]{4,}", txt.lower()):
            counts[tok] += 1
    return dict(sorted(counts.items()))


def _levenshtein_max2(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > 2:
            return 3
        prev = curr
    return prev[-1]


def correct_spelling(
    text: str, vocab: dict[str, int]
) -> tuple[str, list[dict[str, str]]]:
    """Deterministic edit-distance-1/2 correction strictly into domain vocabulary."""
    if not vocab or not text:
        return text, []
    common_english = {
        "what", "when", "where", "which", "does", "have", "from", "with", "that",
        "this", "they", "them", "their", "there", "about", "would", "could",
        "should", "please", "tell", "give", "show", "find", "check", "need",
        "want", "know", "more", "some", "many", "much", "long", "days", "week",
        "weeks", "month", "year", "today", "tomorrow", "yesterday", "steps",
        "compare", "versus", "between", "difference", "explain", "define",
        "meaning", "actually", "correction", "suppose", "hypothetically",
        "hello", "thanks", "thank", "help", "list", "rules", "policy", "case",
        "true", "false", "above", "below", "most", "least", "within", "after",
        "before", "because", "under", "over", "into", "only", "also", "then",
        "than", "still", "will", "been", "being", "were", "your", "mine", "ours",
    }
    corrections: list[dict[str, str]] = []
    vocab_by_len: dict[int, list[str]] = defaultdict(list)
    for w in vocab:
        vocab_by_len[len(w)].append(w)

    def repl(match: re.Match[str]) -> str:
        orig = match.group(0)
        low = orig.lower()
        if (
            len(low) < 4
            or low in vocab
            or low in common_english
            or not low.isalpha()
        ):
            return orig
        max_d = 1 if len(low) <= 5 else 2
        best_word = None
        best_key = (99, 0, "")
        for length in range(max(4, len(low) - max_d), len(low) + max_d + 1):
            for cand in vocab_by_len.get(length, ()):
                if abs(len(cand) - len(low)) > max_d:
                    continue
                if cand[0] != low[0] and len(low) <= 5:
                    continue
                d = _levenshtein_max2(low, cand)
                if d <= max_d:
                    key = (d, -vocab[cand], cand)
                    if key < best_key:
                        best_key = key
                        best_word = cand
        if best_word and best_word != low:
            corrections.append({"from": orig, "to": best_word})
            return best_word
        return orig

    corrected = re.sub(r"\b[A-Za-z]{4,}\b", repl, text)
    return corrected, corrections


def train_nlu(model: dict[str, Any], compiled: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train deterministic CPU NLU bundle (dialogue act + intent classifiers + vocab + slot synonyms)."""
    comp = compiled or {}
    # 1. Dialogue-act classifier (domain-agnostic seeds + domain-grounded boosts)
    act_samples: list[tuple[str, str]] = [
        (q, act) for act, qs in DIALOGUE_ACT_SEEDS.items() for q in qs
    ]
    for gid, g in (model.get("goals") or {}).items():
        if g.get("auto_okf"):
            continue
        act = "decision" if g.get("kind", "decision") == "decision" else "lookup"
        if gid.startswith("define_"):
            act = "definition"
        elif gid.startswith("checklist_"):
            act = "list"
        for u in (g.get("utterances") or [])[:4]:
            act_samples.append((u, act))
    for b in (model.get("blocks") or [])[:40]:
        kind = (b.get("kind") or "concept").lower()
        act_map = {
            "definition": "definition",
            "procedure": "procedure",
            "rule": "lookup",
            "table": "list",
        }
        mapped = act_map.get(kind)
        if mapped:
            for q in (b.get("questions") or [])[:2]:
                act_samples.append((q, mapped))

    act_clf = LinearTextClassifier.train(act_samples, epochs=60, lr=1.3, l2=1e-3)

    # 2. Primary intent/goal classifier (non-auto_okf goals!)
    intent_samples_map: dict[str, list[str]] = comp.get("intent_samples") or {}
    goal_samples: list[tuple[str, str]] = []
    primary_goals: list[str] = []
    for gid, g in sorted((model.get("goals") or {}).items()):
        if g.get("auto_okf"):
            continue
        primary_goals.append(gid)
        phrases = list(intent_samples_map.get(gid) or [])
        if not phrases:
            phrases = [gid.replace("_", " "), *(g.get("utterances") or [])]
        for p in phrases:
            if isinstance(p, str) and p.strip():
                goal_samples.append((p.strip(), gid))

    intent_clf = (
        LinearTextClassifier.train(goal_samples, epochs=80, lr=1.5, l2=1e-3)
        if len(primary_goals) >= 2
        else LinearTextClassifier(primary_goals, {}, {}, {})
    )

    vocab = _build_domain_vocab(model, comp)
    slot_synonyms = comp.get("slot_synonyms") or {"fields": {}, "enums": {}}

    return {
        "version": "nlu-v1.1",
        "primary_goals": primary_goals,
        "act_classifier": act_clf.to_dict(),
        "intent_classifier": intent_clf.to_dict(),
        "vocab": vocab,
        "slot_synonyms": slot_synonyms,
    }


def _detect_act_override(q_low: str, has_kv_slot: bool) -> tuple[str, float] | None:
    """High-precision structural cues for dialogue acts."""
    s = q_low.strip()
    if re.fullmatch(r"(?:hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|help)[!.?]*", s):
        return "greeting", 0.98
    if re.match(r"^(?:what if|suppose|hypothetically|if we assume)\b", s):
        return "what_if", 0.96
    if re.match(r"^(?:why not|why did|why was|why is|explain why)\b", s):
        return "why", 0.94
    if re.search(r"\b(?:compare|difference between|contrast)\b|\bvs\.?\b", s):
        return "compare", 0.92
    if re.match(r"^(?:define|what does .+ mean|what is meant by|meaning of|definition of)\b", s):
        return "definition", 0.93
    if re.match(r"^(?:how do i|how to|how can i|steps to|step by step|procedure for|process for|walk me through)\b", s):
        return "procedure", 0.91
    if re.match(r"^(?:list|what documents|which documents|checklist|what is required|what are the requirements|what do i need)\b", s):
        return "list", 0.90
    if has_kv_slot:
        return "decision", 0.90
    if re.match(r"^(?:can i|am i|is it|are we|do i|does [a-z]+-\d+|should this|will this)\b", s):
        if re.search(r"\b[a-z]{1,6}-\d+\b", s):
            return "decision", 0.90
        return "yes_no", 0.85
    return None


def _parse_natural_date(text: str, today: date | None = None) -> str | None:
    ref_day = today or date.today()
    s = (text or "").strip()
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", s)
    if m:
        try:
            return date.fromisoformat(m.group(1)).isoformat()
        except ValueError:
            pass
    # Month DD, YYYY (e.g. May 2, 2026)
    m = re.search(
        r"\b(" + "|".join(MONTHS) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
        s,
        re.I,
    )
    if m:
        try:
            return date(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2))).isoformat()
        except ValueError:
            pass
    # DD Month YYYY (e.g. 2 May 2026)
    m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r")\.?,?\s+(\d{4})\b",
        s,
        re.I,
    )
    if m:
        try:
            return date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1))).isoformat()
        except ValueError:
            pass
    # Relative dates
    low = s.lower()
    if re.search(r"\btoday\b", low):
        return ref_day.isoformat()
    if re.search(r"\byesterday\b", low):
        return (ref_day - timedelta(days=1)).isoformat()
    m = re.search(r"\b(\d+)\s+days?\s+ago\b", low)
    if m:
        return (ref_day - timedelta(days=int(m.group(1)))).isoformat()
    m = re.search(r"\b(\d+)\s+weeks?\s+ago\b", low)
    if m:
        return (ref_day - timedelta(days=7 * int(m.group(1)))).isoformat()
    if re.search(r"\blast week\b", low):
        return (ref_day - timedelta(days=7)).isoformat()
    return None


def _replace_number_words(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        return str(NUMBER_WORDS[m.group(0).lower()])
    return re.sub(
        r"\b(" + "|".join(NUMBER_WORDS) + r")\b",
        repl,
        text,
        flags=re.I,
    )


def extract_slots(
    model: dict[str, Any],
    text: str,
    *,
    pending: list[str] | None = None,
    slot_synonyms: dict[str, Any] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Extract typed field values from natural English, key=value pairs, and pending replies."""
    fields = model.get("fields") or {}
    syns_fields = (slot_synonyms or {}).get("fields") or {}
    syns_enums = (slot_synonyms or {}).get("enums") or {}
    extracted: dict[str, Any] = {}
    q_num = _replace_number_words(text)
    q_low = q_num.lower().strip()

    for k, spec in fields.items():
        ftyp = spec.get("type", "string")
        # 1. Explicit key=value
        m = re.search(r"\b" + re.escape(k) + r"\s*=\s*([\w.:$-]+)", text, re.I)
        if m:
            raw_v = m.group(1).lstrip("$")
            if ftyp in ("integer", "duration") and re.fullmatch(r"-?\d+", raw_v):
                extracted[k] = int(raw_v)
            elif ftyp == "boolean" and raw_v.lower() in ("true", "false", "yes", "no"):
                extracted[k] = raw_v.lower() in ("true", "yes")
            elif ftyp == "decimal" and re.fullmatch(r"-?\d+(?:\.\d+)?", raw_v):
                extracted[k] = raw_v
            elif ftyp == "enum" and raw_v in (spec.get("values") or []):
                extracted[k] = raw_v
            else:
                extracted[k] = raw_v
            continue

        # Build synonym regex for this field
        alias_list = list(
            dict.fromkeys(
                [
                    k.replace("_", " "),
                    *(spec.get("aliases") or []),
                    *(syns_fields.get(k) or []),
                ]
            )
        )
        alias_list = [a for a in alias_list if len(a.strip()) >= 2]
        if not alias_list:
            continue
        pat_aliases = "(?:" + "|".join(re.escape(a) for a in sorted(alias_list, key=len, reverse=True)) + ")"

        # 2. Integer / duration / decimal
        if ftyp in ("integer", "duration", "decimal"):
            num_pat = r"(-?\d+(?:\.\d+)?)" if ftyp == "decimal" else r"(-?\d+)"
            # "priority is 4", "priority of 4", "elapsed days was 42"
            named = re.search(
                r"\b" + pat_aliases + r"\s+(?:(?:was|is|of|to|were|at|=|:)\s+)?\$?" + num_pat + r"\b",
                q_num,
                re.I,
            )
            if not named and ftyp in ("integer", "duration"):
                # "42 days", "14 calendar days", "2 weeks"
                unit_words = [k.replace("_", " ")]
                if "day" in k:
                    unit_words.extend(["calendar days", "days", "day"])
                unit_pat = "(?:" + "|".join(re.escape(u) for u in unit_words) + ")"
                named = re.search(r"\b(\d+)\s+" + unit_pat + r"\b", q_num, re.I)
                if not named and "day" in k:
                    mw = re.search(r"\b(\d+)\s+weeks?\b", q_num, re.I)
                    if mw:
                        extracted[k] = int(mw.group(1)) * 7
                        continue
            if named:
                extracted[k] = named.group(1) if ftyp == "decimal" else int(named.group(1))
                continue

        # 3. Date fields
        if ftyp == "date":
            m_ctx = re.search(
                r"\b" + pat_aliases + r"\s+(?:(?:was|is|on|to|at)\s+)?([^\n;?.]{4,36})",
                text,
                re.I,
            )
            if m_ctx:
                parsed_d = _parse_natural_date(m_ctx.group(1), today=today)
                if parsed_d:
                    extracted[k] = parsed_d
                    continue

        # 4. Enum fields
        if ftyp == "enum":
            vals = spec.get("values") or []
            ev_map = syns_enums.get(k) or {}
            found_ev = None
            for ev in vals:
                cands = [str(ev), str(ev).replace("_", " "), *(ev_map.get(str(ev)) or [])]
                for cand in sorted(set(cands), key=len, reverse=True):
                    if cand and re.search(r"\b" + re.escape(cand.lower()) + r"\b", q_low):
                        found_ev = ev
                        break
                if found_ev is not None:
                    break
            if found_ev is not None:
                extracted[k] = found_ev
                continue

        # 5. Boolean fields (skip connector-only fields unless explicitly asserted)
        if ftyp == "boolean":
            neg = re.search(
                r"\b(?:no|not|non[- ]?|without|unverified|never)\s+(?:a\s+|an\s+|the\s+)?" + pat_aliases + r"\b",
                q_low,
            ) or re.search(
                r"\b" + pat_aliases + r"\s+(?:is|was|were)\s+(?:false|no|not\s+\w+|absent|unverified)\b",
                q_low,
            )
            if neg:
                extracted[k] = False
                continue
            pos = re.search(
                r"\b(?:i am|i'm|is|was|with|have|has|had|there was|verified)\s+(?:a\s+|an\s+|the\s+)?" + pat_aliases + r"\b",
                q_low,
            ) or re.search(
                r"\b" + pat_aliases + r"\s+(?:is|was|were)\s+(?:true|yes|confirmed|verified)\b",
                q_low,
            )
            if pos:
                extracted[k] = True
                continue

    # 6. Pending clarification reply binding (e.g. bot asked "Are you staff?" -> user replies "yes")
    if pending:
        pfield = pending[0]
        if pfield in fields and pfield not in extracted:
            fspec = fields[pfield]
            ftyp = fspec.get("type")
            stripped = q_low.strip(".!? ")
            if ftyp in ("integer", "duration") and re.fullmatch(r"-?\d+", stripped):
                extracted[pfield] = int(stripped)
            elif ftyp == "decimal" and re.fullmatch(r"-?\d+(?:\.\d+)?", stripped.lstrip("$")):
                extracted[pfield] = stripped.lstrip("$")
            elif ftyp == "boolean":
                if stripped in ("yes", "y", "yeah", "yep", "true", "correct", "i am", "confirmed"):
                    extracted[pfield] = True
                elif stripped in ("no", "n", "nope", "false", "not", "i am not", "negative"):
                    extracted[pfield] = False
            elif ftyp == "date":
                parsed_d = _parse_natural_date(text, today=today)
                if parsed_d:
                    extracted[pfield] = parsed_d
            elif ftyp == "enum":
                for ev in fspec.get("values") or []:
                    if stripped == str(ev).lower() or stripped == str(ev).replace("_", " ").lower():
                        extracted[pfield] = ev
                        break

    return extracted


def _apply_aliases(text: str, aliases: dict[str, str]) -> str:
    q = clean_text(text)
    for alias, target in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
        ca = clean_text(alias)
        ct = clean_text(target)
        if ca and ct:
            q = re.sub(r"\b" + re.escape(ca) + r"\b", ct, q)
    return q


def _lexical_goal_scores(
    model: dict[str, Any], q_clean: str, primary_only: bool = True
) -> dict[str, float]:
    scores: dict[str, float] = {}
    q_words = set(q_clean.split())
    for gid, g in (model.get("goals") or {}).items():
        if primary_only and g.get("auto_okf"):
            continue
        best = 0.0
        for phrase in [gid.replace("_", " "), *(g.get("utterances") or [])]:
            p = clean_text(phrase)
            if not p:
                continue
            p_words = set(p.split())
            seq = SequenceMatcher(None, q_clean, p).ratio()
            jac = len(q_words & p_words) / max(1, len(q_words | p_words))
            # Containment bonus for short explicit command queries like "dispatch"
            cont = 0.0
            if p and (p == q_clean or (len(p_words) <= 2 and p_words <= q_words)):
                cont = 0.78
            best = max(best, seq, jac, cont)
        scores[gid] = best
    return scores


def understand(
    model: dict[str, Any],
    text: str,
    *,
    nlu_data: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
    cases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Full CPU NLU pass: normalize, spell-correct, classify act & intent, extract slots & resolve context."""
    raw_q = (text or "")[:12000].strip()
    nlu = nlu_data or {}
    vocab = nlu.get("vocab") or {}
    slot_synonyms = nlu.get("slot_synonyms") or {}

    # 1. Domain spelling correction (skip raw key=value tokens)
    kv_stripped = re.sub(r"\b[a-z_]+\s*=\s*[\w.:$-]+", "", raw_q, flags=re.I).strip()
    has_kv = kv_stripped != raw_q
    corrected_q, corrections = correct_spelling(raw_q, vocab)
    corrected_no_kv = re.sub(r"\b[a-z_]+\s*=\s*[\w.:$-]+", "", corrected_q, flags=re.I).strip()
    q_alias = _apply_aliases(
        re.sub(r"\b[A-Za-z]{1,6}-\d+\b", "", corrected_no_kv),
        model.get("aliases") or {},
    )

    # 2. Dialogue-act classification
    act_override = _detect_act_override(corrected_q.lower(), has_kv)
    act_clf = LinearTextClassifier.from_dict(nlu.get("act_classifier"))
    act_preds = act_clf.predict(corrected_q) if act_clf.labels else []
    if act_override:
        dialogue_act, act_conf = act_override
    elif act_preds:
        dialogue_act, act_conf = act_preds[0]
    else:
        dialogue_act, act_conf = "lookup", 0.5

    # 3. Case/Entity resolution
    state_facts = dict((state or {}).get("facts") or {})
    pending = list((state or {}).get("missing") or [])
    cid = (state or {}).get("case_id")
    case_matches = set(re.findall(r"\b[A-Za-z]{1,6}-\d+\b", raw_q))
    if not case_matches and cases:
        for c in cases:
            if any(
                re.search(r"\b" + re.escape(alias) + r"\b", raw_q, re.I)
                for alias in (c.get("aliases") or [])
            ):
                case_matches.add(c["id"])
    ambiguous_cases = sorted(case_matches) if len(case_matches) > 1 else []
    if (
        case_matches
        and state
        and str(state.get("case_id") or "").upper()
        not in {v.upper() for v in case_matches}
    ):
        # A new case starts with a clean fact set, including pending clarifications.
        state = None
        state_facts = {}
        pending = []
        cid = None

    if len(case_matches) == 1:
        cid = next(iter(case_matches)).upper()

    # 4. Typed slot extraction
    new_slots = extract_slots(
        model,
        corrected_q,
        pending=pending,
        slot_synonyms=slot_synonyms,
    )

    # 5. Follow-up & mode detection
    low = corrected_q.lower().strip()
    requested_mode = "simulate" if dialogue_act == "what_if" else "live"
    is_correction = bool(
        re.match(r"^(?:actually|correction|sorry|change|no,\s*it\s+was|instead)\b", low)
    )
    is_followup = bool(
        re.match(r"^(?:and |what about |how about |also |tell me more|more details|give me the steps|why not\b)", low)
    )
    why_not_target = None
    m_wn = re.search(r"\bwhy not\s+([a-z0-9_ -]{2,40})[?.!]*$", low)
    if m_wn:
        why_not_target = m_wn.group(1).strip()

    # Merge facts & invalidate derived fields when a source field changes
    facts = dict(state_facts)
    if new_slots:
        changed_keys = {k for k, v in new_slots.items() if facts.get(k) != v}
        facts.update(new_slots)
        if changed_keys:
            for fk, fspec in (model.get("fields") or {}).items():
                if "derive" in fspec and (set(refs(fspec["derive"])) & changed_keys):
                    if fk not in new_slots:
                        facts.pop(fk, None)

    # 6. Primary goal scoring (hybrid: trained classifier + lexical + slot cues)
    primary_goals = [
        gid for gid, g in (model.get("goals") or {}).items() if not g.get("auto_okf")
    ]
    # General policy questions can share almost all their words with a case decision.
    # Use the original wording: spelling correction can change structural cues.
    policy_lookup = bool(
        not case_matches
        and not has_kv
        and not new_slots
        and not re.search(
            r"\b(?:my|this|our|that) (?:case|notice|request|application|claim)\b",
            raw_q,
            re.I,
        )
        and re.search(
            r"^(?:what (?:usually |normally )?happens (?:when|if|during)|"
            r"what (?:is|are) the (?:policy|rules?|exceptions?|procedure)|"
            r"(?:explain|describe|show me) the (?:policy|rules?|exceptions?|procedure)|"
            r"(?:policy|rules?|procedure) (?:on|for|about))\b",
            raw_q,
            re.I,
        )
    )
    if policy_lookup:
        primary_goals = [
            gid
            for gid in primary_goals
            if model["goals"][gid].get("kind") == "reference"
            and any(
                clean_text(raw_q) == clean_text(phrase)
                for phrase in model["goals"][gid].get("utterances", [])
            )
        ]
        dialogue_act = "lookup"
        facts = {}
        cid = None
    lex_scores = _lexical_goal_scores(model, q_alias, primary_only=True)
    intent_clf = LinearTextClassifier.from_dict(nlu.get("intent_classifier"))
    clf_probs = dict(intent_clf.predict(q_alias or corrected_no_kv)) if len(intent_clf.labels) >= 2 else {}

    # Compute which fields belong to each decision goal for slot-cue boosting
    goal_fields: dict[str, set[str]] = defaultdict(set)
    for r in model.get("rules") or []:
        goal_fields[r["goal"]].update(refs(r["when"]))

    combined: dict[str, float] = {}
    for gid in primary_goals:
        lex = lex_scores.get(gid, 0.0)
        clf_p = clf_probs.get(gid, 0.0)
        has_slot_cue = bool(new_slots and (set(new_slots) & goal_fields.get(gid, set())))
        # Guard against closed-world softmax firing on unrelated/out-of-scope queries (especially with 2 classes)
        if lex < 0.22 and not has_slot_cue and not case_matches:
            score = lex
        else:
            score = max(lex, 0.65 * clf_p + 0.35 * lex)
        if has_slot_cue:
            score = min(1.0, score + 0.25)
        if case_matches and (model["goals"][gid].get("kind", "decision") == "decision"):
            if "case_id" in (model.get("fields") or {}) or goal_fields.get(gid):
                score = min(1.0, score + 0.12)
        combined[gid] = round(score, 4)

    ranked_goals = sorted(combined, key=lambda g: (-combined[g], g))
    threshold = float(model.get("language_threshold", 0.52))
    margin = float(model.get("language_margin", 0.06))

    chosen_goal: str | None = None
    alternatives: list[str] = []
    intent_conf = 0.0

    if (
        dialogue_act not in ("greeting", "out_of_scope")
        and ranked_goals
        and combined[ranked_goals[0]] >= threshold
    ):
        top_score = combined[ranked_goals[0]]
        intent_conf = top_score
        rivals = [g for g in ranked_goals if top_score - combined[g] < margin]
        # Prefer explicit decision goal when dialogue act is decision & rival is reference
        if len(rivals) > 1 and dialogue_act == "decision":
            dec_rivals = [
                g for g in rivals if model["goals"][g].get("kind", "decision") == "decision"
            ]
            if len(dec_rivals) == 1:
                rivals = dec_rivals
        if len(rivals) == 1:
            chosen_goal = rivals[0]
        else:
            alternatives = rivals

    # 7. Multi-turn context inheritance
    context_used = False
    if not chosen_goal and state and not policy_lookup:
        if (
            requested_mode == "simulate"
            or is_correction
            or why_not_target is not None
            or (pending and new_slots)
            or (is_followup and new_slots and state.get("goal") in primary_goals)
        ):
            chosen_goal = state.get("goal")
            if chosen_goal:
                context_used = True
                intent_conf = max(intent_conf, 0.75)

    # Stateless SDK replay fallback (if no server-side conversation header was sent)
    if (
        not chosen_goal
        and not state
        and messages
        and len(messages) > 1
        and not policy_lookup
        and not case_matches
    ):
        if new_slots or is_correction or requested_mode == "simulate":
            for old in reversed(messages[:-1]):
                if old.get("role") == "user" and isinstance(old.get("content"), str):
                    prev_clean = _apply_aliases(
                        re.sub(r"\b[A-Za-z]{1,6}-\d+\b", "", old["content"]),
                        model.get("aliases") or {},
                    )
                    prev_lex = _lexical_goal_scores(model, prev_clean, primary_only=True)
                    prev_ranked = sorted(prev_lex, key=lambda g: (-prev_lex[g], g))
                    if prev_ranked and prev_lex[prev_ranked[0]] >= threshold:
                        chosen_goal = prev_ranked[0]
                        context_used = True
                        break

    # Resolve follow-up pronouns / elliptic queries for knowledge retrieval
    effective_query = raw_q if policy_lookup else corrected_q
    if not chosen_goal and state and state.get("last_topic") and not policy_lookup:
        if (
            is_followup
            or re.search(r"\b(?:it|that|this|them|those)\b", low)
            and len(clean_text(corrected_q).split()) <= 8
        ):
            effective_query = f"{corrected_q} {state['last_topic']}"
            context_used = True

    # Detect matched domain entities in the query
    matched_entities: list[str] = []
    for ent in (model.get("entities") or []):
        for name in ent.get("names") or []:
            if name and re.search(r"\b" + re.escape(name.lower()) + r"\b", low):
                matched_entities.append(ent["id"])
                break

    # Decide execution route cleanly
    if ambiguous_cases:
        route = "clarify_case"
    elif chosen_goal:
        route = "goal"
    elif alternatives:
        route = "clarify_goal"
    elif dialogue_act == "greeting" and not new_slots and not case_matches:
        route = "greeting"
    else:
        route = "retrieval"

    return {
        "route": route,
        "policy_lookup": policy_lookup,
        "goal": chosen_goal,
        "alternatives": alternatives,
        "dialogue_act": dialogue_act,
        "act_confidence": round(float(act_conf), 4),
        "intent_confidence": round(float(intent_conf), 4),
        "mode": requested_mode,
        "case_id": cid,
        "ambiguous_cases": ambiguous_cases,
        "facts": facts,
        "new_slots": new_slots,
        "why_not_target": why_not_target,
        "corrected_query": corrected_q,
        "effective_query": effective_query,
        "corrections": corrections,
        "matched_entities": matched_entities,
        "context_used": context_used,
    }
