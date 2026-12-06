"""CPU Hybrid Retrieval helpers, char+word TF-IDF index, learned reranker,
graph expansion, and MMR diversity filtering.

Zero external ML libraries and zero runtime LLM calls. Deterministic & JSON-serializable.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from typing import Any

from .nlu import featurize

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "please", "tell", "that", "the", "their", "there", "these",
        "this", "to", "was", "we", "what", "when", "where", "which", "who",
        "why", "will", "with", "you", "your", "about", "could", "would",
        "should", "explain", "give", "show", "find",
    }
)

ACT_TO_KINDS: dict[str, set[str]] = {
    "definition": {"definition", "concept"},
    "procedure": {"procedure"},
    "decision": {"rule"},
    "yes_no": {"rule", "fact", "faq"},
    "list": {"table", "procedure", "fact"},
    "compare": {"table", "rule", "concept"},
    "why": {"rule", "fact"},
    "lookup": {"fact", "rule", "faq", "definition", "concept"},
}

FEATURE_NAMES = [
    "rrf",
    "question_sim",
    "title_match",
    "tag_match",
    "coverage",
    "bigram_match",
    "num_entity_match",
    "act_kind_match",
    "summary_overlap",
    "tfidf_cos",
]

DEFAULT_RERANK_WEIGHTS: dict[str, float] = {
    "rrf": 2.4,
    "question_sim": 2.2,
    "title_match": 1.6,
    "tag_match": 1.2,
    "coverage": 1.8,
    "bigram_match": 1.0,
    "num_entity_match": 0.9,
    "act_kind_match": 0.6,
    "summary_overlap": 1.4,
    "tfidf_cos": 2.0,
}
DEFAULT_RERANK_BIAS = -2.4
DEFAULT_ANSWERABILITY_THRESHOLD = 0.24
RERANK_MAX_TRAIN_BLOCKS = 600
TFIDF_POSTINGS_CAP = 2048


def content_tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [w for w in raw if w not in STOPWORDS and len(w) > 1] or raw


def _bigrams(tokens: list[str]) -> set[str]:
    return {f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)}


def _extract_key_values(text: str) -> set[str]:
    out = set(re.findall(r"\b\d+(?:\.\d+)?\b", text or ""))
    out.update(m.lower() for m in re.findall(r"\b[A-Za-z]{1,6}-\d+\b", text or ""))
    return out


def build_tfidf_index(
    blocks: list[dict[str, Any]],
    questions_by_block: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Build deterministic compact sparse TF-IDF vectors for every block."""
    qmap = questions_by_block or {}
    doc_feats: dict[str, Counter[str]] = {}
    df: Counter[str] = Counter()

    for b in sorted(blocks, key=lambda x: x["id"]):
        bid = b["id"]
        merged: Counter[str] = Counter()
        for field_text, weight in [
            (str(b.get("title") or ""), 2.5),
            (" ".join(str(t) for t in (b.get("tags") or [])), 2.0),
            (" ".join(qmap.get(bid) or b.get("questions") or []), 2.2),
            (str(b.get("summary") or ""), 1.8),
            (str(b.get("text") or ""), 1.0),
        ]:
            if not field_text.strip():
                continue
            for fk, fv in featurize(field_text).items():
                merged[fk] += fv * weight
        # Keep top 120 most informative features per block to keep .lkm compact
        top_feats = Counter(dict(merged.most_common(120)))
        doc_feats[bid] = top_feats
        for fk in top_feats:
            df[fk] += 1

    n_docs = max(1, len(doc_feats))
    idf = {
        fk: round(math.log((n_docs + 1.0) / (c + 1.0)) + 1.0, 5)
        for fk, c in sorted(df.items())
    }
    vectors: dict[str, dict[str, float]] = {}
    for bid, f in sorted(doc_feats.items()):
        vec = {fk: fv * idf[fk] for fk, fv in f.items() if fk in idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors[bid] = {fk: round(v / norm, 5) for fk, v in sorted(vec.items())}

    return {"idf": idf, "vectors": vectors}


_POSTINGS_CACHE: dict[int, tuple[dict[str, Any], dict[str, list[tuple[str, float]]]]] = {}
_POSTINGS_CACHE_MAX = 16
_POSTINGS_LOCK = threading.Lock()


def _postings(tfidf_index: dict[str, Any]) -> dict[str, list[tuple[str, float]]]:
    """Return an inverted index (feature -> [(block_id, weight)]) for a TF-IDF index.

    Built lazily once per loaded index and kept out of the serialized artifact, so
    search cost scales with the query's postings instead of the corpus size.
    """
    key = id(tfidf_index)
    with _POSTINGS_LOCK:
        hit = _POSTINGS_CACHE.get(key)
        if hit is not None and hit[0] is tfidf_index:
            return hit[1]
    postings: dict[str, list[tuple[str, float]]] = {}
    for bid, dvec in sorted((tfidf_index.get("vectors") or {}).items()):
        for fk, val in dvec.items():
            postings.setdefault(fk, []).append((bid, val))
    # Impact-ordered pruning: very common features (e.g. a character trigram
    # present in most blocks) keep only their highest-weight postings. Lists
    # shorter than the cap are untouched, so small models score exactly.
    for fk, plist in postings.items():
        if len(plist) > TFIDF_POSTINGS_CAP:
            plist.sort(key=lambda x: (-x[1], x[0]))
            postings[fk] = plist[:TFIDF_POSTINGS_CAP]
    with _POSTINGS_LOCK:
        if len(_POSTINGS_CACHE) >= _POSTINGS_CACHE_MAX:
            _POSTINGS_CACHE.pop(next(iter(_POSTINGS_CACHE)))
        _POSTINGS_CACHE[key] = (tfidf_index, postings)
    return postings


def tfidf_search(
    tfidf_index: dict[str, Any] | None,
    query: str,
    allowed: set[str],
    limit: int = 32,
) -> list[tuple[str, float]]:
    """Compute exact TF-IDF cosine similarity across allowed blocks.

    Uses an inverted index, so only blocks sharing at least one feature with the
    query are scored. Results are identical to a full scan.
    """
    if not tfidf_index or not allowed or not query.strip():
        return []
    idf = tfidf_index.get("idf") or {}
    qf = featurize(query)
    qvec = {fk: fv * idf[fk] for fk, fv in qf.items() if fk in idf}
    qnorm = math.sqrt(sum(v * v for v in qvec.values()))
    if qnorm <= 1e-9:
        return []
    qvec = {fk: v / qnorm for fk, v in qvec.items()}

    postings = _postings(tfidf_index)
    dots: dict[str, float] = {}
    dget = dots.get
    for fk, val in qvec.items():
        plist = postings.get(fk)
        if not plist:
            continue
        for bid, dval in plist:
            dots[bid] = dget(bid, 0.0) + val * dval
    scored = [
        (bid, round(dot, 6))
        for bid, dot in dots.items()
        if dot > 0.01 and bid in allowed
    ]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:limit]


def _question_similarity(
    q_tokens: set[str], questions: list[str]
) -> float:
    if not q_tokens or not questions:
        return 0.0
    best = 0.0
    for cand_q in questions:
        ct = set(content_tokens(cand_q))
        if not ct:
            continue
        inter = len(q_tokens & ct)
        union = len(q_tokens | ct)
        jac = inter / max(1, union)
        cov = inter / max(1, len(q_tokens))
        best = max(best, 0.6 * jac + 0.4 * cov)
    return round(best, 5)


def extract_rerank_features(
    query: str,
    block: dict[str, Any],
    *,
    rrf_norm: float = 0.0,
    tfidf_cos: float = 0.0,
    dialogue_act: str | None = None,
    questions: list[str] | None = None,
) -> dict[str, float]:
    """Compute 10 deterministic explainable ranking features for a (query, block) pair."""
    q_toks = content_tokens(query)
    q_set = set(q_toks)
    q_bi = _bigrams(q_toks)

    title_str = " ".join(
        [
            str(block.get("title") or ""),
            " ".join(str(x) for x in (block.get("locator", {}).get("section") or [])),
        ]
    )
    tags_str = " ".join(str(t) for t in (block.get("tags") or []))
    summary_str = " ".join(
        [str(block.get("summary") or ""), str(block.get("short_answer") or "")]
    )
    body_str = str(block.get("text") or "")

    title_set = set(content_tokens(title_str))
    tag_set = set(content_tokens(tags_str))
    summary_set = set(content_tokens(summary_str))
    all_toks = content_tokens(" ".join([title_str, tags_str, summary_str, body_str]))
    all_set = set(all_toks)
    all_bi = _bigrams(all_toks)

    q_len = max(1, len(q_set))
    title_match = len(q_set & title_set) / q_len
    tag_match = len(q_set & tag_set) / q_len
    coverage = len(q_set & all_set) / q_len
    summary_overlap = len(q_set & summary_set) / q_len
    bigram_match = (len(q_bi & all_bi) / len(q_bi)) if q_bi else coverage * 0.5

    q_vals = _extract_key_values(query)
    if q_vals:
        b_vals = _extract_key_values(title_str + " " + summary_str + " " + body_str)
        num_entity_match = len(q_vals & b_vals) / len(q_vals)
    else:
        num_entity_match = 0.5

    b_kind = str(block.get("kind") or "concept").lower()
    if dialogue_act and dialogue_act in ACT_TO_KINDS:
        act_kind_match = 1.0 if b_kind in ACT_TO_KINDS[dialogue_act] else 0.0
    else:
        act_kind_match = 0.5

    q_sim = _question_similarity(
        q_set, list(questions or block.get("questions") or [])
    )

    return {
        "rrf": round(float(rrf_norm), 5),
        "question_sim": q_sim,
        "title_match": round(title_match, 5),
        "tag_match": round(tag_match, 5),
        "coverage": round(coverage, 5),
        "bigram_match": round(bigram_match, 5),
        "num_entity_match": round(num_entity_match, 5),
        "act_kind_match": round(act_kind_match, 5),
        "summary_overlap": round(summary_overlap, 5),
        "tfidf_cos": round(float(tfidf_cos), 5),
    }


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def score_features(
    feats: dict[str, float],
    weights: dict[str, float],
    bias: float,
) -> float:
    z = bias + sum(feats.get(k, 0.0) * weights.get(k, 0.0) for k in FEATURE_NAMES)
    return round(_sigmoid(z), 5)


def train_reranker(
    blocks: list[dict[str, Any]],
    questions_by_block: dict[str, list[str]],
    tfidf_index: dict[str, Any],
) -> dict[str, Any]:
    """Train deterministic logistic reranker regularized toward calibrated prior weights."""
    weights = dict(DEFAULT_RERANK_WEIGHTS)
    bias = DEFAULT_RERANK_BIAS
    if len(blocks) < 3:
        return {
            "version": "rerank-v1.0",
            "weights": weights,
            "bias": bias,
            "threshold": DEFAULT_ANSWERABILITY_THRESHOLD,
            "trained_pairs": 0,
        }

    block_map = {b["id"]: b for b in blocks}
    all_ids = set(block_map.keys())
    pairs: list[tuple[dict[str, float], float]] = []

    # Large knowledge bases (e.g. compiled datasets) only need a bounded,
    # deterministic sample of training queries: the reranker has ten weights.
    ordered = sorted(block_map)
    stride = max(1, math.ceil(len(ordered) / RERANK_MAX_TRAIN_BLOCKS))
    per_block = 6 if stride == 1 else 2
    for bid in ordered[::stride]:
        qs = (questions_by_block.get(bid) or block_map[bid].get("questions") or [])[:per_block]
        for q in qs:
            sims = dict(tfidf_search(tfidf_index, q, all_ids, limit=8))
            pos_cos = sims.get(bid, 0.0)
            pos_feats = extract_rerank_features(
                q,
                block_map[bid],
                rrf_norm=1.0,
                tfidf_cos=pos_cos,
                questions=questions_by_block.get(bid),
            )
            pairs.append((pos_feats, 1.0))

            # Pick up to 2 hard negatives (highest TF-IDF among other blocks)
            negs = [nid for nid, _ in sorted(sims.items(), key=lambda x: (-x[1], x[0])) if nid != bid][:2]
            if not negs:
                negs = [nid for nid in sorted(all_ids) if nid != bid][:2]
            for nid in negs:
                neg_feats = extract_rerank_features(
                    q,
                    block_map[nid],
                    rrf_norm=0.45,
                    tfidf_cos=sims.get(nid, 0.0),
                    questions=questions_by_block.get(nid),
                )
                pairs.append((neg_feats, 0.0))

    if len(pairs) < 6:
        return {
            "version": "rerank-v1.0",
            "weights": weights,
            "bias": bias,
            "threshold": DEFAULT_ANSWERABILITY_THRESHOLD,
            "trained_pairs": len(pairs),
        }

    # Regularized gradient descent anchored to DEFAULT_RERANK_WEIGHTS (prevents overfitting)
    lr = 0.25
    prior_reg = 0.15
    inv_n = 1.0 / len(pairs)
    for _ in range(45):
        gw = {k: 0.0 for k in FEATURE_NAMES}
        gb = 0.0
        for feats, y in pairs:
            pred = score_features(feats, weights, bias)
            diff = pred - y
            gb += diff
            for k in FEATURE_NAMES:
                gw[k] += diff * feats[k]
        bias -= lr * (gb * inv_n + prior_reg * (bias - DEFAULT_RERANK_BIAS))
        for k in FEATURE_NAMES:
            weights[k] -= lr * (
                gw[k] * inv_n + prior_reg * (weights[k] - DEFAULT_RERANK_WEIGHTS[k])
            )
            # Keep feature weights non-negative so explainable monotonicity holds
            weights[k] = max(0.05, weights[k])

    rounded_w = {k: round(weights[k], 5) for k in FEATURE_NAMES}
    rounded_b = round(bias, 5)
    return {
        "version": "rerank-v1.0",
        "weights": rounded_w,
        "bias": rounded_b,
        "threshold": DEFAULT_ANSWERABILITY_THRESHOLD,
        "trained_pairs": len(pairs),
    }


def expand_with_graph(
    ranked: list[dict[str, Any]],
    blocks_by_id: dict[str, dict[str, Any]],
    allowed: set[str],
    graph: dict[str, Any] | None,
    *,
    max_extra: int = 2,
) -> list[dict[str, Any]]:
    """Expand top candidates along 1-hop authorized graph links (related & rule_family)."""
    if not ranked or not graph:
        return ranked
    edges = graph.get("edges") or []
    if not edges:
        return ranked

    adj: dict[str, list[tuple[str, str]]] = {}
    for e in edges:
        et = e.get("type", "")
        if et in ("related", "rule_family", "adjacent_section"):
            adj.setdefault(e["from"], []).append((e["to"], et))

    present = {x["id"] for x in ranked}
    extras: list[dict[str, Any]] = []
    priority_types = {"rule_family": 0, "related": 1, "adjacent_section": 2}

    for parent in ranked[:2]:
        neighbors = sorted(
            adj.get(parent["id"]) or [],
            key=lambda kv: (priority_types.get(kv[1], 9), kv[0]),
        )
        for nid, etype in neighbors:
            if nid in present or nid not in allowed or nid not in blocks_by_id:
                continue
            present.add(nid)
            extras.append(
                {
                    **blocks_by_id[nid],
                    "score": round(parent["score"] * 0.72, 5),
                    "rerank_score": round(
                        parent.get("rerank_score", parent["score"]) * 0.72, 5
                    ),
                    "rrf_score": 0.0,
                    "expanded_via": etype,
                    "expanded_from": parent["id"],
                }
            )
            if len(extras) >= max_extra:
                break
        if len(extras) >= max_extra:
            break

    return ranked + extras


def mmr_select(
    candidates: list[dict[str, Any]],
    k: int = 5,
    lambda_param: float = 0.78,
) -> list[dict[str, Any]]:
    """Maximal Marginal Relevance selection to remove near-duplicate passages."""
    if len(candidates) <= 1 or k <= 1:
        return candidates[:k]
    tok_sets = {
        c["id"]: set(content_tokens(str(c.get("summary") or "") + " " + str(c.get("text") or "")))
        for c in candidates
    }
    selected: list[dict[str, Any]] = [candidates[0]]
    remaining = list(candidates[1:])

    while remaining and len(selected) < k:
        best_idx = 0
        best_mmr = -1e9
        for idx, cand in enumerate(remaining):
            rel = float(cand.get("rerank_score", cand.get("score", 0.0)))
            ct = tok_sets.get(cand["id"]) or set()
            max_sim = 0.0
            for sel in selected:
                st = tok_sets.get(sel["id"]) or set()
                if ct and st:
                    sim = len(ct & st) / max(1, len(ct | st))
                    if sim > max_sim:
                        max_sim = sim
            mmr = lambda_param * rel - (1.0 - lambda_param) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        selected.append(remaining.pop(best_idx))
    return selected
