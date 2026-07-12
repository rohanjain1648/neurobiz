"""
Task 2 output - Feature Store.

Runs the token/semantic/structural feature extractor over every record in
data/dataset.jsonl and writes a feature store in both CSV and JSON.

Usage:
    python scripts/build_feature_store.py
Output:
    feature_store/feature_store.json   (full nested features per sample)
    feature_store/feature_store.csv    (flattened, one row per sample)
"""
import json
import os

import _bootstrap  # noqa: F401
from _bootstrap import ROOT

import pandas as pd

from token_optimizer.embeddings import EmbeddingProvider
from token_optimizer.features import analyze, cost_label
from token_optimizer.inefficiency import detect
from token_optimizer.io_formats import normalize
from token_optimizer.schemas import InputType
from token_optimizer.tokenization import get_tokenizer

MODEL = "gpt-4o"

# feature keys to flatten into CSV columns (skip nested dicts -> handled separately)
_SCALAR_KEYS = [
    "raw_token_count", "char_count", "word_count", "token_density",
    "repetition_score", "stopword_ratio", "filler_phrase_count",
    "verbose_phrase_count", "verbosity_score", "num_segments", "num_semantic_clusters",
    "largest_cluster_fraction", "redundant_segments", "redundant_tokens",
    "redundancy_ratio", "mean_pairwise_similarity", "num_topics",
    "mean_context_relevance", "low_relevance_segments", "low_relevance_tokens",
    "avg_segment_tokens", "num_chunks_512", "chunk_boundary_quality",
    "context_window", "context_utilization", "truncation_risk",
    "has_system_prompt", "has_examples", "has_instruction",
]


def load_dataset():
    path = os.path.join(ROOT, "data", "dataset.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build():
    records = load_dataset()
    tokenizer = get_tokenizer(MODEL)
    embedder = EmbeddingProvider()  # shared TF-IDF backend

    full_rows = []
    flat_rows = []

    for rec in records:
        input_type = InputType(rec["input_type"])
        norm = normalize(
            text=rec.get("text"),
            messages=rec.get("messages"),
            input_type=input_type,
        )
        analysis = analyze(norm, tokenizer, embedder, model=MODEL)
        ev = detect(analysis)
        feats = analysis.features

        full_rows.append({
            "id": rec["id"],
            "input_type": rec["input_type"],
            "category": rec["category"],
            "cost_label": cost_label(feats["raw_token_count"]),
            "features": feats,
            "inefficiency_types": [e["type"] for e in ev],
            "num_inefficiency_types": len(ev),
        })

        flat = {
            "id": rec["id"],
            "input_type": rec["input_type"],
            "category": rec["category"],
            "cost_label": cost_label(feats["raw_token_count"]),
        }
        for k in _SCALAR_KEYS:
            flat[k] = feats.get(k)
        # role split -> explicit columns
        rsplit = feats.get("role_token_split", {})
        for role in ("system", "user", "assistant", "document"):
            flat[f"tokens_{role}"] = rsplit.get(role, 0)
        flat["inefficiency_types"] = ";".join(e["type"] for e in ev)
        flat["num_inefficiency_types"] = len(ev)
        flat_rows.append(flat)

    out_dir = os.path.join(ROOT, "feature_store")
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "feature_store.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_rows, f, indent=2, ensure_ascii=False)

    df = pd.DataFrame(flat_rows)
    csv_path = os.path.join(out_dir, "feature_store.csv")
    df.to_csv(csv_path, index=False)

    print(f"Wrote {len(full_rows)} feature rows")
    print(f"  JSON: {json_path}")
    print(f"  CSV : {csv_path}  ({df.shape[0]} rows x {df.shape[1]} cols)")
    print("\nInefficiency-type frequency across corpus:")
    from collections import Counter
    c = Counter(t for row in full_rows for t in row["inefficiency_types"])
    for k, v in c.most_common():
        print(f"  {k:28s} {v}")
    return df


if __name__ == "__main__":
    build()
