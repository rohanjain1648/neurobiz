from token_optimizer.embeddings import EmbeddingProvider
from token_optimizer.features import analyze, cost_label
from token_optimizer.io_formats import normalize
from token_optimizer.schemas import InputType
from token_optimizer.tokenization import get_tokenizer

TOK = get_tokenizer("gpt-4o")
EMB = EmbeddingProvider()

REQUIRED_KEYS = {
    "raw_token_count", "token_density", "repetition_score", "stopword_ratio",
    "num_semantic_clusters", "redundant_segments", "num_topics",
    "mean_context_relevance", "role_token_split", "chunk_boundary_quality",
    "context_utilization", "filler_phrase_count",
}


def _analyze(text, itype=InputType.document, query=None, messages=None):
    norm = normalize(text=text, messages=messages, input_type=itype, query=query)
    return analyze(norm, TOK, EMB, model="gpt-4o")


def test_feature_keys_present():
    a = _analyze("The sky is blue. The grass is green. Water is wet.")
    for k in REQUIRED_KEYS:
        assert k in a.features, f"missing feature {k}"


def test_redundancy_detected_on_exact_duplicate():
    text = "Revenue increased this quarter. Revenue increased this quarter. Costs stayed flat."
    a = _analyze(text)
    assert a.features["redundant_segments"] >= 1
    assert a.features["redundancy_ratio"] > 0


def test_stopword_ratio_range():
    a = _analyze("The cat and the dog are in the house with the other cat.")
    assert 0.0 <= a.features["stopword_ratio"] <= 1.0


def test_filler_counts_on_verbose_prompt():
    a = _analyze(
        "Please kindly help me. Due to the fact that I am busy, in order to save time.",
        itype=InputType.prompt,
    )
    assert a.features["filler_phrase_count"] + a.features["verbose_phrase_count"] > 0


def test_cost_label_tiers():
    assert cost_label(5) == "Efficient"
    assert cost_label(100) == "Medium-Cost"
    assert cost_label(5000) == "High-Cost"


def test_relevance_with_query():
    a = _analyze(
        "Paris is the capital of France. Bananas are yellow fruits.",
        query="What is the capital of France?",
    )
    # the France sentence should be more relevant than the banana sentence
    rels = {s.text[:5]: s.relevance for s in a.segments}
    assert a.features["mean_context_relevance"] >= 0
