import time

from token_optimizer import optimize
from token_optimizer.schemas import OptimizeResponse

VERBOSE_DOC = (
    "The quarterly review is presented below. Revenue increased by twelve percent. "
    "Revenue increased because of new customers. Revenue increased because of new customers. "
    "Costs remained flat during the quarter. Costs remained flat during the quarter. "
    "The product team shipped four features. The four features were well received. "
    "In summary the quarter was strong. In summary the quarter was strong overall."
)


def test_optimize_returns_response_schema():
    res = optimize("Please kindly summarize this text for me.", input_type="prompt")
    assert isinstance(res, OptimizeResponse)
    assert res.original_tokens > 0
    assert 0 <= res.token_savings <= 100
    assert res.strategy


def test_optimize_never_increases_tokens():
    res = optimize(VERBOSE_DOC, input_type="document")
    assert res.optimized_tokens <= res.original_tokens
    assert res.saved_tokens >= 0


def test_optimize_document_saves_and_preserves_meaning():
    res = optimize(VERBOSE_DOC, input_type="document")
    assert res.token_savings > 0
    assert res.meaning_similarity >= 0.6


def test_optimize_short_prompt_passthrough():
    res = optimize("Translate 'hello' to French.", input_type="prompt")
    # too short to compress without harm
    assert res.token_savings == 0.0
    assert res.strategy in ("Passthrough", "Rewrite")


def test_optimize_conversation():
    msgs = [
        {"role": "system", "content": "You are helpful. You are concise. You are helpful."},
        {"role": "user", "content": "Please kindly tell me the capital of France, thank you."},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And the population of Paris?"},
    ]
    res = optimize(messages=msgs, input_type="conversation")
    assert res.optimized_tokens <= res.original_tokens
    assert "user:" in res.optimized_prompt or "system:" in res.optimized_prompt


def test_optimize_under_3_seconds():
    # warm up
    optimize("warm up", input_type="prompt")
    t = time.time()
    optimize(VERBOSE_DOC, input_type="document")
    assert (time.time() - t) < 3.0


def test_evidence_and_features_populated():
    res = optimize(VERBOSE_DOC, input_type="document")
    assert "inefficiencies" in res.evidence
    assert res.features.get("raw_token_count", 0) > 0
    assert len(res.pipeline) >= 1
