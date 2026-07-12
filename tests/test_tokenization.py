from token_optimizer.schemas import Message
from token_optimizer.tokenization import (
    Tokenizer,
    context_window,
    count_tokens,
    get_tokenizer,
)


def test_count_empty_and_nonempty():
    tok = get_tokenizer("gpt-4o")
    assert tok.count("") == 0
    assert tok.count("hello world") > 0


def test_count_monotonic():
    tok = get_tokenizer("gpt-4o")
    short = tok.count("The cat sat.")
    longer = tok.count("The cat sat on the very comfortable mat in the sunny room.")
    assert longer > short


def test_density_positive():
    tok = get_tokenizer("gpt-4o")
    d = tok.density("The quick brown fox jumps over the lazy dog.")
    assert d > 0


def test_role_split():
    tok = get_tokenizer("gpt-4o")
    msgs = [Message("system", "be nice", 0), Message("user", "hello there friend", 1)]
    split = tok.role_split(msgs)
    assert set(split.keys()) == {"system", "user"}
    assert all(v > 0 for v in split.values())


def test_context_window_known_model():
    assert context_window("gpt-4o") == 128_000


def test_convenience_counter():
    assert count_tokens("hello", "gpt-4o") == count_tokens("hello", "gpt-4o")


def test_backend_reported():
    tok = Tokenizer("gpt-4o")
    assert tok.backend.startswith("tiktoken") or tok.backend == "regex-fallback"
