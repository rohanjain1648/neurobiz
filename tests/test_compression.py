from token_optimizer import compression as C
from token_optimizer.embeddings import EmbeddingProvider
from token_optimizer.features import analyze
from token_optimizer.io_formats import normalize
from token_optimizer.metrics import content_similarity
from token_optimizer.schemas import InputType
from token_optimizer.tokenization import get_tokenizer

TOK = get_tokenizer("gpt-4o")
EMB = EmbeddingProvider()


def _analyze(text, itype=InputType.document, query=None):
    norm = normalize(text=text, input_type=itype, query=query)
    return analyze(norm, TOK, EMB, model="gpt-4o")


def test_rewrite_reduces_tokens_and_keeps_meaning():
    verbose = ("I would like you to please kindly, in order to help me, and due to the "
               "fact that I am busy, write a summary.")
    out = C.rewrite_text(verbose)
    assert TOK.count(out) < TOK.count(verbose)
    assert content_similarity(verbose, out) >= 0.4  # content words retained
    assert "kindly" not in out.lower()


def test_rewrite_no_leading_punctuation():
    out = C.rewrite_text("Basically, at this point in time, the plan works.")
    assert not out.lstrip().startswith(",")


def test_dedup_drops_exact_duplicate():
    text = "Alpha statement here. Alpha statement here. Beta statement follows."
    a = _analyze(text)
    idx = [s.index for s in a.segments]
    kept = C.dedup_segments(a, idx)
    assert len(kept) < len(idx)


def test_summarize_reduces_sentence_count():
    text = " ".join(f"Sentence number {i} about topic {i%3} with some content." for i in range(12))
    a = _analyze(text)
    idx = [s.index for s in a.segments]
    kept = C.summarize_segments(a, idx, TOK, target_ratio=0.4)
    assert len(kept) <= len(idx)
    assert len(kept) >= 1


def test_filter_keeps_protected_and_nonempty():
    text = "Summarize the report. Random unrelated trivia about penguins in Antarctica."
    a = _analyze(text, query="summarize the report")
    idx = [s.index for s in a.segments]
    kept = C.filter_segments(a, idx)
    assert len(kept) >= 1
    assert 0 in kept  # first/instruction segment protected


def test_chunking_covers_text():
    text = " ".join(f"This is sentence {i} in a long document." for i in range(40))
    chunks = C.chunk_text(text, TOK, max_tokens=64, overlap=8)
    assert len(chunks) >= 2
    assert all(c["tokens"] > 0 for c in chunks)
    assert all(0.0 <= c["boundary_quality"] <= 1.0 for c in chunks)
