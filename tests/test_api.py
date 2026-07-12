from fastapi.testclient import TestClient

from token_optimizer.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_root_lists_endpoints():
    r = client.get("/")
    assert r.status_code == 200
    assert "/llm/optimize" in r.json()["endpoints"]


def test_optimize_prompt():
    r = client.post("/llm/optimize", json={
        "text": "I would like you to please kindly summarize this document for me, thank you.",
        "input_type": "prompt",
        "model": "gpt-4o",
    })
    assert r.status_code == 200
    body = r.json()
    # structured JSON contract
    for key in ("optimized_prompt", "token_savings", "strategy", "evidence", "features"):
        assert key in body
    assert 0 <= body["token_savings"] <= 100


def test_optimize_conversation():
    r = client.post("/llm/optimize", json={
        "messages": [
            {"role": "user", "content": "Please kindly help me reset my password, thank you so much."},
            {"role": "assistant", "content": "Click 'Forgot Password'."},
        ],
        "input_type": "conversation",
    })
    assert r.status_code == 200
    assert r.json()["optimized_tokens"] <= r.json()["original_tokens"]


def test_analyze_endpoint():
    r = client.post("/llm/analyze", json={
        "text": "Revenue rose. Revenue rose. Costs fell.",
        "input_type": "document",
    })
    assert r.status_code == 200
    body = r.json()
    assert "features" in body and "inefficiency_types" in body
    assert body["cost_label"] in ("Efficient", "Medium-Cost", "High-Cost")


def test_optimize_requires_input():
    r = client.post("/llm/optimize", json={"input_type": "prompt"})
    assert r.status_code == 422
