import pytest
from fastapi.testclient import TestClient
from src.api.app import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert set(body["loaded_backends"]) == {"pytorch", "onnx_fp32", "onnx_int8"}
    assert body["context_size"] == 256


@pytest.mark.parametrize("backend", ["pytorch", "onnx_fp32", "onnx_int8"])
def test_inspect_happy_path(client: TestClient, backend: str) -> None:
    resp = client.post(
        "/inspect",
        json={"text": "This movie was genuinely great!", "backend": backend},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == backend
    assert body["seq_len"] == len(body["tokens"]) > 0
    assert len(body["logits"]) == 2
    assert len(body["probabilities"]) == 2
    assert body["predicted_label"] in {"negative", "positive"}
    assert len(body["attentions"]) == 2  # n_blocks
    assert len(body["attentions"][0]) == 4  # n_heads
    assert set(body["timings_ms"].keys()) == {
        "tokenize_ms",
        "forward_ms",
        "postprocess_ms",
        "total_ms",
    }


def test_inspect_rejects_bad_backend(client: TestClient) -> None:
    resp = client.post(
        "/inspect",
        json={"text": "great film", "backend": "tensorrt"},
    )
    assert resp.status_code == 422


def test_inspect_rejects_oversized_text(client: TestClient) -> None:
    resp = client.post(
        "/inspect",
        json={"text": "a" * 2001, "backend": "onnx_fp32"},
    )
    assert resp.status_code == 422


def test_inspect_rejects_empty_after_preprocess(client: TestClient) -> None:
    resp = client.post(
        "/inspect",
        json={"text": "   <br />   ", "backend": "onnx_fp32"},
    )
    assert resp.status_code == 400


def test_benchmark_happy_path(client: TestClient) -> None:
    resp = client.post(
        "/benchmark",
        json={
            "seq_lengths": [16, 64],
            "backends": ["pytorch", "onnx_fp32", "onnx_int8"],
            "warmup_runs": 2,
            "measure_runs": 5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 6
    for row in body["results"]:
        assert row["p50_ms"] >= 0.0
        assert row["p95_ms"] >= row["p50_ms"]


def test_benchmark_rejects_seq_len_over_context_size(client: TestClient) -> None:
    resp = client.post(
        "/benchmark",
        json={"seq_lengths": [512], "backends": ["onnx_fp32"]},
    )
    assert resp.status_code == 400


def test_benchmark_rejects_too_many_runs(client: TestClient) -> None:
    resp = client.post(
        "/benchmark",
        json={"seq_lengths": [16], "backends": ["onnx_fp32"], "measure_runs": 500},
    )
    assert resp.status_code == 422
