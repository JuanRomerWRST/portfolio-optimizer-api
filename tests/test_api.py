from pathlib import Path

import numpy as np
import pandas as pd
import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "returns.csv"


def _csv(*rows: str) -> bytes:
    return ("\n".join(rows) + "\n").encode("utf-8")


def _post(client, content: bytes, risk_level: str = "1.0", max_weight: str = "1.0", filename: str = "returns.csv"):
    return client.post(
        "/optimize-portfolio",
        files={"file": (filename, content, "text/csv")},
        data={"risk_level": risk_level, "max_weight": max_weight},
    )


def test_valid_multipart_request_returns_the_contract(client):
    content = _csv(
        "date,AAPL,MSFT,GOOGL",
        "2026-01-01,0.010,0.005,0.001",
        "2026-01-02,-0.004,0.002,0.000",
        "2026-01-03,0.006,0.001,-0.002",
        "2026-01-04,0.003,-0.001,0.004",
    )

    response = _post(client, content, risk_level="1.0", max_weight="0.5")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"optimal_portfolio"}
    weights = body["optimal_portfolio"]
    assert set(weights) == {"AAPL", "MSFT", "GOOGL"}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= weight <= 0.5 + 1e-8 for weight in weights.values())


def test_missing_file_returns_validation_error(client):
    response = client.post(
        "/optimize-portfolio",
        data={"risk_level": "1.0", "max_weight": "0.5"},
    )

    assert response.status_code == 422


def test_invalid_parameters_return_422(client):
    content = _csv("AAPL,MSFT", "0.01,0.02", "-0.01,0.01")

    assert _post(client, content, risk_level="0", max_weight="0.5").status_code == 422
    assert _post(client, content, risk_level="-1", max_weight="0.5").status_code == 422
    assert _post(client, content, risk_level="1", max_weight="0").status_code == 422
    assert _post(client, content, risk_level="1", max_weight="1.2").status_code == 422
    assert _post(client, content, risk_level="abc", max_weight="0.5").status_code == 422


def test_empty_and_malformed_files_return_controlled_errors(client):
    empty = _post(client, b"   \n")
    malformed = _post(client, b"\x00\x01esto-no-es-csv")
    one_row = _post(client, _csv("AAPL,MSFT", "0.01,0.02"))

    assert empty.status_code == 400
    assert "detail" in empty.json()
    assert malformed.status_code == 400
    assert one_row.status_code == 422
    assert "detail" in one_row.json()


def test_infeasible_risk_is_a_clear_422(client):
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(
        {
            "A": rng.normal(0.0, 0.04, 200),
            "B": rng.normal(0.0, 0.05, 200),
        }
    )

    response = _post(client, frame.to_csv(index=False).encode("utf-8"), risk_level="0.01", max_weight="1")

    assert response.status_code == 422
    assert "factible" in response.json()["detail"]


def test_docs_are_available(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/health").status_code == 200
    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    assert "/optimize-portfolio" in spec.json()["paths"]


def test_rejects_an_upload_above_the_size_limit(client, monkeypatch):
    monkeypatch.setattr("app.api.routes.optimizer.MAX_UPLOAD_BYTES", 32)

    response = _post(client, b"a" * 64)

    assert response.status_code == 400
    assert "tamaño máximo" in response.json()["detail"]


def test_shipped_example_accepts_the_exam_parameters(client):
    assert EXAMPLE.is_file()
    response = _post(client, EXAMPLE.read_bytes(), risk_level="1.0", max_weight="0.15")

    assert response.status_code == 200
    weights = response.json()["optimal_portfolio"]
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= weight <= 0.15 + 1e-8 for weight in weights.values())
    assert len(weights) >= 7
