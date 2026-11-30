"""API contract tests with a tiny fitted pipeline."""

from pathlib import Path

from fastapi.testclient import TestClient

from reviewlens.api import create_app


def test_health_and_model_info(artifact_paths: tuple[Path, Path]) -> None:
    with TestClient(create_app(*artifact_paths)) as client:
        health = client.get("/health")
        model_info = client.get("/model-info")
    assert health.status_code == 200
    assert health.json() == {"status": "ready", "model_loaded": True}
    assert model_info.status_code == 200
    assert "training_data_sha256" not in model_info.json()


def test_single_and_batch_prediction(artifact_paths: tuple[Path, Path]) -> None:
    with TestClient(create_app(*artifact_paths)) as client:
        single = client.post("/api/v1/predict", json={"text": "Payment failed and support did not reply."})
        batch = client.post(
            "/api/v1/predict",
            json={
                "reviews": [
                    {"text": "The app is easy to use."},
                    {"text": "Login keeps failing.", "thumbs_up_count": 3},
                ]
            },
        )
    assert single.status_code == 200
    assert len(single.json()["results"]) == 1
    assert batch.status_code == 200
    assert len(batch.json()["results"]) == 2


def test_csv_analysis(artifact_paths: tuple[Path, Path]) -> None:
    fixture = Path(__file__).parent / "fixtures" / "reviews_example.csv"
    with TestClient(create_app(*artifact_paths)) as client:
        response = client.post(
            "/api/v1/analyse",
            files={"file": (fixture.name, fixture.read_bytes(), "text/csv")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["sentiment_summary"]["total_reviews"] == 3
    assert len(payload["results"]) == 3


def test_csv_requires_text_column(artifact_paths: tuple[Path, Path]) -> None:
    with TestClient(create_app(*artifact_paths)) as client:
        response = client.post(
            "/api/v1/analyse",
            files={"file": ("bad.csv", b"review\nmissing schema", "text/csv")},
        )
    assert response.status_code == 422
    assert "text" in response.json()["detail"]


def test_csv_rejects_fractional_thumbs_up_count(artifact_paths: tuple[Path, Path]) -> None:
    with TestClient(create_app(*artifact_paths)) as client:
        response = client.post(
            "/api/v1/analyse",
            files={"file": ("bad.csv", b"text,thumbs_up_count\nExample review,2.5", "text/csv")},
        )
    assert response.status_code == 422
    assert "thumbs_up_count" in response.json()["detail"]
