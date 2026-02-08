from fastapi.testclient import TestClient
import pytest
from app.main import app

client = TestClient(app)


def test_root():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data
    assert data["model_loaded"] is True


def test_sentiment_positive():
    """Test positive sentiment analysis."""
    response = client.post(
        "/api/v1/sentiment",
        json={"text": "I love this product! It's amazing!"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "POSITIVE"
    assert data["confidence"] > 0.9
    assert "scores" in data
    assert "processing_time_ms" in data


def test_sentiment_negative():
    """Test negative sentiment analysis."""
    response = client.post(
        "/api/v1/sentiment",
        json={"text": "This is terrible. Worst experience ever."}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "NEGATIVE"
    assert data["confidence"] > 0.9


def test_empty_text():
    """Test validation for empty text."""
    response = client.post(
        "/api/v1/sentiment",
        json={"text": "   "}
    )
    assert response.status_code == 422  # Validation error


def test_caching():
    """Test that caching works."""
    text = "This is a test for caching functionality."
    
    # First request
    response1 = client.post("/api/v1/sentiment", json={"text": text})
    assert response1.status_code == 200
    assert response1.json()["cached"] is False
    
    # Second request (should be cached)
    response2 = client.post("/api/v1/sentiment", json={"text": text})
    assert response2.status_code == 200
    assert response2.json()["cached"] is True
    assert response2.json()["sentiment"] == response1.json()["sentiment"]


def test_long_text():
    """Test with longer text."""
    long_text = "This is a great product. " * 50
    response = client.post("/api/v1/sentiment", json={"text": long_text})
    assert response.status_code == 200
    assert "sentiment" in response.json()