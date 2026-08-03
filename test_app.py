import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


class TestHealth:
    def test_health(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model"] == "deepseek-v4-flash"
        assert "features" in data
        assert "date-support" in data["features"]
        assert "history" in data["features"]
        assert "progress" in data["features"]

    def test_docs_disabled(self):
        resp = client.get("/docs")
        assert resp.status_code == 404

    def test_redoc_disabled(self):
        resp = client.get("/redoc")
        assert resp.status_code == 404


class TestAnalyzeValidation:
    def test_no_text(self):
        resp = client.post("/analyze", data={"text": ""})
        assert resp.status_code == 400
        assert "No text entries provided" in resp.json()["detail"]

    def test_empty_text(self):
        resp = client.post("/analyze", data={"text": "   \n  \n  "})
        assert resp.status_code == 400
        assert "No text entries provided" in resp.json()["detail"]

    def test_too_many_entries(self):
        text = "\n".join([f"Entry {i}" for i in range(501)])
        resp = client.post("/analyze", data={"text": text})
        assert resp.status_code == 400
        assert "Maximum 500 entries allowed" in resp.json()["detail"]


class TestExport:
    def test_export_csv(self):
        results = [
            {"text": "Great product", "sentiment": "positive", "confidence": 95, "key_phrases": ["great product"], "date": "2024-01-15"},
            {"text": "Terrible service", "sentiment": "negative", "confidence": 90, "key_phrases": ["terrible service"], "date": "2024-01-16"},
        ]
        import json
        resp = client.get("/export", params={"results": json.dumps(results)})
        assert resp.status_code == 200
        assert "text/csv" in resp.headers.get("content-type", "")
        body = resp.text
        assert "Text" in body
        assert "Sentiment" in body
        assert "Confidence" in body
        assert "Key Phrases" in body
        assert "Date" in body
        assert "Great product" in body
        assert "positive" in body
        assert "2024-01-15" in body

    def test_export_no_date(self):
        results = [
            {"text": "Okay", "sentiment": "neutral", "confidence": 50, "key_phrases": [], "date": None},
        ]
        import json
        resp = client.get("/export", params={"results": json.dumps(results)})
        assert resp.status_code == 200
        assert "neutral" in resp.text


class TestFrontend:
    def test_index_page(self):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Sentiment Analysis Dashboard" in resp.text
        assert "date-input" in resp.text
        assert "progress-container" in resp.text
        assert "history-list" in resp.text
        assert "time-chart" in resp.text
        assert "Sentiment Over Time" in resp.text

    def test_chartjs_loaded(self):
        resp = client.get("/")
        assert "chart.js" in resp.text.lower()

    def test_history_functions(self):
        resp = client.get("/")
        assert "saveToHistory" in resp.text
        assert "renderHistory" in resp.text
        assert "loadHistory" in resp.text
        assert "deleteHistory" in resp.text

    def test_progress_functions(self):
        resp = client.get("/")
        assert "showProgress" in resp.text
        assert "completeProgress" in resp.text