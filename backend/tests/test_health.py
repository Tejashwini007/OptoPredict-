from fastapi.testclient import TestClient
import app.main as main_module


def test_health(monkeypatch):
    monkeypatch.setattr(main_module, "init_db", lambda: None)

    with TestClient(main_module.app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"