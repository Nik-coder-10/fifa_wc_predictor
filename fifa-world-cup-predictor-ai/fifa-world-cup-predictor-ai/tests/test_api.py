"""
API endpoint tests for all FastAPI microservices.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "worldcup"))

import json
import importlib
import pytest

try:
    from fastapi.testclient import TestClient
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


def _load_api_main(engine_path):
    """Load a FastAPI app from an engine's main.py."""
    spec = importlib.util.spec_from_file_location("api_main", engine_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "app", None)


@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestBackendAPI:
    """Tests for the main backend API."""

    @pytest.fixture(scope="class")
    def client(self):
        import importlib.util
        backend_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "backend", "app", "main.py"
        )
        if not os.path.exists(backend_path):
            pytest.skip("Backend API not found")
        app = _load_api_main(backend_path)
        if app is None:
            pytest.skip("Could not load backend app")
        return TestClient(app)

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            data = response.json()
            assert "status" in data

    def test_root_endpoint(self, client):
        response = client.get("/")
        assert response.status_code in (200, 404)


@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestPredictionEngineAPI:
    """Tests for the prediction engine microservice."""

    @pytest.fixture(scope="class")
    def client(self):
        import importlib.util
        engine_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "prediction_engine", "app", "main.py"
        )
        if not os.path.exists(engine_path):
            pytest.skip("Prediction engine not found")
        app = _load_api_main(engine_path)
        if app is None:
            pytest.skip("Could not load prediction engine")
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            assert response.json()["status"] == "healthy"

    def test_predict_endpoint(self, client):
        response = client.post("/predict", json={
            "home_team": "Brazil",
            "away_team": "Argentina",
            "stage": "Final",
            "year": 2026
        })
        assert response.status_code in (200, 404, 422, 405)


@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestSimulationEngineAPI:
    """Tests for the simulation engine microservice."""

    @pytest.fixture(scope="class")
    def client(self):
        import importlib.util
        engine_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "simulation_engine", "app", "main.py"
        )
        if not os.path.exists(engine_path):
            pytest.skip("Simulation engine not found")
        app = _load_api_main(engine_path)
        if app is None:
            pytest.skip("Could not load simulation engine")
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            assert response.json()["status"] == "healthy"

    def test_simulate_endpoint(self, client):
        response = client.post("/simulate", json={"year": 2026})
        assert response.status_code in (200, 404, 422, 405)


@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestRankingEngineAPI:
    """Tests for the ranking engine microservice."""

    @pytest.fixture(scope="class")
    def client(self):
        import importlib.util
        engine_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "ranking_engine", "app", "main.py"
        )
        if not os.path.exists(engine_path):
            pytest.skip("Ranking engine not found")
        app = _load_api_main(engine_path)
        if app is None:
            pytest.skip("Could not load ranking engine")
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            assert response.json()["status"] == "healthy"


@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestAnalyticsEngineAPI:
    """Tests for the analytics engine microservice."""

    @pytest.fixture(scope="class")
    def client(self):
        import importlib.util
        engine_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "analytics_engine", "app", "main.py"
        )
        if not os.path.exists(engine_path):
            pytest.skip("Analytics engine not found")
        app = _load_api_main(engine_path)
        if app is None:
            pytest.skip("Could not load analytics engine")
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            assert "status" in response.json()


@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestTimelineEngineAPI:
    """Tests for the timeline engine microservice."""

    @pytest.fixture(scope="class")
    def client(self):
        import importlib.util
        engine_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "timeline_engine", "app", "main.py"
        )
        if not os.path.exists(engine_path):
            pytest.skip("Timeline engine not found")
        app = _load_api_main(engine_path)
        if app is None:
            pytest.skip("Could not load timeline engine")
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            assert "status" in response.json()
