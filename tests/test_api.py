import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


VALID_TASK = {
    "title": "Fix NPE in user service when profile is empty",
    "description": "Steps to reproduce: create user without profile, call GET /users/{id}. "
                   "Expected: 200 with defaults. Actual: NullPointerException.",
    "project": "mesos",
}

BIG_TASK = {
    "title": "Migrate legacy scheduler to new queue",
    "description": "Need to move all cron-based jobs to the new queue system, "
                   "update monitoring dashboards and write migration guide. " * 20,
    "project": "mesos",
}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_ok(client):
    r = client.post("/predict", json=VALID_TASK)
    assert r.status_code == 200
    body = r.json()
    assert body["story_points"] in (1, 2, 3, 5, 8, 13)
    probs = body["probabilities"]
    assert set(probs) == {"1", "2", "3", "5", "8", "13"}
    assert abs(sum(probs.values()) - 1.0) < 0.01


def test_predict_without_description(client):
    r = client.post("/predict", json={"title": "Update README badges"})
    assert r.status_code == 200
    assert r.json()["story_points"] in (1, 2, 3, 5, 8, 13)


def test_predict_empty_title_rejected(client):
    r = client.post("/predict", json={"title": ""})
    assert r.status_code == 422


def test_predict_missing_title_rejected(client):
    r = client.post("/predict", json={"description": "no title here"})
    assert r.status_code == 422


def test_predict_batch_ok(client):
    r = client.post("/predict_batch", json=[VALID_TASK, BIG_TASK])
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 2
    assert body["elapsed_ms"] >= 0


def test_predict_batch_empty(client):
    r = client.post("/predict_batch", json=[])
    assert r.status_code == 422


def test_bigger_task_scores_not_lower(client):
    small = client.post("/predict", json={"title": "Fix typo"}).json()["story_points"]
    big = client.post("/predict", json=BIG_TASK).json()["story_points"]
    assert big >= small
