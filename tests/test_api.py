# --------------------------------------------------
# TEST ROOT ENDPOINT
# --------------------------------------------------
#
# Verifies the API is running and returns the
# expected response from the home endpoint.
#

from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Titanic AI API is running"
    }