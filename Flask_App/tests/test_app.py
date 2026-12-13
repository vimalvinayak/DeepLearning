"""Automatic checks for the app. Run from the Flask_App folder:  py -3.11 -m pytest"""
import io

import pytest
from PIL import Image

import config
from app import app as flask_app
from services import house_service


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def typical_house() -> dict:
    return {f.name: str(f.example) for f in config.HOUSE_FEATURES}


def png_upload(name="photo.png"):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 90, 200)).save(buffer, format="PNG")
    buffer.seek(0)
    return {"image": (buffer, name)}


# ---- Pages ----
def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_home_page_shows_both_tabs(client):
    html = client.get("/").get_data(as_text=True)
    assert "Image classifier" in html and "House price" in html


# ---- House price ----
def test_house_prediction_works(client):
    response = client.post("/predict/house", data=typical_house())
    assert response.status_code == 200
    assert "Estimated price" in response.get_data(as_text=True)


def test_house_rejects_text(client):
    response = client.post("/predict/house", data=typical_house() | {"RM": "abc"})
    assert response.status_code == 400
    assert "must be a number" in response.get_data(as_text=True)


def test_house_rejects_missing_value(client):
    data = typical_house()
    del data["LSTAT"]
    assert client.post("/predict/house", data=data).status_code == 400


def test_known_house_gives_sensible_price():
    """Model sanity check: a test-set house worth $7,200 (high crime, poor area) should stay cheap."""
    house = {"CRIM": 18.0846, "ZN": 0, "INDUS": 18.1, "CHAS": 0, "NOX": 0.679, "RM": 6.434,
             "AGE": 100, "DIS": 1.8347, "RAD": 24, "TAX": 666, "PTRATIO": 20.2, "LSTAT": 29.05}
    assert 4_000 < house_service.predict_price(house) < 12_000


# ---- Image classifier ----
def test_image_prediction_works(client):
    response = client.post("/predict/image", data=png_upload(), content_type="multipart/form-data")
    assert response.status_code == 200
    assert 'class="answer"' in response.get_data(as_text=True)


def test_image_rejects_wrong_file_type(client):
    data = {"image": (io.BytesIO(b"hello"), "notes.txt")}
    response = client.post("/predict/image", data=data, content_type="multipart/form-data")
    assert response.status_code == 400


def test_image_rejects_broken_image(client):
    data = {"image": (io.BytesIO(b"not really a picture"), "fake.png")}
    response = client.post("/predict/image", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "could not be read" in response.get_data(as_text=True)
