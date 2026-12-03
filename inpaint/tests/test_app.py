"""Tests for the Flask routes, with an in-memory store instead of MongoDB."""
import base64
import io

import numpy as np
import pytest
from PIL import Image

import app as flask_app


class MemoryStorage:
    images = {}

    def save_image(self, image):
        key = str(len(self.images))
        self.images[key] = image.copy()
        return key

    def get_image_by_id(self, image_id):
        return self.images[image_id]

    def save_mask_and_result(self, image_id, step_id, mask, result):
        return 'saved'


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)
    return buffer


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(flask_app, 'Storage', MemoryStorage)
    flask_app.setup_app(model_state_dict=None)   # no model: holes are filled white
    flask_app.app.config['TESTING'] = True
    return flask_app.app.test_client()


def test_home_page_loads(client):
    assert client.get('/').status_code == 200


def test_upload_then_mask_returns_a_restored_image(client):
    face = Image.new('RGB', (300, 300), (120, 80, 60))
    uploaded = client.post('/add_image', data={'image': (png_bytes(face), 'face.png')})
    image_id = uploaded.get_json()['image_id']

    mask = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
    mask.paste((255, 255, 255, 255), (64, 64, 128, 128))   # painted square = hole
    response = client.post('/apply_mask', data={
        'image_id': image_id, 'step_id': '1', 'mask': (png_bytes(mask), 'mask.png')
    })
    body = response.get_json()

    assert response.status_code == 200
    assert body['mask_coverage'] == pytest.approx(0.0625)   # 64*64 / 256*256
    result = Image.open(io.BytesIO(base64.b64decode(body['result'].split(',')[1])))
    pixels = np.asarray(result)
    assert pixels.shape == (256, 256, 3)
    assert pixels[96, 96].tolist() == [255, 255, 255]       # hole filled
    assert pixels[10, 10].tolist() == [120, 80, 60]         # rest unchanged


def test_detect_face_returns_regions(client):
    image = Image.new('RGB', (256, 256))
    response = client.post('/detect_face', data={'image': (png_bytes(image), 'x.png')})
    assert 'mouth' in response.get_json()['faces'][0]['regions']
