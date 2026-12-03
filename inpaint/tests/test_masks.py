"""Tests for the QuickDraw training masks and face regions."""
import json

import numpy as np

from inpaint.data import _MaskGenerator
from face_detect import FACE_REGIONS, detect_faces, generate_region_mask


def make_quickdraw_file(folder):
    strokes = [[[0, 120, 255], [0, 200, 40]], [[30, 30, 220], [250, 10, 10]]]
    with open(folder / 'tiny.ndjson', 'w') as f:
        for _ in range(3):
            f.write(json.dumps({'drawing': strokes}) + '\n')


def test_mask_generator_is_repeatable_with_a_seed(tmp_path):
    make_quickdraw_file(tmp_path)
    generator = _MaskGenerator(str(tmp_path))
    first = generator((256, 256), seed=7)
    again = generator((256, 256), seed=7)

    assert first.shape == (256, 256)
    assert set(np.unique(first)) <= {0.0, 1.0}
    assert 0 < (first == 0).mean() < 1      # some hole, some visible
    assert np.array_equal(first, again)


def test_detect_faces_returns_all_eight_regions():
    blank = np.zeros((256, 256, 3), dtype=np.uint8)   # no face -> centred default
    faces = detect_faces(blank)
    assert len(faces) == 1
    assert set(faces[0]['regions']) == set(FACE_REGIONS)


def test_region_mask_only_covers_the_chosen_region():
    face = detect_faces(np.zeros((256, 256, 3), dtype=np.uint8))[0]
    mask = generate_region_mask((256, 256), ['mouth'], face)
    mouth = face['regions']['mouth']
    cy = int((mouth['y'] + mouth['h'] / 2) * 256)
    cx = int((mouth['x'] + mouth['w'] / 2) * 256)

    assert mask[cy, cx] == 0           # centre of the mouth is a hole
    assert mask[5, 5] == 1             # a corner is untouched
