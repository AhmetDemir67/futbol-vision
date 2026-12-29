"""ball_detector testleri — sentetik saha görüntüsüyle, gerçek veri gerektirmez."""
import cv2
import numpy as np
import pytest

from src.detection.ball_detector import BallDetector, score_features
from src.preprocessing.field_detection import compute_homography

W, H = 1200, 400
GREEN = (40, 110, 40)


def _model():
    """Görüntüyü düzgün bir dikdörtgen sahaya eşleyen basit homografi (10 px = 1 m)."""
    field = np.array([[0, 0], [105, 0], [105, 68], [0, 68]], float)
    img = np.array([[50, 20], [1100, 20], [1100, 700], [50, 700]], float)
    img[:, 1] = img[:, 1] * 0.5 + 20   # dikeyde sıkıştır -> perspektif benzeri
    return compute_homography(img, field, (W, H))


@pytest.fixture
def setup():
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = GREEN
    cv2.line(bg, (50, 200), (1100, 200), (230, 230, 230), 2)   # sabit beyaz saha çizgisi
    det = BallDetector(_model(), bg, scale=1.0)
    return det, bg


def test_finds_isolated_white_ball(setup):
    det, bg = setup
    frame = bg.copy()
    cv2.circle(frame, (600, 300), 4, (235, 235, 235), -1)
    pos = det.detect(frame)
    assert pos is not None and np.hypot(pos[0] - 600, pos[1] - 300) < 3


def test_static_line_is_not_a_ball(setup):
    det, bg = setup
    assert det.detect(bg.copy()) is None   # arka plandaki çizgi hareket etmediği için aday değil


def test_ball_beats_elongated_white_blob(setup):
    det, bg = setup
    frame = bg.copy()
    cv2.circle(frame, (400, 300), 4, (235, 235, 235), -1)
    cv2.rectangle(frame, (800, 280), (803, 310), (235, 235, 235), -1)   # ince uzun beyaz nesne
    pos = det.detect(frame)
    assert pos is not None and np.hypot(pos[0] - 400, pos[1] - 300) < 3


def test_isolated_ball_beats_blob_on_player(setup):
    det, bg = setup
    frame = bg.copy()
    cv2.circle(frame, (400, 300), 4, (235, 235, 235), -1)
    cv2.rectangle(frame, (790, 260), (812, 320), (150, 60, 20), -1)    # mavi formalı oyuncu
    cv2.circle(frame, (800, 300), 4, (235, 235, 235), -1)               # oyuncunun üstünde beyaz leke
    cands = det.detect_candidates(frame)
    assert np.hypot(cands[0].x - 400, cands[0].y - 300) < 3


def test_green_object_ignored(setup):
    det, bg = setup
    frame = bg.copy()
    cv2.circle(frame, (600, 300), 4, (20, 200, 20), -1)   # doygun yeşil: top değil
    assert det.detect(frame) is None


def test_score_features_range():
    f = {"isolation": 1, "roundness": 1, "contrast": 1, "size_fit": 1, "circle": 1, "on_field": 1}
    assert score_features(f) == pytest.approx(1.0)
    assert score_features({k: 0 for k in f}) == pytest.approx(0.0)
