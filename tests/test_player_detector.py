"""player_detector testleri — sentetik saha ile, gerçek veri gerektirmez."""
import cv2
import numpy as np
import pytest

from src.detection.player_detector import TEAM_OTHER, PlayerDetector, TeamClassifier
from src.preprocessing.field_detection import compute_homography

W, H = 1200, 600
GREEN = (40, 110, 40)
BLUE = (160, 60, 20)       # BGR
WHITE = (230, 230, 230)


def _model():
    """Düz sahaya bakan basit homografi: 10 px = 1 m."""
    field = np.array([[0, 0], [105, 0], [105, 55], [0, 55]], float)
    img = np.array([[25, 25], [1075, 25], [1075, 575], [25, 575]], float)
    return compute_homography(img, field, (W, H))


def _player(img, foot_x, foot_y, color, h=18, w=9):
    """
    Yan açıdan görülen oyuncu silueti: baş, gövde (forma rengi), iki koyu bacak.
    Gerçek siluetler gibi kutusunun ancak ~%50'sini doldurur.
    """
    cv2.circle(img, (foot_x, foot_y - h + 2), 2, (40, 60, 90), -1)                               # baş
    cv2.rectangle(img, (foot_x - w // 2 + 1, foot_y - h + 4), (foot_x + w // 2 - 1, foot_y - h // 2), color, -1)
    cv2.line(img, (foot_x - 1, foot_y - h // 2), (foot_x - w // 2, foot_y), (30, 30, 30), 2)    # bacaklar
    cv2.line(img, (foot_x + 1, foot_y - h // 2), (foot_x + w // 2, foot_y), (30, 30, 30), 2)


@pytest.fixture
def setup():
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = GREEN
    return PlayerDetector(_model(), bg, scale=1.0), bg


def test_detects_isolated_players_with_foot_anchor(setup):
    det, bg = setup
    frame = bg.copy()
    feet = [(200, 300), (500, 200), (800, 450)]
    for fx, fy in feet:
        _player(frame, fx, fy, BLUE)
    found = det.detect(frame)
    assert len(found) == 3
    for fx, fy in feet:
        assert min(np.hypot(d.x - fx, d.y - fy) for d in found) < 3


def test_small_noise_is_not_a_player(setup):
    det, bg = setup
    frame = bg.copy()
    cv2.circle(frame, (600, 300), 2, WHITE, -1)    # top / gürültü boyutunda
    assert det.detect(frame) == []


def test_merged_players_are_split(setup):
    det, bg = setup
    frame = bg.copy()
    _player(frame, 400, 300, BLUE)
    _player(frame, 408, 300, WHITE)                # yan yana yapışık
    _player(frame, 416, 300, BLUE)
    assert len(det.detect(frame)) == 3


def test_torso_color_is_jersey_not_legs(setup):
    det, bg = setup
    frame = bg.copy()
    _player(frame, 400, 300, WHITE)
    d = det.detect(frame)[0]
    assert d.color[0] > 200         # Lab L: beyaz forma, koyu bacak değil


def test_team_classifier_separates_two_kits_and_flags_outlier():
    rng = np.random.default_rng(0)
    blue = rng.normal([60, 150, 90], 2, (60, 3))      # Lab benzeri
    white = rng.normal([230, 128, 128], 2, (60, 3))
    keeper = rng.normal([180, 110, 200], 2, (3, 3))   # sarı kaleci
    ref = rng.normal([20, 128, 128], 2, (2, 3))       # siyah hakem
    colors = np.vstack([blue, white, keeper, ref])
    teams = TeamClassifier().fit(colors).predict(colors)
    assert len(set(teams[:60])) == 1 and len(set(teams[60:120])) == 1
    assert teams[0] != teams[60] and TEAM_OTHER not in (teams[0], teams[60])
    assert (teams[120:] == TEAM_OTHER).all()


def test_roi_extends_up_by_player_height():
    """Saha maskesi üst kenarda oyuncu boyu kadar yukarı uzar (uzak kenarda gövde kesilmesin)."""
    from src.detection.player_detector import PlayerDetector
    roi = np.zeros((100, 4), np.uint8)
    roi[50:, :] = 255
    ppm = np.full((100, 4), 10.0, np.float32)          # 1 m = 10 px
    out = PlayerDetector._extend_up(roi, ppm, 2.0)      # 2 m -> 20 px
    assert out[30:50].all() and not out[:30].any()
