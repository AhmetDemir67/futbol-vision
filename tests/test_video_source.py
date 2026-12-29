"""Görüntü sabitleme ve kamera profili testleri (sentetik video ile)."""
import cv2
import numpy as np
import pytest

from cameras import DRONE, WIDE, camera_for_video, GENEL
from src.preprocessing.frame_utils import VideoWriter
from src.preprocessing.video_source import apply_affine, compute_stabilization

W, H = 640, 360


def _textured_scene(seed=0):
    """ORB'un yakalayabileceği dokulu bir sahne (rastgele dikdörtgenler + gürültü)."""
    rng = np.random.default_rng(seed)
    img = np.full((H * 2, W * 2, 3), (60, 120, 60), np.uint8)
    for _ in range(400):
        x, y = rng.integers(0, W * 2 - 30, 2)
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(5, 30)), int(y + rng.integers(5, 30))), c, -1)
    return img


def _shifted_frames():
    """Kamera yavaşça kayıp dönüyormuş gibi kareler; bilinen gerçek dönüşümlerle."""
    scene = _textured_scene()
    frames, truths = [], []
    for i in range(12):
        dx, dy, ang = 2.0 * i, -1.5 * i, 0.08 * i
        M = cv2.getRotationMatrix2D((W, H), ang, 1.0)
        M[:, 2] += (dx, dy)
        warped = cv2.warpAffine(scene, M, (W * 2, H * 2))
        frames.append(warped[H // 2:H // 2 + H, W // 2:W // 2 + W].copy())
        truths.append((dx, dy, ang))
    return frames, truths


def test_stabilization_recovers_camera_motion(tmp_path):
    frames, truths = _shifted_frames()
    path = tmp_path / "moving.mp4"
    with VideoWriter(path, fps=10) as w:
        for f in frames:
            w.write(f)
    T = compute_stabilization(path, progress=False)
    assert T.shape == (len(frames), 2, 3)
    # Referans karedeki bir nokta, i. karede kamera hareketiyle kaymış olarak görünür;
    # sabitleme dönüşümü onu referanstaki yerine geri götürmeli.
    ref_pt = np.array([[W / 2, H / 2]])
    for i in (5, 11):
        dx, dy, ang = truths[i]
        M = cv2.getRotationMatrix2D((W, H), ang, 1.0)
        M[:, 2] += (dx, dy)
        seen = apply_affine(M, ref_pt + [W / 2, H / 2]) - [W / 2, H / 2]   # i. karedeki konum
        back = apply_affine(T[i], seen)
        assert np.linalg.norm(back - ref_pt) < 3.0     # sıkıştırma nedeniyle birkaç px tolerans


@pytest.mark.parametrize("name,cam", [
    ("test_2min_F_20200220_1_0000_0120.mp4", WIDE),
    ("D_20220220_1_0030_0060.mp4", DRONE),
    ("baska_mac.mp4", GENEL),       # SoccerTrack dışı her video: kendi kalibrasyonunu kullanan genel profil
])
def test_camera_from_filename(name, cam):
    assert camera_for_video(name) is cam


def test_camera_overrides():
    import config
    assert DRONE.get("BALL_SEARCH_ABOVE_PX") == 0
    assert WIDE.get("BALL_SEARCH_ABOVE_PX") == config.BALL_SEARCH_ABOVE_PX


def test_clip_reuses_parent_calibration(tmp_path, monkeypatch):
    """halisaha_kamera1_gol03.mp4 -> halisaha_kamera1'in kalibrasyonu (aynı kamera); ilgisiz video kendi dosyasını ister."""
    import cv2
    import numpy as np
    import config
    from src.preprocessing.video_source import VideoSource

    monkeypatch.setattr(config, "CALIBRATION_DIR", tmp_path)
    for name in ("halisaha_kamera1_gol03.mp4", "baska_video.mp4"):
        w = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 36))
        for _ in range(3):
            w.write(np.zeros((36, 64, 3), np.uint8))
        w.release()
    parent = tmp_path / "homography_genel_halisaha_kamera1.json"
    from src.preprocessing.field_detection import FieldModel
    FieldModel(np.eye(3), (64, 36), 0.0, 4, {}).save(parent)
    assert VideoSource(tmp_path / "halisaha_kamera1_gol03.mp4").homography_file == parent
    assert VideoSource(tmp_path / "baska_video.mp4").homography_file.name == "homography_genel_baska_video.json"
