"""field_detection testleri — sentetik homografi ile, gerçek veri gerektirmez."""
import cv2
import numpy as np
import pytest

import config
from cameras import DRONE, WIDE
from src.preprocessing.field_detection import (
    FieldModel,
    compute_homography,
    grass_mask,
    load_keypoints,
    pitch_polylines,
)

# Bilinen bir "gerçek" homografi: saha (m) -> görüntü (px)
H_TRUE_FIELD_TO_IMG = np.array([[40.0, -8.0, 300.0],
                                [0.0, 6.0, 200.0],
                                [0.0, -0.004, 1.0]])
IMG_SIZE = (4800, 800)


def _project(H, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def _field_points():
    xs, ys = np.meshgrid([0, 16.5, 52.5, 88.5, 105], [0, 13.84, 34, 54.16, 68])
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float)


def test_homography_recovers_known_mapping():
    fp = _field_points()
    ip = _project(H_TRUE_FIELD_TO_IMG, fp)
    model = compute_homography(ip, fp, IMG_SIZE)
    assert model.reprojection_error_m < 1e-4
    assert np.allclose(model.to_image(fp), ip, atol=1e-4)


def test_ransac_rejects_outliers():
    fp = _field_points()
    ip = _project(H_TRUE_FIELD_TO_IMG, fp)
    ip[3] += (80, 0)   # hatalı etiketlenmiş iki nokta
    ip[10] += (0, -60)
    model = compute_homography(ip, fp, IMG_SIZE)
    assert model.num_inliers == len(fp) - 2
    assert model.reprojection_error_m < 1e-3


def test_four_points_uses_perspective_transform():
    fp = np.array([[0, 0], [105, 0], [105, 68], [0, 68]], float)
    ip = _project(H_TRUE_FIELD_TO_IMG, fp)
    model = compute_homography(ip, fp, IMG_SIZE)
    assert model.meta["method"] == "getPerspectiveTransform"
    assert np.allclose(model.to_field(ip), fp, atol=1e-3)


def test_too_few_points():
    with pytest.raises(ValueError):
        compute_homography(np.zeros((3, 2)), np.zeros((3, 2)), IMG_SIZE)


def test_scaled_model_consistent():
    fp = _field_points()
    ip = _project(H_TRUE_FIELD_TO_IMG, fp)
    model = compute_homography(ip, fp, IMG_SIZE)
    half = model.scaled(0.5)
    assert half.image_size == (2400, 400)
    assert np.allclose(half.to_field(ip * 0.5), fp, atol=1e-4)


def test_is_on_field_and_save_load(tmp_path):
    fp = _field_points()
    model = compute_homography(_project(H_TRUE_FIELD_TO_IMG, fp), fp, IMG_SIZE)
    pts = model.to_image(np.array([[50, 30], [-5, 30], [50, 75]], float))
    assert model.is_on_field(pts).tolist() == [True, False, False]
    assert model.is_on_field(pts, margin_m=8).tolist() == [True, True, True]

    path = model.save(tmp_path / "h.json")
    loaded = FieldModel.load(path)
    assert np.allclose(loaded.H, model.H) and loaded.image_size == IMG_SIZE


def test_pitch_template_within_field():
    for pl in pitch_polylines():
        assert pl[:, 0].min() >= -1e-9 and pl[:, 0].max() <= config.FIELD_LENGTH_M + 1e-9
        assert pl[:, 1].min() >= -1e-9 and pl[:, 1].max() <= config.FIELD_WIDTH_M + 1e-9


def test_grass_mask_keeps_largest_green_region():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = (200, 200, 200)                    # gri arka plan
    img[50:190, 20:280] = (40, 120, 40)         # büyük yeşil saha (BGR)
    img[5:25, 5:25] = (40, 120, 40)             # küçük yeşil leke (ağaç vb.)
    m = grass_mask(img)
    assert m[120, 150] == 255
    assert m[15, 15] == 0


@pytest.mark.parametrize("cam,size", [(WIDE, (6500, 1000)), (DRONE, (3840, 2160))])
def test_real_keypoints_fit(cam, size):
    if not cam.keypoints_file.exists():
        pytest.skip("keypoint dosyası yok")
    fp, ip = load_keypoints(cam.keypoints_file)
    model = compute_homography(ip, fp, size)
    assert model.reprojection_error_m < 1.0


def test_apply_pitch_switches_dimensions_and_back():
    """Kamera profili saha ölçüsü verirse (halı saha) çizgiler o ölçüde; vermezse standart 105x68."""
    import config
    from src.preprocessing.field_detection import pitch_polylines

    class HaliSaha:
        overrides = {"FIELD_LENGTH_M": 40.0, "FIELD_WIDTH_M": 25.0, "PENALTY_AREA_DEPTH_M": 6.0,
                     "PENALTY_AREA_WIDTH_M": 12.0, "GOAL_AREA_DEPTH_M": 0.0, "GOAL_AREA_WIDTH_M": 0.0,
                     "CENTER_CIRCLE_R_M": 3.0, "PENALTY_SPOT_M": 6.0, "GOAL_WIDTH_M": 3.0}
    try:
        config.apply_pitch(HaliSaha())
        border = pitch_polylines()[0]
        assert border[:, 0].max() == 40.0 and border[:, 1].max() == 25.0
        assert config.GOAL_WIDTH_M == 3.0
    finally:
        config.apply_pitch(None)
    assert config.FIELD_LENGTH_M == 105.0 and config.FIELD_WIDTH_M == 68.0 and config.GOAL_WIDTH_M == 7.32
    assert pitch_polylines()[0][:, 0].max() == 105.0
