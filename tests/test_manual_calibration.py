"""Elle kalibrasyon (yeni saha / halı saha) testleri — fare gerektirmeyen kısımlar."""
import cv2
import numpy as np

import config
from src.preprocessing.manual_calibration import fit, landmarks, pitch_dims


def test_pitch_dims_and_landmarks():
    p = pitch_dims(40, 25, goal_w=3.0)
    assert p["FIELD_LENGTH_M"] == 40 and p["FIELD_WIDTH_M"] == 25 and p["GOAL_WIDTH_M"] == 3.0
    lm = landmarks(p)
    assert lm["sağ alt köşe"] == (40.0, 25.0)
    assert lm["sol kale üst direk"] == (0.0, 11.0)


def test_fit_recovers_known_homography():
    """Bilinen bir perspektiften üretilen eşleşmelerle homografi geri bulunur (hata ~0)."""
    p = pitch_dims(40, 25)
    lm = landmarks(p)
    F = np.array([lm[k] for k in ("sol üst köşe", "sağ üst köşe", "sağ alt köşe", "sol alt köşe",
                                   "orta nokta", "sol penaltı noktası")], float)
    H_true = np.array([[30.0, 8.0, 200.0], [0.0, 25.0, 150.0], [0.0, 0.01, 1.0]])   # saha -> piksel
    P = cv2.perspectiveTransform(F.reshape(-1, 1, 2), H_true).reshape(-1, 2)
    m = fit(P, F, (1920, 1080), p, "HS_test_1.mp4")
    assert m.reprojection_error_m < 1e-6
    assert np.allclose(m.to_image(np.array([[20.0, 12.5]])), cv2.perspectiveTransform(
        np.array([[[20.0, 12.5]]]), H_true).reshape(-1, 2), atol=1e-3)
    assert m.meta["pitch"]["FIELD_LENGTH_M"] == 40


def test_video_source_applies_pitch_from_calibration(tmp_path, monkeypatch):
    """HS_ videosu açılınca saha ölçüsü o videonun kalibrasyon dosyasından gelir; başka video standart."""
    from src.preprocessing.video_source import VideoSource

    monkeypatch.setattr(config, "CALIBRATION_DIR", tmp_path)
    video = tmp_path / "HS_deneme_1.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for _ in range(5):
        w.write(np.zeros((180, 320, 3), np.uint8))
    w.release()
    p = pitch_dims(42, 26)
    src = VideoSource(video)
    assert src.camera.name == "genel"
    m = fit(np.array([[10, 10], [300, 10], [300, 170], [10, 170]], float),
            np.array([[0, 0], [42, 0], [42, 26], [0, 26]], float), (320, 180), p, video.name)
    m.save(src.homography_file)
    try:
        VideoSource(video)
        assert config.FIELD_LENGTH_M == 42 and config.FIELD_WIDTH_M == 26
    finally:
        config.apply_pitch(None)
    assert config.FIELD_LENGTH_M == 105


def _synthetic_fisheye(f=650.0, k=(0.08, -0.02)):
    """Bilinen balıkgözü lens + perspektif ile 40x25 m sahanın görüntüsü (1920x1080)."""
    p = pitch_dims(40, 25, goal_w=3.0)
    Hu = cv2.getPerspectiveTransform(np.float32([[0, 0], [40, 0], [40, 25], [0, 25]]),
                                     np.float32([[500, 250], [1500, 300], [1800, 950], [100, 900]]))
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1]], float)
    D = np.array([k[0], k[1], 0, 0], float).reshape(4, 1)

    def project(F):
        u = cv2.perspectiveTransform(np.asarray(F, float).reshape(-1, 1, 2), Hu).reshape(-1, 2)
        n = (u - [960, 540]) / f
        return cv2.fisheye.distortPoints(n.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    return p, project


def test_fisheye_lens_is_recovered_from_points_and_lines():
    from src.preprocessing.manual_calibration import field_lines

    p, project = _synthetic_fisheye()
    lm = landmarks(p)
    names = ["sol üst köşe", "sağ üst köşe", "sağ alt köşe", "sol alt köşe", "orta çizgi üst", "orta çizgi alt",
             "orta nokta", "sol penaltı noktası", "sağ penaltı noktası"]
    F = np.array([lm[n] for n in names])
    P = project(F)
    lines = field_lines(p)
    line_pts = []
    for nm in ("üst kenar çizgisi", "alt kenar çizgisi", "sol kale çizgisi", "sağ kale çizgisi"):
        a, v = lines[nm]
        t = np.linspace(3, (40 if a == 1 else 25) - 3, 8)
        pts = np.c_[t, np.full_like(t, v)] if a == 1 else np.c_[np.full_like(t, v), t]
        line_pts.append((a, v, project(pts)))
    flat = fit(P, F, (1920, 1080), p, lens=False)
    m = fit(P, F, (1920, 1080), p, line_pts=line_pts)
    assert m.meta.get("lens") is not None
    assert m.reprojection_error_m < 0.05                    # lensli model noktaları cm doğrulukta oturtuyor
    test = np.array([[10.0, 5.0], [33.0, 20.0], [20.0, 12.5], [2.0, 23.0]])   # eşleşmede kullanılmayan noktalar
    flat_err = np.hypot(*(flat.to_field(project(test)) - test).T).max()
    lens_err = np.hypot(*(m.to_field(project(test)) - test).T).max()
    assert flat_err > 0.5                                   # düz homografi bükülmeyi açıklayamıyor
    assert lens_err < 0.1
    px = project(test)
    assert np.abs(m.to_image(m.to_field(px)) - px).max() < 0.5    # gidiş-dönüş tutarlı


def test_lens_model_scaled_matches_full_resolution():
    p, project = _synthetic_fisheye()
    lm = landmarks(p)
    F = np.array(list(lm.values()))
    m = fit(project(F), F, (1920, 1080), p, lens=True)
    q = project(np.array([[12.0, 7.0], [30.0, 18.0]]))
    half = m.scaled(0.5)
    assert np.allclose(half.to_field(q * 0.5), m.to_field(q), atol=1e-6)
    assert np.allclose(half.to_image(m.to_field(q)), q * 0.5, atol=1e-3)


def test_ensure_calibration_asks_dims_once(tmp_path, monkeypatch):
    """Yeni video: ölçüler sorulur, kalibrasyon aracı açılır; kalibre edilmiş video için hiçbir şey sorulmaz."""
    import src.preprocessing.manual_calibration as mc

    monkeypatch.setattr(config, "CALIBRATION_DIR", tmp_path)
    video = tmp_path / "yeni_mac.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for _ in range(5):
        w.write(np.zeros((180, 320, 3), np.uint8))
    w.release()
    seen = {}

    def fake_calibrate(v, pitch, frame):
        seen["pitch"] = pitch
        m = fit(np.array([[10, 10], [300, 10], [300, 170], [10, 170]], float),
                np.array([[0, 0], [pitch["FIELD_LENGTH_M"], 0], [pitch["FIELD_LENGTH_M"], pitch["FIELD_WIDTH_M"]],
                          [0, pitch["FIELD_WIDTH_M"]]], float), (320, 180), pitch, v.name)
        from src.preprocessing.video_source import VideoSource
        m.save(VideoSource(v).homography_file)

    monkeypatch.setattr(mc, "calibrate_video", fake_calibrate)
    answers = iter(["42", "", "3,5", "8", ""])            # uzunluk 42, genişlik varsayılan (25), kale 3.5,
                                                          # ceza sahası derinliği 8, genişliği tahmin
    try:
        assert mc.ensure_calibration(video, ask=lambda _: next(answers)) is True
        assert seen["pitch"]["FIELD_LENGTH_M"] == 42 and seen["pitch"]["FIELD_WIDTH_M"] == 25
        assert seen["pitch"]["GOAL_WIDTH_M"] == 3.5
        assert seen["pitch"]["PENALTY_AREA_DEPTH_M"] == 8 and seen["pitch"]["PENALTY_AREA_WIDTH_M"] > 0
        assert mc.ensure_calibration(video, ask=lambda _: 1 / 0) is False   # ikinci kez sorulmaz
    finally:
        config.apply_pitch(None)
