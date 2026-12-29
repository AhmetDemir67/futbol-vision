"""ball_tracker testleri — sentetik top yolu + dikkat dağıtıcı adaylar."""
import numpy as np
import pytest

import config

from src.detection.ball_detector import BallCandidate
from src.tracking.ball_tracker import (
    DETECTED,
    LOST,
    PREDICTED,
    BallKalman,
    select_ball_path,
    track_ball_offline,
    track_ball_online,
)

N = 120


def _true_pos(f):
    """Sabit hızla giden, 60. karede yön değiştiren (vuruş) top."""
    if f < 60:
        return 1000 + 8 * f, 500 + 2 * f
    return 1000 + 8 * 60 - 6 * (f - 60), 620 - 3 * (f - 60)


def _cand(x, y, score):
    return BallCandidate(x, y, 8.0, score, False, True, {})


def _make_candidates(hidden=range(40, 48), seed=0):
    """
    Her karede gerçek top (puan DP eşiği + 0.06) + 4 dikkat dağıtıcı. Dikkat dağıtıcılardan
    biri gerçek toptan DAHA YÜKSEK puanlı (eşik + 0.19) ama rastgele yerlerde -> tek
    kareye bakan yöntem yanılır. `hidden` karelerde top görünmez (oyuncu arkası).
    Puanlar eşiğe göre verilir: eşik ayarı değişse de test aynı durumu sınar.
    """
    b = config.BALL_DP_SCORE_BIAS
    rng = np.random.default_rng(seed)
    cands = {}
    for f in range(N):
        cs = [_cand(*rng.uniform([500, 300], [3000, 900]), s) for s in (b + 0.19, b, b - 0.02, b - 0.03)]
        if f not in hidden:
            x, y = _true_pos(f)
            cs.append(_cand(x + rng.normal(0, 1.5), y + rng.normal(0, 1.5), b + 0.06))
        cands[f] = sorted(cs, key=lambda c: c.score, reverse=True)
    return cands


def _accuracy(track, frames, tol=10.0):
    t = track.set_index("frame")
    ok = [np.hypot(t.x[f] - _true_pos(f)[0], t.y[f] - _true_pos(f)[1]) <= tol for f in frames]
    return np.mean(ok)


def test_kalman_predicts_constant_velocity():
    kf = BallKalman(0, 0)
    for f in range(1, 15):
        kf.predict()
        kf.correct(5 * f, -2 * f)
    p = kf.predict()
    assert np.allclose(p, [75, -30], atol=1.5)
    assert np.allclose(kf.velocity, [5, -2], atol=0.3)


@pytest.mark.parametrize("tracker", [track_ball_online, track_ball_offline])
def test_tracker_beats_single_frame(tracker):
    cands = _make_candidates()
    visible = [f for f in range(5, N) if not 40 <= f < 48]
    single = np.mean([np.hypot(cands[f][0].x - _true_pos(f)[0], cands[f][0].y - _true_pos(f)[1]) <= 10
                      for f in visible])
    track = tracker(cands)
    assert single < 0.1                       # en yüksek puanlı aday hep dikkat dağıtıcı
    assert _accuracy(track, visible) > 0.9    # takip gerçek topu seçiyor


def test_offline_bridges_whole_occlusion():
    track = track_ball_offline(_make_candidates()).set_index("frame")
    hidden = list(range(40, 48))
    assert (track.status[hidden] == PREDICTED).all()
    assert _accuracy(track.reset_index(), hidden, tol=10) == 1.0


def test_online_predicts_short_occlusion():
    """
    Çevrimiçi takip, örtülmenin ilk karelerini Kalman tahminiyle doğru
    köprüler. Örtülme uzadıkça kapı büyür ve rastgele yüksek puanlı bir
    dikkat dağıtıcı izi kısa süre kaçırabilir — çevrimiçi yöntemin bilinen
    zayıflığı (bu yüzden çevrimdışı yöntem de var).
    """
    track = track_ball_online(_make_candidates()).set_index("frame")
    first = list(range(40, 45))
    assert (track.status[first] == PREDICTED).all()
    assert _accuracy(track.reset_index(), first, tol=10) == 1.0


def test_offline_single_segment_for_continuous_ball():
    chosen = select_ball_path(_make_candidates())
    segs = {seg for _, _, seg in chosen.values()}
    assert len(segs) == 1


def test_no_candidates_means_lost():
    track = track_ball_online({f: [] for f in range(10)})
    assert (track.status == LOST).all()
    track = track_ball_offline({f: [] for f in range(10)})
    assert (track.status == LOST).all()
    assert DETECTED not in set(track.status)


def test_despike_removes_short_jump_and_keeps_straight_motion():
    """Top düz giderken 2 karelik uzak sıçrama (sahte aday) atılır, yerine ara değer konur."""
    import pandas as pd
    from src.preprocessing.field_detection import FieldModel
    from src.tracking.ball_tracker import DETECTED, PREDICTED, despike
    fm = FieldModel(H=np.diag([0.1, 0.1, 1.0]), image_size=(2000, 1000))   # 10 px = 1 m
    f = np.arange(40)
    x, y = 100.0 + 5 * f, np.full(40, 300.0)                              # 0.5 m/kare düz
    x[20:22] += 400                                                        # 40 m uzağa sıçrama
    t = pd.DataFrame({"frame": f, "x": x, "y": y, "status": DETECTED})
    out = despike(t, fm, fps=25, window_sec=0.5, min_m=2.0, k_mad=3.0)
    assert (out.status[20:22] == PREDICTED).all()
    assert np.allclose(out.x[20:22], 100.0 + 5 * f[20:22])
    assert (out.status.drop([20, 21]) == DETECTED).all()                  # düz hareket dokunulmaz
