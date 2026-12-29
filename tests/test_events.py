"""Olay tespiti testleri (taç / gol / korner / aut) — sentetik top yolları ile."""
import numpy as np

from src.events.boundary_detector import detect_events
from src.events.goal_detector import classify_goal_line_crossing

FPS = 25


def _path(points, fps=FPS):
    """[(saniye, x, y), ...] ara noktalarından kare kare top yolu (NaN = görünmüyor)."""
    t = np.arange(0, points[-1][0], 1 / fps)
    xs, ys = [], []
    for tt in t:
        for (t0, x0, y0), (t1, x1, y1) in zip(points, points[1:]):
            if t0 <= tt < t1:
                w = (tt - t0) / (t1 - t0)
                xs.append(np.nan if np.isnan(x0) or np.isnan(x1) else x0 + w * (x1 - x0))
                ys.append(np.nan if np.isnan(y0) or np.isnan(y1) else y0 + w * (y1 - y0))
                break
    return np.arange(len(xs)), np.array(xs), np.array(ys)


def test_throw_in():
    f, x, y = _path([(0, 50, 34), (2, 50, 60), (2.6, 50, 70), (6, 50, 70), (6.1, 50, 67), (9, 50, 50)])
    ev = detect_events(f, x, y, FPS)
    assert list(ev.event) == ["TAÇ"]
    assert abs(ev.x.iloc[0] - 50) < 1 and ev.y.iloc[0] == 68.0


def test_goal_between_posts():
    f, x, y = _path([(0, 60, 34), (2, 100, 35), (2.5, 107, 35), (6, 107, 35), (6.1, 52.5, 34), (9, 52.5, 34)])
    ev = detect_events(f, x, y, FPS)
    assert list(ev.event) == ["GOL"]


def test_corner_vs_goal_kick_by_last_touch():
    f, x, y = _path([(0, 60, 20), (2, 100, 12), (2.5, 107, 10), (6, 107, 10), (6.1, 104, 1), (9, 95, 10)])
    corner = detect_events(f, x, y, FPS, last_touch_team=lambda fr: 1, defending_team=lambda gx: 1)
    kick = detect_events(f, x, y, FPS, last_touch_team=lambda fr: 0, defending_team=lambda gx: 1)
    unknown = detect_events(f, x, y, FPS)
    assert list(corner.event) == ["KORNER"]
    assert list(kick.event) == ["AUT"]
    assert list(unknown.event) == ["KORNER/AUT"]


def test_short_airborne_blip_is_not_an_event():
    # Uzun topun izdüşümü 0.4 sn saha dışına düşüp hemen içeri iniyor
    f, x, y = _path([(0, 40, 30), (1, 40, 2), (1.2, 40, -3), (1.4, 40, 2), (3, 40, 20)])
    assert detect_events(f, x, y, FPS).empty


def test_ball_disappearing_at_line_counts_as_out():
    nan = np.nan
    f, x, y = _path([(0, 30, 40), (2, 30, 67), (2.04, nan, nan), (5, nan, nan), (5.04, 30, 66), (8, 30, 50)])
    ev = detect_events(f, x, y, FPS)
    assert list(ev.event) == ["TAÇ"]


def test_teleport_after_exit_is_ignored():
    """Top yan çizgiden çıkar çıkmaz takip 25 m içerideki sahte bir adaya atlıyor."""
    f, x, y = _path([(0, 50, 50), (2, 50, 69), (2.3, 50, 69), (2.34, 30, 45), (6, 30, 45),
                     (6.04, 50, 67), (9, 50, 55)])
    ev = detect_events(f, x, y, FPS)
    assert list(ev.event) == ["TAÇ"]


def test_classify_post_boundaries():
    assert classify_goal_line_crossing(34.0, None, None)[0] == "GOL"
    assert classify_goal_line_crossing(34 + 3.66 + 0.3, None, None)[0] == "GOL"      # direk + pay
    assert classify_goal_line_crossing(34 + 3.66 + 1.5, None, None)[0] == "KORNER/AUT"


def test_no_events_after_goal_until_kickoff():
    """Gol sonrası top ağdan alınıp taşınırken tekrar ağda görünüyor: yeni gol sayılmamalı."""
    f, x, y = _path([(0, 60, 34), (2, 100, 35), (2.5, 104, 35), (2.6, 106, 35), (6, 106, 35),
                     (7, 100, 34), (8, 106, 34), (11, 106, 34), (12, 80, 34),
                     (15, 52.5, 34), (18, 52.5, 34), (19, 60, 30), (22, 60, 30)])
    ev = detect_events(f, x, y, FPS)
    assert list(ev.event) == ["GOL"]


def test_far_line_airborne_projection_is_not_throw_in():
    # Uzak çizgi (y=0) ötesine izdüşümü 60 m fırlayan top: havadaki uzun top, taç değil
    f, x, y = _path([(0, 50, 20), (1, 50, 1), (1.5, 50, -60), (2.5, 50, -60), (3, 50, 25), (8, 50, 30)])
    assert len(detect_events(f, x, y, FPS, far_line="y0")) == 0
    # Kural kapalıyken (tepeden bakış) aynı yol çıkış sayılır
    assert list(detect_events(f, x, y, FPS)["event"]) == ["TAÇ"]


def test_near_line_big_overshoot_is_still_throw_in():
    # Yakın çizgi (y=68) ötesi büyük izdüşüm: taç atanın kameraya yakın elindeki top -> taç
    f, x, y = _path([(0, 50, 40), (1.5, 50, 67), (2, 50, 150), (5, 50, 150), (5.2, 50, 60), (9, 50, 45)])
    assert list(detect_events(f, x, y, FPS, far_line="y0")["event"]) == ["TAÇ"]


def test_refine_goal_time_backtracks_intermittent_net_hits():
    import pandas as pd

    from src.events.boundary_detector import refine_goal_times

    n = 110 * FPS
    occ = {"x0": np.zeros(n, bool), "xL": np.zeros(n, bool)}
    for sec in (94.2, 95.0, 96.1, 99.0, 101.0, 101.5):          # aralıklı görülen top
        occ["x0"][int(sec * FPS)] = True
    ev = pd.DataFrame([(int(101.8 * FPS), 101.8, "GOL", "x0", 0.0, 34.0, "top ağda görüldü"),
                       (int(97.0 * FPS), 97.0, "TAÇ", "y0", 40.0, 0.0, "")],
                      columns=["frame", "t_sec", "event", "line", "x", "y", "detail"])
    out = refine_goal_times(ev, occ, FPS)
    assert list(out.event) == ["GOL"]                             # aradaki sahte taç silindi
    assert abs(out.t_sec.iloc[0] - 94.2) < 0.1
    occ["x0"][:] = True                                           # ağ hep "dolu": güvenilmez
    kept = refine_goal_times(ev, occ, FPS)
    assert abs(kept[kept.event == "GOL"].t_sec.iloc[0] - 101.8) < 0.1


def test_teleport_exit_is_not_an_event():
    # Top sahanın ortasındayken takip bir anda uzak çizginin 10 m ötesine "sıçrıyor"
    # (0.2 sn'de 40 m çizgiye: 200 m/s): başka bir nesne, çıkış değil
    n = 9 * FPS
    f = np.arange(n)
    x = np.full(n, 50.0)
    y = np.full(n, 40.0)
    y[2 * FPS:5 * FPS] = -10.0                                  # tek karede 50 m sıçrama
    assert len(detect_events(f, x, y, FPS)) == 0


def test_unseen_exit_far_from_line_is_not_an_event():
    # Top sahanın ortasında (çizgiye 38 m) kayboluyor, 5 sn sonra "takip" saha dışında yerde duran
    # yedek topu buluyor (drone 2 dk, 13.6 sn sahte taç): çıkış görülmedi -> olay yok.
    f, x, y = _path([(0, 10, 38), (3, 10, 38), (3.01, np.nan, np.nan), (8.4, np.nan, np.nan),
                     (8.41, 73, -4), (12, 73, -4)])
    assert len(detect_events(f, x, y, FPS)) == 0


def test_short_unseen_gap_near_line_is_still_throw_in():
    # Çizgiye 3 m'de kısa süre görünmeyip dışarıda bulunan top gerçek taçtır
    f, x, y = _path([(0, 50, 34), (2, 50, 65), (2.01, np.nan, np.nan), (3.0, np.nan, np.nan),
                     (3.01, 50, 70), (6, 50, 70), (6.1, 50, 67), (9, 50, 50)])
    assert list(detect_events(f, x, y, FPS).event) == ["TAÇ"]


def test_fast_shot_through_goal_mouth_still_counts():
    # Kale ağzından hızlı çıkış (şut) hız kuralından muaf
    f, x, y = _path([(0, 80, 34), (1, 80, 34), (1.1, 106, 35), (5, 106, 35), (5.1, 52.5, 34), (9, 52.5, 34)])
    assert list(detect_events(f, x, y, FPS).event) == ["GOL"]


def test_ball_above_far_line_in_image_is_airborne():
    import numpy as np
    f, x, y = _path([(0, 50, 20), (1, 50, 1), (1.5, 50, 1), (2.5, 50, 1), (3, 50, 25), (8, 50, 30)])
    above = np.zeros(len(f), bool)
    above[int(1.05 * FPS):int(2.5 * FPS)] = True               # görüntüde uzak çizginin üstünde
    x[above], y[above] = np.nan, np.nan
    assert len(detect_events(f, x, y, FPS, above_far=above)) == 0


def test_out_event_right_before_goal_is_dropped():
    import pandas as pd

    from src.events.boundary_detector import drop_before_goal

    ev = pd.DataFrame([(int(94.0 * FPS), 94.0, "TAÇ", "y0", 18.4, 0.0, ""),
                       (int(94.6 * FPS), 94.6, "GOL", "x0", 0.0, 31.7, "")],
                      columns=["frame", "t_sec", "event", "line", "x", "y", "detail"])
    assert list(drop_before_goal(ev, FPS).event) == ["GOL"]
