import numpy as np
import pandas as pd

from src.highlights.highlight_detector import ball_signals, find_highlights, robust_z, score_timeline

FPS = 25.0


def test_robust_z_ignores_outliers():
    x = np.r_[np.random.default_rng(0).normal(10, 1, 1000), [1000.0] * 5]
    z = robust_z(x)
    assert abs(np.median(z)) < 0.1
    assert z[-1] > 100                      # aykırı değer ölçeği bozmadı, kendisi çok yüksek


def test_single_burst_found_with_padding_and_overlaps_merged():
    n = int(60 * FPS)
    motion = pd.Series(np.random.default_rng(1).normal(1.0, 0.05, n))
    motion.iloc[int(20 * FPS):int(24 * FPS)] = 3.0          # 4 sn'lik yoğun an
    motion.iloc[int(26 * FPS):int(27 * FPS)] = 3.0          # 2 sn sonra kısa bir tane daha
    t = score_timeline(n, FPS, motion, None, None, "hareket")
    h = find_highlights(t, FPS)
    assert len(h) == 1                                       # birleşti
    assert h.bas_sn[0] <= 19.5 and h.bit_sn[0] >= 27.0


def test_goal_event_dominates():
    n = int(60 * FPS)
    motion = pd.Series(np.ones(n))
    ball = pd.DataFrame({"frame": np.arange(n), "fx": np.full(n, 52.5), "fy": np.full(n, 34.0)})
    ev = pd.DataFrame({"frame": [int(40 * FPS)], "event": ["GOL"]})
    t = score_timeline(n, FPS, motion, ball, ev)
    h = find_highlights(t, FPS)
    assert len(h) == 1 and h.bas_sn[0] <= 40 <= h.bit_sn[0] and "GOL" in h.neden[0]


def test_ball_signals_speed_and_proximity():
    n = 40
    x = 70 + 0.8 * np.arange(n)                              # 20 m/s, sağ kaleye doğru (70 -> 101 m)
    b = pd.DataFrame({"frame": np.arange(n), "fx": x, "fy": np.full(n, 34.0)})
    spd, prox, danger = ball_signals(b, FPS, n)
    assert abs(np.median(spd[5:]) - 20) < 0.5
    assert prox[-1] > prox[0]
    assert danger[-5] > danger[5] > 0              # kaleye yaklaştıkça tehlike artar
    _, _, away = ball_signals(b.assign(fx=b.fx[::-1].to_numpy()), FPS, n)
    assert away[5:-5].max() < 1e-6                 # kaleden uzaklaşan top tehlikesiz
