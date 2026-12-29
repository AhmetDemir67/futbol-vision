import numpy as np
import pandas as pd

from src.analytics.distance_speed import kinematics
from src.analytics.heatmap import occupancy, similarity

FPS = 25.0


def _track(x, y, pid=1, start=0):
    return pd.DataFrame({"frame": np.arange(start, start + len(x)), "player_id": pid,
                         "field_x": x, "field_y": y})


def test_standing_player_noise_is_not_counted_as_running():
    rng = np.random.default_rng(0)
    n = int(20 * FPS)
    x = 50 + rng.normal(0, 0.3, n)                 # yerinde duruyor, konum 30 cm titriyor
    y = 30 + rng.normal(0, 0.3, n)
    raw = kinematics(_track(x, y), FPS, smooth_sec=0).step_m.sum()
    smooth = kinematics(_track(x, y), FPS, smooth_sec=1.0).step_m.sum()
    assert raw > 100                               # yumuşatmasız: sahte "koşu"
    assert smooth < 0.2 * raw


def test_constant_run_distance_and_speed():
    n = int(10 * FPS)
    v = 5.0                                         # m/s = 18 km/s
    x = 10 + v * np.arange(n) / FPS
    k = kinematics(_track(x, np.full(n, 34.0)), FPS, smooth_sec=1.0)
    assert abs(k.step_m.sum() - v * (n - 1) / FPS) < 0.5
    assert abs(k.speed_kmh.iloc[5:].median() - 18.0) < 0.2


def test_gap_splits_track():
    x = np.concatenate([np.full(50, 10.0), np.full(50, 60.0)])
    t = _track(x, np.full(100, 30.0))
    t.loc[50:, "frame"] += 100                      # iz koptu, 50 m ötede devam
    assert kinematics(t, FPS, smooth_sec=0).step_m.sum() < 1e-6


def test_speed_cap():
    x = np.array([10.0, 10.0, 40.0, 40.0])          # tek karede 30 m: gürültü
    k = kinematics(_track(x, np.full(4, 30.0)), FPS, smooth_sec=0)
    assert k.speed_kmh.max() <= 40.0 + 1e-6


def test_occupancy_normalized_and_similarity():
    rng = np.random.default_rng(1)
    a = occupancy(rng.uniform(0, 50, 500), rng.uniform(0, 68, 500))
    b = occupancy(rng.uniform(55, 105, 500), rng.uniform(0, 68, 500))
    assert abs(a.sum() - 1) < 1e-9
    assert similarity(a, a) > 0.999
    assert similarity(a, b) < 0.3
