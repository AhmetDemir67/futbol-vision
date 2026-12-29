"""Elle etiket ölçümü testleri (sentetik sistem çıktısı + etiket)."""
import numpy as np
import pandas as pd

from src.evaluation.eval_labels import score_ball, score_events, score_players


def test_score_ball_hit_miss_and_wrong():
    labels = pd.DataFrame({"frame": [0, 1, 2, 3], "x": [100, 200, np.nan, 400], "y": [50, 50, np.nan, 50],
                           "durum": ["gorunur", "gorunur", "gorunmuyor", "gorunur"]})
    track = pd.DataFrame({"frame": [0, 1, 2, 3], "x": [103, 260, 300, np.nan], "y": [50, 50, 50, np.nan],
                          "status": ["detected", "detected", "predicted", "lost"]})
    r = score_ball(track, labels, 10.0)
    assert r["görünür kare"] == 3
    assert abs(r["görünür isabet"] - 1 / 3) < 1e-9          # 0: isabet, 1: 60 px uzak, 3: konum yok
    assert abs(r["görünür kayıp"] - 1 / 3) < 1e-9
    assert abs(r["yanlış konum"] - 2 / 3) < 1e-9            # verilen 3 konumdan 2'si yanlış (1 ve görünmeyen 2)


def test_score_players_precision_recall_and_swapped_team_ids():
    labels = pd.DataFrame({"frame": [0, 0, 0], "x": [100, 300, 500], "y": [400, 400, 400], "takim": [0, 1, 1]})
    dets = pd.DataFrame({"frame": [0, 0, 0, 0], "x": [104, 297, 900, 505], "y": [402, 398, 400, 401],
                         "team": [1, 0, 0, 1]})        # numaralar ters; 900 yanlış tespit; 505 yanlış takımda
    r = score_players(dets, labels, 20.0)
    assert r["doğru"] == 3 and r["bulunan"] == 4
    assert abs(r["kesinlik"] - 0.75) < 1e-9 and r["duyarlılık"] == 1.0
    assert abs(r["takım doğruluğu"] - 2 / 3) < 1e-9          # ters eşlemeyle 3'te 2 (500'deki yanlış takım)


def test_score_events_uses_type_and_time():
    gt = pd.DataFrame({"frame": [250, 1000], "t_sec": [10.0, 40.0], "event": ["GOL", "TAÇ"], "detail": ["", ""]})
    pred = pd.DataFrame({"frame": [260, 2000], "t_sec": [10.4, 80.0], "event": ["GOL", "TAÇ"], "detail": ["", ""]})
    r = score_events(pred, gt, 25.0)
    assert r["doğru"] == 1 and r["GOL (bulunan/GT)"] == "1/1" and r["TAÇ (bulunan/GT)"] == "0/1"
