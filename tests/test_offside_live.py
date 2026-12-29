"""Canlı ofsayt çizgisi testleri — sentetik dizilişle."""
import numpy as np
import pandas as pd

import config
from src.analytics.offside_live import live_offside, summarize

L = config.FIELD_LENGTH_M


def _scene(n_frames=30, striker_x=95.0, ball_x=70.0):
    """Takım 0 soldaki kaleyi (x=0), takım 1 sağdakini (x=L) savunur. Top sağ yarıda: takım 0 hücumda."""
    rows = []
    for f in range(n_frames):
        # takım 1 (savunan): kaleci 103, defanslar 90, 88, 80
        for pid, x in ((1, 103.0), (2, 90.0), (3, 88.0), (4, 80.0)):
            rows.append((f, pid, x, 30.0, 1))
        # takım 0 (hücum): forvet striker_x, diğerleri kendi yarısında / gerideyken
        for pid, x in ((11, striker_x), (12, 85.0), (13, 30.0), (14, 10.0)):
            rows.append((f, pid, x, 34.0, 0))
    t = pd.DataFrame(rows, columns=["frame", "player_id", "field_x", "field_y", "team"])
    t["x"], t["y"] = t.field_x * 10, t.field_y * 10
    ball = pd.DataFrame({"frame": range(n_frames), "fx": ball_x, "fy": 34.0})
    return t, ball


def test_line_at_second_last_defender_and_striker_offside():
    t, ball = _scene(striker_x=95.0)
    st = live_offside(t, ball, fps=25, sigma_player_m=0.26)
    s = st[10]
    assert s.attack_team == 0 and s.defend_team == 1 and s.goal_x == L
    assert abs(s.line_x - 90.0) < 1e-6                     # sondan ikinci: 90 m'deki defans
    off = s.players[s.players.durum == "ofsayt"]
    assert list(off.player_id) == [11] and abs(off.pay_m.iloc[0] - 5.0) < 1e-6
    assert 12 not in set(s.players.player_id)               # 85 m: çizginin 5 m gerisinde


def test_ball_ahead_of_defenders_sets_line():
    t, ball = _scene(striker_x=95.0, ball_x=97.0)          # top sondan ikinci savunmacının ilerisinde
    s = live_offside(t, ball, fps=25, sigma_player_m=0.26)[10]
    assert abs(s.line_x - 97.0) < 1e-6 and s.source == "top"
    assert 11 not in set(s.players.player_id)              # topun 2 m gerisinde: işaretlenmez


def test_summary_lists_offside_moment():
    t, ball = _scene(n_frames=50, striker_x=95.0)
    m = summarize(live_offside(t, ball, fps=25, sigma_player_m=0.26), fps=25)
    assert len(m) == 1 and m.oyuncu.iloc[0] == 11


def test_possession_decides_attacking_team_near_midline():
    """Top orta sahada, sol yarıda (yarı kuralına göre takım 1 hücumda olurdu) ama topu takım 0'ın
    oyuncusu sürüyor -> hücumda takım 0."""
    t, ball = _scene(striker_x=95.0, ball_x=50.0)
    extra = pd.DataFrame({"frame": range(30), "player_id": 15, "field_x": 50.5, "field_y": 34.0, "team": 0})
    extra["x"], extra["y"] = extra.field_x * 10, extra.field_y * 10
    s = live_offside(pd.concat([t, extra]), ball, fps=25, sigma_player_m=0.26)[10]
    assert s.attack_team == 0 and s.goal_x == L
