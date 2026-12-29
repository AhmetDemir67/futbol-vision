"""Topa sahip olma, pas ve şut testleri — sentetik oyun."""
import numpy as np
import pandas as pd

import config
from src.analytics.possession import ownership, pass_network, passes, possession_share, shots

L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
FPS = 25


def _players(n):
    """A (#1) ve B (#2) takım 0, C (#3) takım 1; yerleri sabit."""
    rows = []
    for f in range(n):
        for pid, team, x, y in ((1, 0, 30.0, 30.0), (2, 0, 50.0, 30.0), (3, 1, 70.0, 30.0)):
            rows.append((f, pid, team, x, y))
    return pd.DataFrame(rows, columns=["frame", "player_id", "team", "field_x", "field_y"])


def _ball(path):
    return pd.DataFrame({"frame": range(len(path)), "fx": [p[0] for p in path], "fy": [p[1] for p in path]})


def _pass_game():
    # A'da 20 kare, 20 karede B'ye pas, B'de 20 kare, 20 karede C'ye (top kaybı), C'de 20 kare
    path = [(30.5, 30)] * 20 + [(30.5 + 20 * k / 20, 30) for k in range(1, 21)] + [(49.5, 30)] * 20 \
        + [(49.5 + 21 * k / 20, 30) for k in range(1, 21)] + [(69.5, 30)] * 20
    return _players(len(path)), _ball(path)


def test_ownership_and_share():
    t, b = _pass_game()
    own = ownership(t, b, FPS)
    assert own.owner.iloc[10] == 1 and own.owner.iloc[50] == 2 and own.owner.iloc[-1] == 3
    share = possession_share(own)
    assert share[0] > share[1] > 0


def test_passes_success_and_turnover():
    t, b = _pass_game()
    ps = passes(ownership(t, b, FPS), t, FPS)
    assert list(zip(ps.from_player, ps.to_player, ps.basarili)) == [(1, 2, True), (2, 3, False)]
    nodes, edges = pass_network(ps, ownership(t, b, FPS), t, team=0)
    assert set(nodes.player_id) == {1, 2} and edges.n.tolist() == [1]


def test_ball_out_of_play_has_no_owner():
    t, b = _players(30), _ball([(30.5, 30)] * 10 + [(30.5, -2.0)] * 20)      # top taç çizgisinin dışına
    own = ownership(t, b, FPS)
    assert (own.owner.iloc[15:] == -1).all()


def test_shot_toward_goal_detected_and_slow_ball_not():
    t = _players(60)
    fast = [(80.0, 34.0)] * 10 + [(80.0 + 0.8 * k, 34.0) for k in range(1, 31)] + [(L, 34.0)] * 20  # 20 m/s
    slow = [(80.0, 34.0)] * 10 + [(80.0 + 0.2 * k, 34.0) for k in range(1, 51)]                          # 5 m/s
    goals = {0: 0.0, 1: L}            # takım 0 sağ kaleye hücum eder
    sh = shots(ownership(t, _ball(fast), FPS), FPS, goals)
    assert len(sh) == 1 and sh.team.iloc[0] == 0 and sh.isabet.iloc[0]
    assert len(shots(ownership(t, _ball(slow), FPS), FPS, goals)) == 0


def test_shot_needs_kick_onset_not_midflight():
    """Uzun top 40 m'den gelip 30 m çizgisine girince 'vuruş' sayılmamalı (uçuşun ortası)."""
    t = _players(80)
    path = [(min(L, 60.0 + 0.6 * k), 34.0) for k in range(80)]                  # 15 m/s, baştan beri uçuyor
    goals = {0: 0.0, 1: L}
    assert len(shots(ownership(t, _ball(path), FPS), FPS, goals)) == 0


def test_shot_rejected_when_ball_not_seen():
    """Vuruş anı tahminle doldurulmuş (görülmemiş) top konumlarından şut çıkmamalı."""
    t = _players(60)
    path = [(80.0, 34.0)] * 10 + [(80.0 + 0.8 * k, 34.0) for k in range(1, 31)] + [(L, 34.0)] * 20
    b = _ball(path)
    b["status"] = "predicted"
    assert len(shots(ownership(t, b, FPS), FPS, {0: 0.0, 1: L})) == 0


def test_shot_to_teammate_is_a_pass():
    """Kaleye doğru giden ama takım arkadaşında biten top şut değil."""
    rows = []
    for f in range(60):
        rows += [(f, 1, 0, 80.0, 34.0), (f, 2, 0, 95.0, 34.0), (f, 3, 1, 60.0, 30.0)]
    t = pd.DataFrame(rows, columns=["frame", "player_id", "team", "field_x", "field_y"])
    path = [(80.5, 34.0)] * 10 + [(80.5 + 0.8 * k, 34.0) for k in range(1, 18)] + [(94.5, 34.0)] * 33
    assert len(shots(ownership(t, _ball(path), FPS), FPS, {0: 0.0, 1: L})) == 0


def test_frame_teams_follows_local_detections():
    from src.analytics.possession import frame_teams
    f = np.arange(100)
    t = pd.DataFrame({"frame": f, "player_id": 5, "team": 0, "det_team": np.where(f < 50, 0, 1),
                      "field_x": 50.0, "field_y": 30.0})
    out = frame_teams(t, fps=25)
    assert (out.team.iloc[:30] == 0).all() and (out.team.iloc[70:] == 1).all()


def test_impossible_speed_is_not_a_shot():
    """Tek karelik 'ışınlanma' (takip sıçraması, 90 m/s) şut sayılmamalı."""
    t = _players(40)
    path = [(85.0, 34.0)] * 20 + [(95.0 + 9.6 * k, 34.0) for k in range(1)] + [(L, 34.0)] * 19
    assert len(shots(ownership(t, _ball(path), FPS), FPS, {0: 0.0, 1: L})) == 0


def test_ping_pong_hand_offs_are_not_passes():
    """İkili mücadelede A->B, hemen B->A (sahiplik titremesi) pas sayılmaz; araya zaman girerse sayılır."""
    from src.analytics.possession import drop_ping_pong
    ps = pd.DataFrame({"t_sec": [1.0, 1.6, 10.0, 20.0], "from_player": [1, 2, 1, 2], "to_player": [2, 1, 2, 1]})
    out = drop_ping_pong(ps)
    assert list(out.t_sec) == [10.0, 20.0]
