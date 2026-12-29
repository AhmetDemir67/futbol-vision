"""player_tracker testleri — sentetik oyuncu yolları ile."""
import numpy as np
import pandas as pd

from src.tracking.player_tracker import DETECTED, PREDICTED, stitch_tracklets, track_players

H = 40.0      # oyuncu boyu (px)


def _det(frame, x, y, team):
    return (frame, x, y, x - 8, y - H, 16.0, H, team)


def _frame_df(rows):
    return pd.DataFrame(rows, columns=["frame", "x", "y", "left", "top", "w", "h", "team"])


def test_two_players_keep_ids_through_crossing():
    """Farklı takımdan iki oyuncu çapraz koşup yolları kesişiyor: ID'ler değişmemeli."""
    rows = []
    for f in range(60):
        rows.append(_det(f, 100 + 4 * f, 300, 0))      # sağa koşan (takım 0)
        rows.append(_det(f, 340 - 4 * f, 300, 1))      # sola koşan (takım 1), f=30'da kesişirler
    tr = track_players(_frame_df(rows))
    assert tr.player_id.nunique() == 2
    for pid, g in tr.groupby("player_id"):
        assert g.team.nunique() == 1                    # her ID tek takımı izliyor
        dx = np.diff(g.sort_values("frame").x)
        assert (np.sign(dx[dx != 0]) == np.sign(dx[dx != 0][0])).all()   # yön hiç tersine dönmüyor


def test_short_occlusion_is_predicted_not_new_id():
    rows = [_det(f, 100 + 3 * f, 200, 0) for f in range(40) if not 15 <= f < 22]
    tr = track_players(_frame_df(rows))
    assert tr.player_id.nunique() == 1
    hidden = tr[tr.frame.between(15, 21)]
    assert (hidden.status == PREDICTED).all()
    assert np.allclose(hidden.x, 100 + 3 * hidden.frame, atol=4)     # Kalman tahmini doğru yerde


def test_noise_blip_is_not_a_track():
    rows = [_det(f, 100 + 3 * f, 200, 0) for f in range(30)] + [_det(10, 500, 400, 1)]   # tek karelik leke
    tr = track_players(_frame_df(rows))
    assert tr.player_id.nunique() == 1


def test_stitching_joins_long_gap_same_team():
    """Uzun kayıp (iz silinir, yeni ID) -> birleştirme aynı oyuncuyu tek ID yapar."""
    rows = [_det(f, 100 + 2 * f, 200, 0) for f in range(140) if not 30 <= f < 100]   # boşluk > PLAYER_MAX_MISSES
    rows += [_det(f, 600, 400, 1) for f in range(140)]                                   # başka takım
    raw = track_players(_frame_df(rows))
    assert raw.player_id.nunique() == 3
    stitched = stitch_tracklets(raw, fps=25)
    assert stitched.player_id.nunique() == 2
    assert stitched[stitched.team == 1].player_id.nunique() == 1


def test_stitching_refuses_other_team_or_unreachable():
    rows = [_det(f, 100, 200, 0) for f in range(30)]
    rows += [_det(f, 100, 200, 1) for f in range(100, 130)]        # aynı yer ama başka takım (iz silindikten sonra)
    rows += [_det(f, 900, 200, 0) for f in range(100, 130)]        # aynı takım ama çok uzak
    stitched = stitch_tracklets(track_players(_frame_df(rows)), fps=25)
    assert stitched.player_id.nunique() == 3


def test_same_team_crossing_resolved_by_motion():
    """Aynı takımdan iki oyuncu kesişiyor: takım ayırt edemez; kesme + hareket yönüyle
    yeniden bağlama kimlikleri korumalı (her ID tek yönde koşar)."""
    rows = []
    for f in range(80):
        x1, x2 = 100 + 4 * f, 420 - 4 * f               # f=40'ta kesişirler
        if abs(x1 - x2) < 40:                            # üst üste: tek leke (tek tespit, ortada)
            rows.append(_det(f, (x1 + x2) / 2, 302, 0))
        else:
            rows.append(_det(f, x1, 300, 0))
            rows.append(_det(f, x2, 304, 0))
    tr = track_players(_frame_df(rows), fps=25)
    long = tr.groupby("player_id").filter(lambda g: len(g) > 20)
    assert long.player_id.nunique() == 2
    for pid, g in long.groupby("player_id"):
        g = g.sort_values("frame")
        assert abs(g.x.iloc[-1] - g.x.iloc[0]) > 250       # takas olsaydı başladığı yere dönerdi


def test_fill_gaps_interpolates_between_pieces():
    from src.tracking.player_tracker import fill_gaps
    rows = [(f, 7, 100.0 + f, 200.0, 0, 0, 10, 20, DETECTED, 0, 0) for f in list(range(10)) + list(range(20, 30))]
    t = pd.DataFrame(rows, columns=["frame", "player_id", "x", "y", "left", "top", "w", "h", "status", "team", "det_team"])
    out = fill_gaps(t, fps=25)
    assert len(out) == 30
    mid = out[out.frame == 15].iloc[0]
    assert mid.status == PREDICTED and abs(mid.x - 115.0) < 1e-6
