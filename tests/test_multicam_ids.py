"""İki kamera oyuncu numarası eşleştirme testi (sentetik)."""
import numpy as np
import pandas as pd

from src.tracking.multicam import map_ids


def test_fragmented_target_tracks_map_back_to_one_source_player():
    rows_a, rows_b = [], []
    for f in range(100):
        rows_a += [(f, 7, 0, 30.0 + 0.1 * f, 20.0), (f, 9, 1, 60.0, 40.0 - 0.1 * f)]
        # hedef kamera: 7. oyuncu iki parçaya bölünmüş (11 ve 12), konum 2 m kaymış
        rows_b += [(f, 11 if f < 50 else 12, 1, 30.0 + 0.1 * f, 22.0), (f, 20, 0, 61.0, 40.0 - 0.1 * f)]
    a = pd.DataFrame(rows_a, columns=["frame", "player_id", "team", "field_x", "field_y"])
    b = pd.DataFrame(rows_b, columns=["frame", "player_id", "team", "field_x", "field_y"])
    ids, teams, rev = map_ids(a, b, step=1)
    assert rev == {11: 7, 12: 7, 20: 9}
    assert teams == {0: 1, 1: 0}
