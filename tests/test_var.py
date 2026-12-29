import numpy as np
import pandas as pd

from src.extensions.var import VERDICTS, _verdict, offside_check


def test_verdict_three_way():
    assert _verdict(0.30, 0.10) == VERDICTS[2]        # 3 sigma dışarıda
    assert _verdict(-0.30, 0.10) == VERDICTS[0]       # 3 sigma içeride
    assert _verdict(0.05, 0.10) == VERDICTS[1]        # hata payı içinde


def _players(rows):
    return pd.DataFrame(rows, columns=["player_id", "team", "field_x", "field_y", "x", "y"])


def test_offside_uses_second_last_defender_and_ball():
    # takım 1 x=0 kalesini savunuyor; kaleci x=1, son savunmacı x=20
    p = _players([(1, 1, 1.0, 34, 0, 0), (2, 1, 20.0, 30, 0, 0), (3, 1, 35.0, 30, 0, 0),
                  (10, 0, 15.0, 30, 0, 0),            # savunmacıdan 5 m ileride
                  (11, 0, 24.0, 40, 0, 0),            # 4 m geride
                  (12, 0, 70.0, 40, 0, 0)])           # kendi yarı sahasında
    oc = offside_check(p, np.array([40.0, 34.0]), 0, {0: 105.0, 1: 0.0}, sigma_player=0.25)
    k = dict(zip(oc.rows.player_id, oc.rows.karar))
    assert oc.line_depth_m == 20.0 and oc.line_from == "savunmacı"
    assert k[10] == "OFSAYT" and k[11] == "ofsayt değil" and 12 not in k
    # top savunmacıdan kaleye daha yakınsa çizgi toptur: 15 m'deki hücumcu toptan (10 m) geride
    oc2 = offside_check(p, np.array([10.0, 34.0]), 0, {0: 105.0, 1: 0.0}, sigma_player=0.25)
    k2 = dict(zip(oc2.rows.player_id, oc2.rows.karar))
    assert oc2.line_from == "top" and k2.get(10) != "OFSAYT"   # 5 m geride: listede bile değil


def test_offside_undecidable_within_error():
    p = _players([(1, 1, 1.0, 34, 0, 0), (2, 1, 20.0, 30, 0, 0), (10, 0, 19.8, 30, 0, 0)])
    oc = offside_check(p, None, 0, {0: 105.0, 1: 0.0}, sigma_player=1.3)   # yan açı hatası
    assert oc.rows.karar.iloc[0] == "KARAR VERİLEMEZ"
