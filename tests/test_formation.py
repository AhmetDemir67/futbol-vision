import numpy as np
import pandas as pd

from src.analytics.formation import lines_of, team_windows


def _team(shape, x0, sign, rng, n_frames=60, team=0, keeper=True):
    """shape: hat başına oyuncu sayısı (arkadan öne); hatlar 12 m aralıklı."""
    base = []
    for li, k in enumerate(shape):
        for y in np.linspace(10, 58, k):
            base.append((x0 + sign * 12 * li, y))
    if keeper:
        base.append((x0 - sign * 30, 34))
    base = np.array(base)
    rows = []
    for f in range(n_frames):
        p = base + rng.normal(0, 1.0, base.shape) + [sign * rng.normal(0, 3), 0]    # takım ileri-geri kayar
        rows += [(f * 5, team * 100 + i, team, x, y) for i, (x, y) in enumerate(p)]
    return rows


def test_recovers_formations_and_ignores_keepers():
    rng = np.random.default_rng(0)
    rows = _team((4, 4, 2), 35, 1, rng, team=0) + _team((4, 3, 3), 70, -1, rng, team=1)
    pos = pd.DataFrame(rows, columns=["frame", "pid", "team", "field_x", "field_y"])
    f = team_windows(pos, fps=25.0, id_col="pid", keeper_ids=set(), window_sec=30)
    got = dict(zip(f.takim, f.dizilis))
    assert got == {0: "4-4-2", 1: "4-3-3"}


def test_lines_of_three_lines():
    roles = np.array([[-12, 10], [-12, 25], [-12, 40], [-12, 55],
                      [0, 15], [0, 34], [0, 50], [12, 20], [12, 34], [12, 48]], float)
    assert lines_of(roles)[0] == "4-3-3"


def test_small_team_formation_on_small_pitch():
    """Halı saha: 40x25 m, kaleci + 2-2-2 dizilmiş 6 saha oyuncusu; oyuncu sayısı görüntüden (None)."""
    import numpy as np
    import pandas as pd

    import config
    from src.analytics.formation import team_windows

    class HaliSaha:
        overrides = {"FIELD_LENGTH_M": 40.0, "FIELD_WIDTH_M": 25.0}
    rng = np.random.default_rng(0)
    base0 = np.array([[2, 12.5], [8, 7], [8, 18], [16, 7], [16, 18], [24, 9], [24, 16]])     # kaleci + 2-2-2
    rows = []
    for f in range(0, 750, 5):
        for t, base in ((0, base0), (1, np.c_[40 - base0[:, 0], base0[:, 1]])):
            for k, (x, y) in enumerate(base):
                rows.append((f, t * 10 + k, t, x + rng.normal(0, 0.4), y + rng.normal(0, 0.4)))
    pos = pd.DataFrame(rows, columns=["frame", "player_id", "team", "field_x", "field_y"])
    try:
        config.apply_pitch(HaliSaha())
        forms = team_windows(pos, 25.0, "player_id", set(), n_outfield=None)
    finally:
        config.apply_pitch(None)
    assert set(forms.dizilis) == {"2-2-2"}
    assert set(forms.rol_sayisi) == {6}                      # kaleci ayrıldı, 6 saha oyuncusu
