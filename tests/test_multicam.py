import pandas as pd

import src.tracking.multicam as mc


class _Src:
    def __init__(self, name, fps=25.0, n=3000):
        self.fps = fps
        self.camera = type("C", (), {"name": name})()
        self.info = type("I", (), {"frame_count": n})()


def test_partner_events_shift_to_own_frames(monkeypatch):
    # yan açı klibi drone klibinden 12 sn (300 kare) SONRA başlıyor: yan kare = drone kare - kayma
    drone = _Src("drone")
    monkeypatch.setattr(mc, "find_partner", lambda s: (drone, -300))
    ev = pd.DataFrame([(2055, 82.2, "GOL", "x0", 0.0, 30.8, "top ağda görüldü"),
                       (100, 4.0, "TAÇ", "y0", 10.0, 0.0, "")],
                      columns=["frame", "t_sec", "event", "line", "x", "y", "detail"])
    monkeypatch.setattr(mc, "single_camera", lambda s, log=None: {"events": ev})
    out = mc.partner_events(_Src("wide"), 3000, log=lambda *a: None)
    assert list(out.event) == ["TAÇ", "GOL"] or list(out.event) == ["GOL", "TAÇ"]
    g = out[out.event == "GOL"].iloc[0]
    assert g.frame == 2355 and abs(g.t_sec - 94.2) < 1e-9 and "[drone]" in g.detail


def test_no_partner_means_no_change(monkeypatch):
    monkeypatch.setattr(mc, "find_partner", lambda s: None)
    assert mc.partner_events(_Src("wide"), 3000) is None
    assert mc.partner_ball_field(_Src("wide")) is None
