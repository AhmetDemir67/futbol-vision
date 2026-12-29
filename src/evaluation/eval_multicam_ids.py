"""
Çift kamera numara aktarımı değerlendirmesi: yan açı ekranında oyuncunun üstüne yazılan (drone)
numara, gerçekten o oyuncunun drone'daki izi mi?

Veri setinde iki kamera arasında ortak oyuncu kimliği yok (numaralar kameraya göre farklı), ama
iki kameranın etiketli GERÇEK konumları var:
  1. gerçek eşleme: her karede yan açı etiketleri ile drone etiketleri saha konumuyla (Macar)
     eşlenir; her yan açı kimliği en çok eşleştiği drone kimliğine bağlanır
  2. her karede, sistemin yan açı izinin satırı -> en yakın yan açı etiketi (<= TOL_M),
     ekrana yazılan drone izinin aynı karedeki konumu -> en yakın drone etiketi (<= TOL_M)
  3. doğru: gerçek eşleme(yan açı etiketi) == drone etiketi
Etiketler yalnız ölçümde kullanılır.

    python -m src.evaluation.eval_multicam_ids
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import config

TOL_M = 2.5


def _gt_field(src) -> pd.DataFrame:
    from src.evaluation.soccertrack import load_players_gt

    m = src.field_model()
    gt = load_players_gt(src.video, src)
    if src.camera.get("PLAYER_ANCHOR") == "center":
        P = m.to_field(np.c_[gt.left + gt.w / 2, gt.top + gt.h / 2])
    else:
        P = m.to_field(np.c_[gt.x_foot, gt.y_foot])
    return pd.DataFrame({"frame": gt.frame, "gid": gt.team * 100 + gt.player_id, "fx": P[:, 0], "fy": P[:, 1]})


def _nearest(rows: pd.DataFrame, ref: pd.DataFrame, tol: float) -> np.ndarray:
    """Her satır için aynı karedeki en yakın referans kimliği (yoksa -1)."""
    out = np.full(len(rows), -1)
    rg = dict(tuple(ref.groupby("frame")))
    for k, (f, x, y) in enumerate(zip(rows.frame.to_numpy(), rows.field_x.to_numpy(), rows.field_y.to_numpy())):
        R = rg.get(f)
        if R is None or not np.isfinite(x):
            continue
        d = np.hypot(R.fx.to_numpy() - x, R.fy.to_numpy() - y)
        i = int(np.argmin(d))
        if d[i] <= tol:
            out[k] = int(R.gid.iloc[i])
    return out


def evaluate(wide_video, step: int = 5) -> dict:
    from src.detection.player_detector import detect_video_players
    from src.preprocessing.video_source import VideoSource
    from src.tracking.multicam import find_partner, map_ids, single_camera
    from src.tracking.player_tracker import track_players

    src = VideoSource(wide_video)
    psrc, shift = find_partner(src)
    wt = track_players(detect_video_players(src, progress=False), src.field_model(), src.fps, src.camera)
    dt = single_camera(psrc, lambda *a: None)["tracks"].copy()
    dt["frame"] = dt.frame - shift
    _, teams, display = map_ids(dt, wt)
    from src.tracking.multicam import map_rows
    show = map_rows(wt, dt, teams)
    gw = _gt_field(src)
    gd = _gt_field(psrc)
    gd["frame"] = gd.frame - shift
    # 1. gerçek eşleme (yan açı kimliği -> drone kimliği)
    votes: dict = {}
    gdd = dict(tuple(gd.groupby("frame")))
    for f, A in gw.groupby("frame"):
        B = gdd.get(f)
        if B is None or f % step:
            continue
        D = np.hypot(A.fx.to_numpy()[:, None] - B.fx.to_numpy()[None, :], A.fy.to_numpy()[:, None] - B.fy.to_numpy()[None, :])
        r, c = linear_sum_assignment(np.where(D <= 6.0, D, 1e6))
        for i, j in zip(r, c):
            if D[i, j] <= 6.0:
                k = (int(A.gid.iloc[i]), int(B.gid.iloc[j]))
                votes[k] = votes.get(k, 0) + 1
    cross: dict = {}
    for (a, b), n in sorted(votes.items(), key=lambda kv: -kv[1]):
        if a not in cross:
            cross[a] = b
    # 2-3. sistemin yazdığı numaralar
    w = wt.assign(shown=show)
    w = w[(w.frame % step == 0) & w.shown.notna()].copy()
    w["gid_w"] = _nearest(w, gw, TOL_M)
    dpos = dt.set_index(["frame", "player_id"])[["field_x", "field_y"]]
    key = list(zip(w.frame, w.shown.astype(int)))
    have = dpos.index.isin(key)
    pos = dpos[have]
    q = pd.DataFrame({"frame": [k[0] for k in pos.index], "field_x": pos.field_x.to_numpy(),
                      "field_y": pos.field_y.to_numpy()}, index=pos.index)
    q["gid_d"] = _nearest(q, gd, TOL_M)
    w["gid_d"] = [q.gid_d.get(k, -1) for k in key]
    ok = w[(w.gid_w >= 0) & (w.gid_d >= 0)]
    correct = (ok.gid_w.map(cross) == ok.gid_d)
    return {"klip": src.video.stem, "eşlenen satır": float(show.notna().mean()),
            "ölçülebilen": len(ok), "doğru numara": float(correct.mean()) if len(ok) else np.nan}


def main() -> None:
    rows = [evaluate(v["wide"]) for v in (config.TEST_VIDEOS, config.GOAL_VIDEOS)]
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
