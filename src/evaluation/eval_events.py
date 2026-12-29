"""
Olay tespiti değerlendirmesi: taç / korner / aut / gol (Adım 8).

    python -m src.evaluation.eval_events

Doğru cevaplar (GT olayları): DRONE kamerasının elle etiketlenmiş top konumlarından,
sistemin kullandığı kurallarla (boundary_detector) çıkarılır — tepeden bakışta
top zemine izdüşümünde yanlış yere düşmez. Son dokunan takım GT oyuncularından.
Yan açı için aynı olaylar kare eşlemesiyle taşınır: iki kameranın n. karesi aynı an
(bkz. geliştirme günlüğü), klip başlangıçlarının global kare farkı kadar kaydırılır.

Eşleşme: aynı tür (KORNER/AUT belirsizi ikisiyle de eşleşir) ve |fark| <= 2 sn.
Ek olarak "ideal takip": olay kuralları yan açının kendi GT top konumlarıyla
çalıştırılır -> hataların takipten mi, perspektiften mi geldiği ayrılır.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.detection.player_detector import detect_video_players
from src.evaluation.soccertrack import load_ball_gt, load_players_gt
from src.events.boundary_detector import airborne_frames, detect_events, events_from_track
from src.preprocessing.video_source import VideoSource
from src.tracking.ball_tracker import ball_candidates_for, track_ball
from src.tracking.player_tracker import track_players

MATCH_SEC = 2.0
CLIP_FRAMES = {"wide": 750, "drone": 900}     # 30 sn'lik bir parçadaki kare sayısı


def global_start(video: Path, cam: str) -> int:
    """Klibin ilk karesinin maç boyunca global kare numarası."""
    start_sec = int(re.search(r"_(\d{4})_\d{4}$", Path(video).stem).group(1))
    return start_sec // 30 * CLIP_FRAMES[cam]


def gt_events(drone_video: Path, fps: float) -> pd.DataFrame:
    """Drone GT top + oyuncu konumlarından olaylar (drone klip kareleri)."""
    src = VideoSource(drone_video)
    m = src.field_model()
    ball = load_ball_gt(drone_video, src)
    F = np.full((len(ball), 2), np.nan)
    ok = ball.x.notna().to_numpy()
    F[ok] = m.to_field(ball.loc[ok, ["x", "y"]].to_numpy())
    pl = load_players_gt(drone_video, src)
    P = m.to_field(np.c_[pl.left + pl.w / 2, pl.top + pl.h / 2])
    pl["field_x"], pl["field_y"] = P[:, 0], P[:, 1]
    by_f = {f: g for f, g in pl.groupby("frame")}
    pos = dict(zip(ball.index, F))
    look = int(config.EVENT_LAST_TOUCH_SEC * fps)

    def last_touch(frame):
        best = (np.inf, None)
        for f in range(frame, frame - look, -1):
            g, b = by_f.get(f), pos.get(f)
            if g is None or b is None or np.isnan(b[0]):
                continue
            d = np.hypot(g.field_x - b[0], g.field_y - b[1]).to_numpy()
            k = int(np.argmin(d))
            if d[k] < best[0]:
                best = (d[k], int(g.team.iloc[k]))
        return best[1] if best[0] <= config.EVENT_TOUCH_DIST_M else None

    med = pl.groupby("team").field_x.median()
    defending = lambda gx: int((med - gx).abs().idxmin())
    # GT konumları doğru olduğundan kısa çıkışlar da gerçektir
    return detect_events(ball.index.to_numpy(), F[:, 0], F[:, 1], fps, last_touch, defending,
                         min_out_sec=0.5)


def _same(a: str, b: str) -> bool:
    return a == b or ("KORNER/AUT" in (a, b) and {a, b} <= {"KORNER", "AUT", "KORNER/AUT"})


def match_events(pred: pd.DataFrame, gt: pd.DataFrame, fps: float) -> dict:
    tol = MATCH_SEC * fps
    used, tp = set(), []
    for i, g in gt.iterrows():
        cands = [(abs(p.frame - g.frame), j) for j, p in pred.iterrows()
                 if j not in used and _same(p.event, g.event) and abs(p.frame - g.frame) <= tol]
        if cands:
            d, j = min(cands)
            used.add(j)
            tp.append((i, j, d / fps))
    out = {"GT olay": len(gt), "bulunan": len(pred), "doğru": len(tp),
           "kesinlik": len(tp) / max(1, len(pred)), "duyarlılık": len(tp) / max(1, len(gt)),
           "ort. zaman farkı (sn)": float(np.mean([t for *_, t in tp])) if tp else np.nan}
    for kind in ["TAÇ", "GOL", "KORNER", "AUT"]:
        g_k = gt[gt.event == kind]
        hit = sum(1 for i, *_ in tp if gt.loc[i, "event"] == kind)
        out[f"{kind} (bulunan/GT)"] = f"{hit}/{len(g_k)}"
    return out


def drone_to_cam(video: Path, cam: str, drone_video: Path) -> int:
    """Drone karesini bu kameranın karesine çeviren kayma. Çift kamerada saat kayması düzeltilmiş olanı
    (multicam.find_partner; drone ~%0.1 fazla kare kaydediyor, maç sonuna doğru ~1.8 sn)."""
    if cam != "drone":
        from src.tracking.multicam import find_partner
        p = find_partner(VideoSource(video))
        if p is not None:
            return -p[1]
    return global_start(drone_video, "drone") - global_start(video, cam)


def evaluate_clip(cam: str, video: Path, drone_video: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    src = VideoSource(video)
    fps = src.fps
    g = gt_events(drone_video, VideoSource(drone_video).fps).copy()
    g["frame"] = g.frame + drone_to_cam(video, cam, drone_video)
    g = g[(g.frame >= 0) & (g.frame < src.info.frame_count)]
    g["t_sec"] = g.frame / fps
    pt = track_players(detect_video_players(src), src.field_model(), fps, src.camera)
    track = track_ball(src, pt)
    air = None
    if src.camera.get("EVENT_USE_AIRBORNE"):
        air = airborne_frames(track, ball_candidates_for(src), src.field_model(), config.EVENT_AIRBORNE_RATIO)
    pred = events_from_track(track, src.field_model(), fps, pt,
                             min_out_sec=src.camera.get("EVENT_MIN_OUT_SEC"), airborne=air,
                             candidates=ball_candidates_for(src),
                             statuses=src.camera.get("EVENT_TRACK_STATUSES"))
    from src.tracking.multicam import partner_events
    pe = partner_events(src, src.info.frame_count, log=lambda *a: None)   # çift kamera: drone kararları
    if pe is not None:
        pred = pe
    return match_events(pred, g.reset_index(drop=True), fps), pred, g


def evaluate_oracle_wide(video: Path, drone_video: Path) -> dict:
    """Olay kuralları yan açının kendi GT top konumlarıyla (kusursuz takip varsayımı)."""
    src = VideoSource(video)
    fps, m = src.fps, src.field_model()
    ball = load_ball_gt(video, src)
    F = np.full((len(ball), 2), np.nan)
    ok = ball.x.notna().to_numpy() & (ball.y < src.info.height - 25).to_numpy()
    # Zemine değen nokta: GT kutusunun alt kenarı
    F[ok] = m.to_field(np.c_[ball.x[ok], ball.y[ok] + ball.h[ok] / 2])
    pred = detect_events(ball.index.to_numpy(), F[:, 0], F[:, 1], fps,
                         min_out_sec=src.camera.get("EVENT_MIN_OUT_SEC"))
    g = gt_events(drone_video, VideoSource(drone_video).fps).copy()
    g["frame"] = g.frame + drone_to_cam(video, "wide", drone_video)
    g = g[(g.frame >= 0) & (g.frame < src.info.frame_count)].reset_index(drop=True)
    return match_events(pred, g, fps)


def main() -> None:
    rows = {}
    for clip, vids in [("1. klip (0-2 dk)", config.TEST_VIDEOS), ("2. klip (gol)", config.GOAL_VIDEOS)]:
        for cam in ["wide", "drone"]:
            r, pred, g = evaluate_clip(cam, vids[cam], vids["drone"])
            rows[f"{clip} {cam}"] = r
            print(f"\n== {clip} / {cam}")
            print("GT olaylar:\n", g[["t_sec", "event", "x", "y", "detail"]].round(1).to_string(index=False))
            print("Bulunan olaylar:\n", pred[["t_sec", "event", "x", "y", "detail"]].round(1).to_string(index=False))
        rows[f"{clip} wide (ideal takip)"] = evaluate_oracle_wide(vids["wide"], vids["drone"])
    print()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(rows).T)


if __name__ == "__main__":
    main()
