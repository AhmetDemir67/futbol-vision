"""
FutbolAI — herhangi bir futbol videosunu analiz et (kalibrasyonsuz, elle ayar yok).

    python analyze.py VIDEO.mp4                 # pencere + kayıt
    python analyze.py VIDEO.mp4 --no-window
    python analyze.py VIDEO.mp4 --max-sec 60    # sadece ilk 60 saniye

Çıktılar (data/output/):
    <ad>_analiz.mp4     işaretlenmiş video (saha, oyuncular, top, saha haritası)
    <ad>_oyuncular.csv  her karede her oyuncu (kimlik, takım, konum)
    <ad>_top.csv        her karede top konumu (tespit / tahmin)
    <ad>_ozet.json      videodan öğrenilenler ve sayılar

Videodan otomatik bulunanlar: çim rengi, oyun olmayan kareler (logo, yakın
çekim), kamera hareketi ve kurgu kesmeleri, eklenmiş yazı/logo, oyuncu boyu
(perspektif), takım renkleri, saha sınırı ve çizgileri, top.
Ayrıntı: src/auto/scene.py, players.py, ball.py, pitch.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config
from src.auto.ball import score_candidates, track_ball
from src.auto.pitch import field_lines, field_mask, shot_panorama, view_polygon
from src.auto.players import assign_teams, assign_track_teams, detect_all, size_models, track_all
from src.auto.scene import analyze_scene
from src.detection.player_detector import TEAM_OTHER
from src.preprocessing.frame_utils import VideoWriter, _run_ffmpeg, iter_frames

OTHER_COLOR = (255, 0, 255)
BALL_COLOR = (0, 0, 255)
TRAIL_COLOR = (0, 165, 255)


def color_name(lab) -> str:
    """Forma renginin (OpenCV Lab) Türkçe adı: ton açısı ve doygunluktan."""
    L, a, b = float(lab[0]), float(lab[1]) - 128, float(lab[2]) - 128
    chroma = np.hypot(a, b)
    if chroma < 10:
        return "beyaz" if L > 175 else "siyah" if L < 60 else "gri"
    hue = np.degrees(np.arctan2(b, a)) % 360
    for lim, name in [(50, "kırmızı"), (75, "turuncu"), (110, "sarı"), (195, "yeşil"),
                      (240, "turkuaz"), (305, "mavi"), (345, "mor"), (360, "kırmızı")]:
        if hue < lim:
            break
    return ("koyu " if L < 80 else "açık " if L > 180 else "") + name


def draw_color(lab) -> tuple[int, int, int]:
    """Forma rengini ekranda seçilebilir yap: doygunluk ve parlaklığı artır."""
    bgr = cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2BGR)
    h, s, v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    s = s if s < 40 else max(s, 170)
    v = max(v, 170)
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def ascii_tr(t: str) -> str:
    """OpenCV yazı tipi Türkçe karakter çizemez."""
    return t.translate(str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC"))


def draw_pitch(vis: np.ndarray, sc, i: int, inv: float) -> None:
    """Saha sınırı (beyaz) ve bulunan saha çizgileri (sarı)."""
    img = sc.frames[i]
    fm = field_mask(sc, img)
    cs, _ = cv2.findContours(fm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lw = max(1, int(inv))
    if cs:
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True)
        cv2.polylines(vis, [(c * inv).astype(np.int32)], True, (255, 255, 255), lw)
    for x1, y1, x2, y2 in field_lines(sc, img, fm):
        cv2.line(vis, (int(x1 * inv), int(y1 * inv)), (int(x2 * inv), int(y2 * inv)), (0, 255, 255), lw)


def draw_ball(vis: np.ndarray, sc, ball_at: pd.DataFrame, i: int, inv: float, th: int) -> None:
    """
    Top + son 0.6 sn'lik izi. İz noktaları çekim hizalı koordinattan BU karenin
    görüntüsüne çevrilir: kamera kaysa da iz sahada doğru yerde kalır.
    Dolu kırmızı halka = görüldü, ince turuncu = tahmin (görünmüyor).
    """
    back = [f for f in range(i - int(0.6 * sc.fps), i + 1) if f in ball_at.index and sc.shot[f] == sc.shot[i]]
    if not back:
        return
    Ci = np.linalg.inv(sc.C[i])
    pts = [(Ci @ [ball_at.at[f, "sx"], ball_at.at[f, "sy"], 1])[:2] * inv for f in back]
    for p, q in zip(pts, pts[1:]):
        cv2.line(vis, tuple(map(int, p)), tuple(map(int, q)), TRAIL_COLOR, th)
    if back[-1] == i:
        r = max(6, int(6 * inv))
        p = tuple(map(int, pts[-1]))
        if ball_at.at[i, "status"] == "detected":
            cv2.circle(vis, p, r, BALL_COLOR, th + 1)
        else:
            cv2.circle(vis, p, r, TRAIL_COLOR, 1)


def draw_minimap(vis: np.ndarray, sc, pano, rows: pd.DataFrame, ball_at: pd.DataFrame, i: int,
                 teams: dict, inv: float) -> None:
    """Çekim panoraması: kameranın o an gördüğü bölge (dörtgen), oyuncular, top."""
    img = cv2.resize(pano.image, None, fx=inv, fy=inv, interpolation=cv2.INTER_LINEAR)
    M = np.diag([inv, inv, 1.0]) @ pano.M
    lw = max(1, int(inv))
    cv2.polylines(img, [(view_polygon(sc, i, pano) * inv).astype(np.int32)], True, (255, 255, 255), lw)
    r = max(3, int(3 * inv))
    for p in rows.itertuples():
        q = M @ [p.sx, p.sy, 1]
        cv2.circle(img, (int(q[0]), int(q[1])), r, teams.get(int(p.team), teams[TEAM_OTHER])["renk"], -1)
    if i in ball_at.index:
        q = M @ [ball_at.at[i, "sx"], ball_at.at[i, "sy"], 1]
        cv2.circle(img, (int(q[0]), int(q[1])), r, BALL_COLOR, -1)
        cv2.circle(img, (int(q[0]), int(q[1])), r, (255, 255, 255), 1)
    h, w = img.shape[:2]
    Hh, Ww = vis.shape[:2]
    x0 = (Ww - w) // 2
    y0 = int(45 * inv) if pano.top else Hh - h - int(5 * inv)
    if y0 < 0 or w > Ww:
        return
    roi = vis[y0:y0 + h, x0:x0 + w]
    cv2.addWeighted(img, 0.85, roi, 0.15, 0, roi)
    cv2.rectangle(vis, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-sec", type=float, default=None)
    args = ap.parse_args()
    path = Path(args.video)
    t0 = time.time()

    print("1) Sahne çözümlemesi")
    sc = analyze_scene(path, args.max_sec)
    if not sc.shots():
        print("Analiz edilebilir oyun görüntüsü bulunamadı (çim yok veya kamera sürekli kesiliyor).")
        return
    print("2) Oyuncu ve top adayları")
    det, hists, ball_cands = detect_all(sc)
    det = assign_teams(det, hists)
    print("3) Takip ve takım ataması")
    tracks = track_all(sc, det)
    tracks, team_lab = assign_track_teams(tracks, det, hists)
    print("4) Top takibi")
    ball_cands = score_candidates(sc, ball_cands, size_models(sc, det), tracks)
    ball = track_ball(sc, ball_cands)

    teams = {}
    for c in (0, 1):
        lab = team_lab.get(c, np.array([128.0, 128, 128]))
        teams[c] = {"ad": color_name(lab), "renk": draw_color(lab),
                    "iz": int(tracks[tracks.team == c].player_id.nunique()) if len(tracks) else 0}
    if teams[0]["ad"] == teams[1]["ad"]:
        teams[0]["ad"] += " (A)"
        teams[1]["ad"] += " (B)"
    teams[TEAM_OTHER] = {"ad": "diğer (kaleci/hakem)", "renk": OTHER_COLOR,
                         "iz": int(tracks[tracks.team == TEAM_OTHER].player_id.nunique()) if len(tracks) else 0}

    stem = path.stem
    out_dir = config.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    inv = 1 / sc.scale
    if len(tracks):
        csv = tracks[["frame", "player_id", "team", "x", "y", "w", "h", "status", "shot"]].copy()
        csv[["x", "y", "w", "h"]] *= inv
        csv.insert(1, "sn", (csv.frame / sc.fps).round(3))
        csv.to_csv(out_dir / f"{stem}_oyuncular.csv", index=False)
    if len(ball):
        bc = ball[["frame", "x", "y", "status", "shot"]].copy()
        bc[["x", "y"]] *= inv
        bc.insert(1, "sn", (bc.frame / sc.fps).round(3))
        bc.to_csv(out_dir / f"{stem}_top.csv", index=False)
    n_an = max(1, int((sc.shot >= 0).sum()))
    summary = {
        "video": str(path), "sure_sn": round(sc.n / sc.fps, 1), "fps": sc.fps,
        "oyun_goruntusu_orani": round(float(sc.play.mean()), 3),
        "analiz_edilen_oran": round(float((sc.shot >= 0).mean()), 3),
        "kamera": "hareketli" if sc.camera_moves else "sabit",
        "cekimler_sn": [[round(a / sc.fps, 2), round(b / sc.fps, 2)] for a, b in sc.shots()],
        "yazi_logo_maskesi_orani": round(float((sc.overlay > 0).mean()), 3),
        "cim_tonu_hue": list(map(int, sc.grass[:2])),
        "tespit_sayisi": int(len(det)),
        "takimlar": {teams[c]["ad"]: {"kare_x_oyuncu": int((tracks.team == c).sum()) if len(tracks) else 0,
                                      "iz": teams[c]["iz"]} for c in teams},
        "top": {"gorulen_kare_orani": round(int((ball.status == "detected").sum()) / n_an, 3) if len(ball) else 0,
                "tahmin_kare_orani": round(int((ball.status == "predicted").sum()) / n_an, 3) if len(ball) else 0,
                "aday_sayisi": int(len(ball_cands))},
    }
    (out_dir / f"{stem}_ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nÖZET")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"  süre: {time.time() - t0:.0f} sn")

    print("5) Video yazılıyor")
    out_path = out_dir / f"{stem}_analiz.mp4"
    by_frame = dict(tuple(tracks.groupby("frame"))) if len(tracks) else {}
    ball_at = ball.set_index("frame") if len(ball) else pd.DataFrame()
    shot_ranges = sc.shots()
    H, W = sc.frames.shape[1:3]
    panos = {}
    for n, (a, b) in enumerate(shot_ranges):
        pano = shot_panorama(sc, a, b, int(0.95 * W), int(0.22 * H))
        # harita oyuncuların üstünü örtmesin: sahanın daha az göründüğü banda (üst / alt)
        fm = field_mask(sc, sc.frames[(a + b) // 2]) > 0
        hh = pano.image.shape[0]
        pano.top = fm[int(0.05 * H):int(0.05 * H) + hh].mean() < fm[H - hh:].mean()
        panos[n] = pano
    win = f"FutbolAI - {stem} (q: çık, boşluk: duraklat)"
    paused = False
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    with VideoWriter(out_path, sc.fps) as wr:
        for i, frame in iter_frames(path, end_frame=sc.n):
            vis = frame
            th = max(2, int(round(2 * inv)))
            fs = 0.5 * inv
            shot = sc.shot[i]
            rows = by_frame.get(i, pd.DataFrame())
            if shot >= 0:
                draw_pitch(vis, sc, i, inv)
            for r in rows.itertuples():
                c = teams.get(int(r.team), teams[TEAM_OTHER])["renk"]
                p0 = (int(r.left * inv), int(r.top * inv))
                p1 = (int((r.left + r.w) * inv), int((r.top + r.h) * inv))
                cv2.rectangle(vis, p0, p1, c, th if r.status == "detected" else 1)
                cv2.putText(vis, str(int(r.player_id) % 1000), (p0[0], p0[1] - 4), 0, fs, (255, 255, 255), th)
            if shot >= 0 and len(ball_at):
                draw_ball(vis, sc, ball_at, i, inv, th)
            if shot >= 0:
                draw_minimap(vis, sc, panos[shot], rows, ball_at, i, teams, inv)
                label, col = f"cekim {shot + 1}/{len(shot_ranges)}: analiz", (0, 255, 0)
            elif not sc.play[i]:
                label, col = "oyun goruntusu degil", (0, 0, 255)
            else:
                label, col = "kesme / cok kisa cekim", (0, 0, 255)
            bar = int(40 * inv / 2)
            cv2.rectangle(vis, (0, 0), (vis.shape[1], bar), (0, 0, 0), -1)
            cv2.putText(vis, f"{i / sc.fps:5.1f}s  {label}", (8, int(bar * 0.72)), 0, fs * 1.4, col, th)
            x = vis.shape[1] - int(10 * inv)
            for k_, c in enumerate((0, 1, TEAM_OTHER)):          # lejant
                txt = ascii_tr(teams[c]["ad"])
                (tw, _), _ = cv2.getTextSize(txt, 0, fs, th)
                cv2.putText(vis, txt, (x - tw, int(bar * 0.72) + bar * (1 + k_)), 0, fs, teams[c]["renk"], th)
            wr.write(vis)
            if not args.no_window:
                cv2.imshow(win, vis)
                k = cv2.waitKey(0 if paused else max(1, int(1000 / sc.fps))) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord(" "):
                    paused = not paused
    tmp = out_path.with_name("tmp_" + out_path.name)
    out_path.replace(tmp)
    try:
        _run_ffmpeg(["-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out_path)])
        tmp.unlink()
    except RuntimeError:
        tmp.replace(out_path)
    cv2.destroyAllWindows()
    print("Kaydedildi:", out_path)


if __name__ == "__main__":
    main()
