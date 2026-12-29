"""
Kurgulanmış (sosyal medya) halı saha klibi analizi — "zorlu örnek".

Bu tür videolarda sistemin varsayımları bozulur:
  - Dikey (9:16) pencere, balık gözü bir halı saha kamerasının görüntüsünden
    kesilmiş ve oyunu izlemek için ara ara KAYDIRILMIŞ (kurgu)
  - Kalibrasyon noktası, saha ölçüsü ve doğru cevap (etiket) yok
  - Üstüne yazı ve logo eklenmiş, sonunda logo animasyonu var

Yaklaşım:
  1. Kamera penceresinin sabit kaldığı parçalar bulunur: ardışık kareler arasındaki
     genel kayma FAZ KORELASYONU (cv2.phaseCorrelate, Fourier dönüşümü tabanlı
     öteleme tahmini) ile ölçülür; kayma < eşik olan uzun aralıklar "sabit parça".
  2. Her sabit parçada, o parçanın karelerinin medyanı = boş saha (arka plan);
     fark + morfoloji + bağlantılı bileşenler -> oyuncu lekeleri. Ayakları çim
     üzerinde olmayan lekeler (ön plandaki tel örgü, yapraklar) atılır.
  3. Takımlar: gövde renginin (Lab) K-means ile 3 kümeye ayrılması; kutu, kümenin
     gerçek forma rengiyle çizilir.
  4. Parça içinde oyuncu takibi (Adım 7 takipçisi, görüntü pikselinde).
  Kısa parçalar (< MIN_SEGMENT_SEC) ve kayma anları "analiz yok" olarak işaretlenir.

    python -m src.extensions.edited_clip_analysis                       # pencere + kayıt
    python -m src.extensions.edited_clip_analysis --no-window
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config
from src.preprocessing.frame_utils import VideoWriter, _run_ffmpeg, get_video_info, iter_frames
from src.tracking.player_tracker import track_players

VIDEO = config.RAW_VIDEO_DIR / "halisaha_gol.mp4"
PLAY_END_SEC = 12.2              # sonrası logo animasyonu
MOTION_PX = 1.5                  # kareler arası kayma bundan büyükse pencere hareket ediyor
MIN_SEGMENT_SEC = 1.5            # daha kısa sabit parçalarda arka plan çıkarılamaz
FG_THRESH = 28
MIN_AREA, MIN_H = 150, 25
N_KITS = 3                       # iki takım + kaleci


def overlay_mask(h: int, w: int) -> np.ndarray:
    """Videoya sonradan eklenmiş yazı ve logo bölgeleri (analiz dışı)."""
    m = np.full((h, w), 255, np.uint8)
    m[int(h * 0.81):int(h * 0.97)] = 0
    m[int(h * 0.03):int(h * 0.12), int(w * 0.77):int(w * 0.99)] = 0
    return m


def find_static_segments(frames: dict[int, np.ndarray], fps: float) -> list[tuple[int, int]]:
    keys = sorted(frames)
    small = {i: cv2.cvtColor(cv2.resize(frames[i], (180, 320)), cv2.COLOR_BGR2GRAY).astype(np.float32)
             for i in keys}
    for g in small.values():                          # yazı/logo korelasyonu bozmasın
        g[262:305] = 0
        g[10:35, 140:175] = 0
    moving = [False]
    for a, b in zip(keys, keys[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(small[a], small[b])
        moving.append(np.hypot(dx, dy) * 4 > MOTION_PX)
    segs, i = [], 0
    while i < len(keys):
        if moving[i]:
            i += 1
            continue
        j = i
        while j < len(keys) and not moving[j]:
            j += 1
        if (j - i) >= MIN_SEGMENT_SEC * fps:
            segs.append((keys[i], keys[j - 1]))
        i = j
    return segs


def grass_region(bg: np.ndarray) -> np.ndarray:
    """Arka plandaki en büyük çim bölgesi (tel örgü, yapraklar, tribün hariç)."""
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (30, 90, 60), (70, 255, 255))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n <= 1:
        return g
    return np.where(lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)


def detect_segment(frames: dict[int, np.ndarray], a: int, b: int) -> pd.DataFrame:
    idx = list(range(a, b + 1))
    bg = np.median(np.stack([frames[i] for i in idx[::2]]), axis=0).astype(np.uint8)
    h, w = bg.shape[:2]
    field = cv2.dilate(grass_region(bg), np.ones((15, 15), np.uint8))
    ov = overlay_mask(h, w)
    rows = []
    for i in idx:
        f = frames[i]
        fg = ((cv2.absdiff(f, bg).max(axis=2) > FG_THRESH) & (ov > 0)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 11)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
        labc = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        for k in range(1, n):
            x, y, bw, bh, area = st[k]
            if area < MIN_AREA or bh < MIN_H or bw > 2.5 * bh:
                continue
            fx, fy = min(x + bw // 2, w - 1), min(y + bh - 1, h - 1)
            if not field[fy, fx]:                       # ayaklar çimde değil
                continue
            ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == k)
            torso = (ys > 0.15 * bh) & (ys < 0.55 * bh)
            rows.append((i, x + bw / 2, y + bh, x, y, bw, bh,
                         *kit_features(labc[y + ys[torso], x + xs[torso]])))
    det = pd.DataFrame(rows, columns=["frame", "x", "y", "left", "top", "w", "h"] + KIT_FEATURES)
    return drop_too_small(det)


KIT_FEATURES = ["dark", "bright", "yellow", "L", "a", "b"]


def kit_features(px: np.ndarray) -> list[float]:
    """
    Forma karakteri (Lab pikselleri). Tek bir medyan renk çime karışan küçük
    oyuncularda anlamsızlaşıyor; oranlar daha sağlam:
      dark   : koyu piksel oranı (lacivert forma)
      bright : parlak, açık yeşil piksel oranı (fosforlu yelek)
      yellow : sarı piksel oranı (sarı-siyah kaleci forması)
    """
    if len(px) < 6:
        return [np.nan] * len(KIT_FEATURES)
    L, a, b = px[:, 0].astype(float), px[:, 1].astype(float), px[:, 2].astype(float)
    return [float((L < 90).mean()), float(((L > 165) & (a < 118)).mean()),
            float(((b >= 150) & (a >= 114) & (L > 110)).mean()), float(np.median(L)), float(np.median(a)),
            float(np.median(b))]


def drop_too_small(det: pd.DataFrame) -> pd.DataFrame:
    """
    Kalibrasyonsuz boyut kontrolü: kameraya yaklaştıkça (görüntüde aşağı) oyuncular
    büyür. Parçadaki büyük (güvenilir) tespitlerden boy ~ a + b * ayak_y doğrusu
    uydurulur; beklenenin yarısından kısa lekeler (tel örgü, yaprak, gürültü) atılır.
    """
    if len(det) < 20:
        return det
    big = det[det.h >= det.h.quantile(0.5)]
    b, a = np.polyfit(big.y, big.h, 1)
    expected = np.maximum(a + b * det.y, MIN_H)
    return det[det.h >= 0.5 * expected].reset_index(drop=True)


KIT_NAMES = {"lacivert": (140, 40, 20), "fosforlu yesil": (60, 255, 170), "kaleci (sari-siyah)": (0, 215, 255)}


def assign_kits(det: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, tuple[int, int, int]], dict[int, str]]:
    """
    Kaleci kuralla: çizgili sarı-siyah forma hem sarı hem koyu piksel içerir
    (tek kişi; 3 kümeli K-means'te "sarı" kümesi karışık örneklerin çöp kutusuna
    dönüşüyordu). Kalan oyuncular iki takıma K-means (k=2) ile ayrılır:
    koyu oranı yüksek küme lacivert, diğeri fosforlu yeşil.
    """
    from sklearn.cluster import KMeans

    det = det.copy()
    det["team"] = -1
    ok = det[["dark", "bright", "yellow"]].notna().all(axis=1)
    keeper = ok & (det.yellow >= KEEPER_YELLOW) & (det.dark >= KEEPER_DARK)
    field = ok & ~keeper
    feats = ["dark", "bright"]
    km = KMeans(2, n_init=10, random_state=0).fit(det.loc[field, feats].to_numpy(np.float32))
    det.loc[field, "team"] = km.labels_
    navy = int(np.argmax(km.cluster_centers_[:, 0]))
    det.loc[keeper, "team"] = 2
    names = {navy: "lacivert", 1 - navy: "fosforlu yesil", 2: "kaleci (sari-siyah)"}
    return det, {c: KIT_NAMES[n] for c, n in names.items()}, names


# Ölçülen (bu videonun ışığında): kaleci sarısı Lab a≈119 b≈156; çim a 99-110, yelek a 102-111
KEEPER_YELLOW, KEEPER_DARK = 0.25, 0.04


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    info = get_video_info(args.video)
    fps = info.fps
    frames = {i: f for i, f in iter_frames(args.video, end_frame=int(PLAY_END_SEC * fps))}
    segs = find_static_segments(frames, fps)
    print("Analiz edilebilen sabit parçalar:", [(round(a / fps, 1), round(b / fps, 1)) for a, b in segs])

    det = pd.concat([detect_segment(frames, a, b) for a, b in segs], ignore_index=True)
    det, kit_colors, kit_names = assign_kits(det)
    tracks = []
    for n, (a, b) in enumerate(segs):
        d = det[det.frame.between(a, b)].copy()
        d["frame"] -= a
        t = track_players(d.dropna(subset=["dark"]).reset_index(drop=True))
        t["frame"] += a
        t["player_id"] += 1000 * n
        tracks.append(t)
    tracks = pd.concat(tracks, ignore_index=True) if tracks else pd.DataFrame()
    print(f"Oyuncu tespiti: {len(det)} kutu, {tracks.player_id.nunique() if len(tracks) else 0} iz")
    print("Forma kümeleri:", {kit_names[c]: int((det.team == c).sum()) for c in kit_names})

    out_path = config.OUTPUT_DIR / "halisaha_analiz.mp4"
    by_frame = dict(tuple(tracks.groupby("frame"))) if len(tracks) else {}
    seg_of = {i: n for n, (a, b) in enumerate(segs) for i in range(a, b + 1)}
    win = "Halı saha klibi (q: çık, boşluk: duraklat)"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(win, 450, 800)
    paused = False
    with VideoWriter(out_path, fps) as wr:
        for i in sorted(frames):
            vis = frames[i].copy()
            if i in seg_of:
                for r in by_frame.get(i, pd.DataFrame()).itertuples():
                    c = kit_colors.get(int(r.team), (200, 200, 200))
                    p0, p1 = (int(r.left), int(r.top)), (int(r.left + r.w), int(r.top + r.h))
                    cv2.rectangle(vis, p0, p1, c, 3)
                    cv2.rectangle(vis, p0, p1, (0, 0, 0), 1)
                    cv2.putText(vis, str(int(r.player_id) % 1000), (p0[0], p0[1] - 4), 0, 0.6, (255, 255, 255), 2)
                label, col = f"parca {seg_of[i] + 1}/{len(segs)}: analiz", (0, 255, 0)
            else:
                label, col = "kamera hareketli - analiz yok", (0, 0, 255)
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(vis, f"{i / fps:5.1f}s  {label}", (8, 28), 0, 0.8, col, 2)
            wr.write(vis)
            if not args.no_window:
                cv2.imshow(win, vis)
                k = cv2.waitKey(0 if paused else int(1000 / fps)) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord(" "):
                    paused = not paused
    tmp = out_path.with_name("tmp_" + out_path.name)
    out_path.replace(tmp)
    try:
        _run_ffmpeg(["-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_path)])
        tmp.unlink()
    except RuntimeError:
        tmp.replace(out_path)
    cv2.destroyAllWindows()
    print("Kaydedildi:", out_path)


if __name__ == "__main__":
    main()
