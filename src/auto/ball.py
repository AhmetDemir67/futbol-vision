"""
Genel analiz — top (kalibrasyonsuz, hareketli kamerada).

Metre bilinmediği için bütün ölçüler OYUNCU BOYU biriminde (videodan öğrenilen
perspektif boy modeli: boy ~ a + b * y):
  - Beklenen top çapı  = BALL_TO_PLAYER x oyuncu boyu  (22 cm / ~1.8 m ~ 0.12)
  - En yüksek top hızı = VMAX_H oyuncu boyu / kare  (30 m/s, 25 fps ~ 0.7 boy/kare)

1) Aday bulma (her kare, oyuncu tespitiyle aynı geçişte):
     a) Hareket maskesindeki küçük lekeler (yuvarlanan / uçan top)
     b) L (aydınlık) kanalında beyaz TOP-HAT: çevresinden parlak küçük nesneler
        (duran top). Top-hat = görüntü - açma(görüntü); yapı elemanından küçük
        parlak şeyleri bırakır. Sahadaki sabit çizgi parçaları "sabit nesne"
        maskesiyle, uzun ince parçalar doluluk oranıyla elenir.
2) Puan: boyut uyumu (beklenen çapa göre, log-normal), yuvarlaklık (en-boy oranı,
   doluluk), beyazlık, hareket. Oyuncu kutusunun üst %75'indeki adaylar (şort,
   çorap, forma numarası) atılır; ayak hizası serbest (top ayakta).
3) Yol seçimi: kamera hareketinden arındırılmış (çekim hizalı) koordinatlarda
   dinamik programlama — adaylar düğüm, fiziksel olarak mümkün geçişler kenar,
   en yüksek toplam puanlı yol (Viterbi benzeri "en uzun yol"). Boşluklar
   Kalman + RTS yumuşatma ile doldurulur.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src.auto.scene import Scene
from src.tracking.ball_tracker import _kalman_smooth

BALL_TO_PLAYER = 0.12
MAX_DIAM_FRAC = 0.05          # görüntü yüksekliğinin bu kadarından büyük leke top değil
TOPHAT_FRAC = 0.03            # top-hat yapı elemanı (x yükseklik)
TOPHAT_THRESH = 35
MIN_FILL = 0.35               # leke alanı / çevrel daire alanı
MIN_ASPECT = 0.5
RING_SAMPLES = 16
MIN_WHITE = 0.25              # leke piksellerinin en az bu kadarı beyaz olmalı
MIN_RING_GRASS = 0.4          # çevre halkasının en az bu kadarı çim olmalı
PLAYER_SUPPRESS = 0.75        # oyuncu kutusunun üstten bu kısmındaki adaylar atılır
HEAD_MARGIN = 0.25            # kutunun bu kadar (x boy) üstü de gövde sayılır
ALONE_H = 0.3                 # en yakın oyuncuya >= bu kadar boy uzaklık = yalnız
ALONE_BONUS = 0.1
FOOT_PENALTY = 0.15           # ayak hizasındaki adaya puan cezası (beyaz ayakkabı / çorap)
TOP_K = 12                    # kare başına tutulan en iyi aday
VMAX_H = 1.0                  # boy / kare
MAX_GAP_SEC = 0.5             # DP'de bir düğümden en fazla bu kadar sonraki kareye geçiş
SCORE_BIAS = 0.55             # düğüm ödülü = puan - bias (bundan düşük adaylar yolu uzatmaz)
DIST_W = 0.25                 # (boy / kare) başına maliyet
GAP_PENALTY = 0.04            # atlanan kare başına
JUMP_PENALTY = 1.5            # zinciri kırıp başka yerden devam etme cezası
HOLD_MAX_SEC = 1.0            # segmentler arası bu kadar kısa boşluk doğrusal doldurulur


def frame_candidates(sc: Scene, t: int, f: np.ndarray, motion: np.ndarray,
                     static: np.ndarray, field: np.ndarray) -> list[tuple]:
    H, W = f.shape[:2]
    max_d = MAX_DIAM_FRAC * H
    k = int(TOPHAT_FRAC * H) | 1
    L = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[:, :, 0]
    tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    free = (sc.overlay == 0) & (field > 0)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    # duran top: çevresinden parlak VE beyaz (parlayan sentetik çim beneği yeşildir)
    white = sc.white_mask(f, hsv)
    bright = (tophat > TOPHAT_THRESH) & white & free & (static == 0)
    mov = motion & free
    # halka "boş" = hareket etmeyen çim. Sadece renk yetmez: fosforlu yelek çim
    # tonundadır; sadece hareket de yetmez: duran oyuncu hareket maskesinde yoktur
    empty = (sc.grass_mask(f) > 0) & ~cv2.dilate(motion.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ang = np.linspace(0, 2 * np.pi, RING_SAMPLES, endpoint=False)
    rows = []
    for mask, is_motion in ((mov, 1), (bright & ~mov, 0)):
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            x, y, w, h, area = st[c]
            d = max(w, h)
            if area < 3 or d > max_d:
                continue
            aspect = min(w, h) / d
            fill = area / (np.pi * (d / 2) ** 2)
            if aspect < MIN_ASPECT or fill < MIN_FILL:
                continue
            # çevre halkası: topun etrafı boş çimdir; kafa / yelek / ayakkabının etrafı vücut
            rr = 0.8 * d + 2
            cx, cy = cen[c]
            xs = np.clip((cx + rr * np.cos(ang)).astype(int), 0, W - 1)
            ys = np.clip((cy + rr * np.sin(ang)).astype(int), 0, H - 1)
            ring = float(empty[ys, xs].mean())
            if ring < MIN_RING_GRASS:
                continue
            inside = lab[y:y + h, x:x + w] == c
            if white[y:y + h, x:x + w][inside].mean() < MIN_WHITE:     # top (çoğunlukla) beyazdır
                continue
            px = hsv[y:y + h, x:x + w][inside]
            s, v = px[:, 1].mean(), px[:, 2].mean()
            rows.append((t, cx, cy, d, aspect, min(fill, 1.0), s, v, is_motion, ring))
    return rows


CAND_COLUMNS = ["frame", "x", "y", "d", "aspect", "fill", "sat", "val", "motion", "ring"]


def score_candidates(sc: Scene, cands: pd.DataFrame, size_models: dict, tracks: pd.DataFrame) -> pd.DataFrame:
    """Boyut / şekil / renk / hareket puanı; oyuncu gövdesindekiler atılır."""
    if cands.empty:
        return cands.assign(score=[], h_exp=[])
    c = cands.copy()
    shot = sc.shot[c.frame.to_numpy()]
    h_exp = np.full(len(c), np.nan)
    for s, (a, b) in size_models.items():
        m = shot == s
        h_exp[m] = np.maximum(a + b * (c.y.to_numpy()[m] + c.d.to_numpy()[m] / 2), 4)
    c["h_exp"] = h_exp
    c = c[c.h_exp.notna()]
    d_exp = BALL_TO_PLAYER * c.h_exp
    size = np.exp(-0.5 * (np.log(c.d / d_exp) / 0.4) ** 2)
    shape = 0.5 * c.aspect + 0.5 * np.minimum(c.fill / 0.75, 1)
    white = (1 - c.sat / 255) * (c.val / 255)
    c["score"] = 0.3 * size + 0.2 * shape + 0.1 * white + 0.15 * c.motion + 0.25 * c.ring

    if len(tracks):                                    # oyuncu gövdesindeki adaylar
        keep = np.ones(len(c), bool)
        foot = np.zeros(len(c), bool)       # ayak hizası: top olabilir ama beyaz ayakkabı da olabilir
        alone = np.zeros(len(c), bool)      # oyunculardan uzak: havadaki / serbest top
        by_f = dict(tuple(tracks[["frame", "left", "top", "w", "h"]].groupby("frame")))
        for i, (f, x, y) in enumerate(zip(c.frame, c.x, c.y)):
            p = by_f.get(f)
            if p is None:
                continue
            inx = (x >= p.left) & (x <= p.left + p.w)
            # kafa çoğu zaman kutunun hemen üstünde kalır (sisli / bulanık görüntüde ön plana girmez)
            keep[i] = not (inx & (y >= p.top - HEAD_MARGIN * p.h) & (y <= p.top + PLAYER_SUPPRESS * p.h)).any()
            if (inx & (y > p.top + PLAYER_SUPPRESS * p.h) & (y <= p.top + 1.1 * p.h)).any():
                foot[i] = True
            # yalnızlık: en yakın oyuncu kutusuna uzaklık (oyuncu boyu biriminde)
            dx = np.maximum(np.maximum(p.left - x, x - p.left - p.w), 0)
            dy = np.maximum(np.maximum(p.top - y, y - p.top - p.h), 0)
            alone[i] = (np.hypot(dx, dy) / p.h).min() >= ALONE_H
        c = c.assign(score=c.score - FOOT_PENALTY * foot + ALONE_BONUS * alone)[keep]
    # DP süresi aday sayısının karesiyle büyür: kare başına en iyi TOP_K aday yeter
    c = c.sort_values("score", ascending=False).groupby("frame").head(TOP_K).sort_values("frame")
    return c.reset_index(drop=True)


def _select_path(fr: np.ndarray, P: np.ndarray, hs: np.ndarray, reward: np.ndarray, G: int) -> list[tuple[int, int]]:
    """
    En yüksek toplam puanlı top yolu (DAG'da en uzun yol). fr: aday kareleri (sıralı),
    P: çekim hizalı konumlar, hs: konumdaki oyuncu boyu (ölçek). Dönüş: [(aday, segment)].
    """
    frames = np.unique(fr)
    idx = {f: np.nonzero(fr == f)[0] for f in frames}
    best = {}
    back = {}
    best_upto = {-1: (0.0, None)}
    prev_f = -1
    for f in frames:
        J = idx[f]
        up_val, up_node = best_upto[prev_f]
        start = up_val - JUMP_PENALTY
        b = np.full(len(J), max(0.0, start))
        bp = [(up_node, True) if (up_node is not None and start > 0) else (None, True)] * len(J)
        for k in range(1, G + 1):
            g = f - k
            if g not in best:
                continue
            I = idx[g]
            d = np.linalg.norm(P[J][:, None] - P[I][None], axis=2) / hs[I][None]      # boy birimi
            ok = d <= VMAX_H * k
            val = np.where(ok, best[g][None] - DIST_W * d / k - GAP_PENALTY * (k - 1), -np.inf)
            arg = val.argmax(1)
            v = val[np.arange(len(J)), arg]
            for j in np.nonzero(v > b)[0]:
                b[j] = v[j]
                bp[j] = (int(I[arg[j]]), False)
        b = b + reward[J]
        best[f] = b
        for jj, j in enumerate(J):
            back[int(j)] = bp[jj]
        cur = best_upto[prev_f]
        if b.max() > cur[0]:
            cur = (float(b.max()), int(J[b.argmax()]))
        best_upto[f] = cur
        prev_f = f
    path = []
    node = best_upto[prev_f][1]
    while node is not None:
        prev, jump = back[node]
        path.append((node, jump))
        node = prev
    path.reverse()
    out, seg = [], -1
    for node, jump in path:
        seg += bool(jump)
        out.append((node, seg))
    return out


def track_ball(sc: Scene, cands: pd.DataFrame) -> pd.DataFrame:
    """Çekim başına DP + Kalman/RTS. Dönüş: frame, x, y (görüntü), sx, sy (hizalı), status."""
    out = []
    G = max(1, int(MAX_GAP_SEC * sc.fps))
    for n, (a, b) in enumerate(sc.shots()):
        c = cands[cands.frame.between(a, b)].sort_values("frame").reset_index(drop=True)
        if c.empty:
            continue
        C = sc.C[c.frame.to_numpy()]
        P = np.einsum("nij,nj->ni", C, np.stack([c.x, c.y, np.ones(len(c))], 1))[:, :2]
        s = np.sqrt(np.abs(np.linalg.det(C[:, :2, :2])))
        hs = c.h_exp.to_numpy() * s
        path = _select_path(c.frame.to_numpy(), P, hs, c.score.to_numpy() - SCORE_BIAS, G)
        segs: dict[int, dict[int, tuple]] = {}
        for node, sg in path:
            segs.setdefault(sg, {})[int(c.frame[node])] = tuple(P[node])
        res = {}
        prev_end = None
        for sg in sorted(segs):
            meas = segs[sg]
            fs = sorted(meas)
            span = np.arange(fs[0], fs[-1] + 1)
            xy = _kalman_smooth(span, meas) if len(fs) > 1 else np.array([meas[fs[0]]])
            for f, p in zip(span, xy):
                res[int(f)] = (*p, "detected" if f in meas else "predicted")
            for f in fs:
                res[f] = (*meas[f], "detected")
            if prev_end is not None and 0 < fs[0] - prev_end[0] - 1 <= HOLD_MAX_SEC * sc.fps:
                p0, p1 = np.array(prev_end[1]), np.array(meas[fs[0]])
                for f in range(prev_end[0] + 1, fs[0]):
                    w = (f - prev_end[0]) / (fs[0] - prev_end[0])
                    res[f] = (*(p0 + w * (p1 - p0)), "predicted")
            prev_end = (fs[-1], meas[fs[-1]])
        for f, (sx, sy, st) in sorted(res.items()):
            x, y, _ = np.linalg.inv(sc.C[f]) @ [sx, sy, 1]
            out.append((f, x, y, sx, sy, st, n))
    return pd.DataFrame(out, columns=["frame", "x", "y", "sx", "sy", "status", "shot"])
