"""
Genel analiz — saha (kalibrasyonsuz).

1) Saha bölgesi ve çizgiler (her kare):
     - Saha = çim maskesinin en büyük parçası, kapama + delik doldurma
       (oyuncular sahanın içindeki deliklerdir). Dış konturu çizilir.
     - Çizgiler = saha içinde BEYAZ pikseller (çimden az doygun, parlak) ->
       Canny -> olasılıksal Hough (HoughLinesP). Kısa parçalar (< CHAR_LEN_FRAC)
       oyuncu kenarı / gürültüdür, atılır.
2) Saha haritası (çekim başına PANORAMA):
     Kamera hareketi (Scene.C) biliniyor: çekimdeki kareler ortak "çekim hizalı"
     düzleme çevrilip medyanları alınınca, kameranın o çekimde gördüğü sahanın
     tamamı tek resimde birleşir (mozaik). Oyuncular ve top bu harita üzerinde
     gösterilir; kameranın o an gördüğü bölge dörtgen olarak çizilir.
     Bu harita kuşbakışı DEĞİLDİR (perspektif korunur): kuşbakışı ve metre için
     saha ölçüsü + köşe noktaları gerekir (homografi).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.auto.scene import Scene

MIN_LINE_LEN_FRAC = 0.06       # görüntü köşegeninin bu kadarından kısa çizgi parçaları atılır
PANO_SAMPLES = 30
MAX_LINES = 15


def field_mask(sc: Scene, img: np.ndarray) -> np.ndarray:
    g = sc.grass_mask(img)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n <= 1:
        return g
    g = np.where(lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)
    h, w = g.shape
    ff = np.pad(g, 1)
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    return g | cv2.bitwise_not(ff[1:-1, 1:-1])


def field_lines(sc: Scene, img: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Saha çizgisi parçaları (N, 4): x1, y1, x2, y2."""
    H, W = img.shape[:2]
    # çizgi pikseli = saha içinde BEYAZ (çimden az doygun, daha parlak). Top-hat
    # (çevresinden parlak) yakındaki kalın çizgileri kaçırıyor, parlayan sentetik
    # çim dokusunu ise yakalıyordu; beyazlık ikisini de çözer.
    m = sc.white_mask(img) & (cv2.erode(field, np.ones((7, 7), np.uint8)) > 0) & (sc.overlay == 0)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    min_len = MIN_LINE_LEN_FRAC * np.hypot(H, W)
    lines = cv2.HoughLinesP(m.astype(np.uint8) * 255, 1, np.pi / 180, 40, minLineLength=min_len, maxLineGap=8)
    if lines is None:
        return np.zeros((0, 4), int)
    lines = lines.reshape(-1, 4)
    grass = sc.grass_mask(img) > 0
    keep = [ln for ln in lines if _grass_both_sides(ln, grass)]
    keep.sort(key=lambda ln: -np.hypot(ln[2] - ln[0], ln[3] - ln[1]))
    return np.array(keep[:MAX_LINES], int).reshape(-1, 4)


def _grass_both_sides(ln: np.ndarray, grass: np.ndarray, offsets=(5, 9, 15)) -> bool:
    """
    Saha çizgisi çimin ÜZERİNE boyanmıştır: iki yanı da çimdir. Kale filesi, tel
    örgü, reklam panosu kenarı gibi ince parlak yapıların en az bir yanı çim değildir.
    Kameraya yakın çizgiler kalındır: yanlara birkaç farklı uzaklıkta bakılır
    (Hough parçası çizginin kenarına da oturabilir).
    """
    x1, y1, x2, y2 = map(float, ln)
    d = np.array([x2 - x1, y2 - y1])
    n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
    H, W = grass.shape
    ts = np.linspace(0.1, 0.9, 9)

    def side(sign: int) -> bool:
        hits = 0
        for t in ts:
            p = np.array([x1, y1]) + t * d
            for off in offsets:
                q = (p + sign * off * n).astype(int)
                if 0 <= q[0] < W and 0 <= q[1] < H and grass[q[1], q[0]]:
                    hits += 1
                    break
        return hits >= 0.7 * len(ts)

    return side(1) and side(-1)


@dataclass
class Panorama:
    image: np.ndarray       # harita resmi
    M: np.ndarray           # çekim hizalı koordinat -> harita pikseli (3x3)
    top: bool = False       # harita ekranın üstüne mi çizilecek


def shot_panorama(sc: Scene, a: int, b: int, max_w: int, max_h: int) -> Panorama:
    H, W = sc.frames.shape[1:3]
    corners = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float).T
    idx = np.unique(np.linspace(a, b, PANO_SAMPLES).astype(int))
    pts = np.concatenate([(sc.C[t] @ corners)[:2].T for t in idx])
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    s = min(max_w / (x1 - x0), max_h / (y1 - y0))
    M = np.array([[s, 0, -s * x0], [0, s, -s * y0], [0, 0, 1]])
    size = (int(np.ceil((x1 - x0) * s)), int(np.ceil((y1 - y0) * s)))
    ok_src = cv2.bitwise_not(sc.overlay)
    stack = []
    for k, t in enumerate(idx):
        T = (M @ sc.C[t])[:2]
        img = cv2.warpAffine(sc.frames[t], T, size, flags=cv2.INTER_AREA)
        v = cv2.warpAffine(ok_src, T, size, flags=cv2.INTER_NEAREST) > 0
        img[~v] = 0 if k % 2 else 255
        stack.append(img)
    pano = np.median(np.stack(stack), axis=0).astype(np.uint8)
    fm = field_mask(sc, pano)                   # haritada sadece saha (tribün, gökyüzü kırpılır)
    if fm.any():
        ys, xs = np.nonzero(fm)
        m = 4
        x0, y0 = max(xs.min() - m, 0), max(ys.min() - m, 0)
        x1, y1 = min(xs.max() + m, pano.shape[1]), min(ys.max() + m, pano.shape[0])
        pano = pano[y0:y1, x0:x1]
        M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ M
        k = min(max_w / pano.shape[1], max_h / pano.shape[0])       # kırpınca büyüt
        pano = cv2.resize(pano, None, fx=k, fy=k)
        M = np.diag([k, k, 1]) @ M
    return Panorama(pano, M)


def view_polygon(sc: Scene, t: int, pano: Panorama) -> np.ndarray:
    H, W = sc.frames.shape[1:3]
    corners = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float).T
    return (pano.M @ sc.C[t] @ corners)[:2].T.astype(np.int32)
