"""
Genel analiz 2/2 — oyuncular: arka plan, tespit, takım, takip (kalibrasyonsuz).

Arka plan (hareketli kamerada da çalışır):
  Kare t için aynı çekimdeki komşu kareler (t±2 ... t±256) kamera hareketi
  (Scene.C) ile t'nin bakış açısına ÇEVRİLİR (warpAffine) ve piksel piksel
  MEDYANLARI alınır. Kamera kayınca sahne hizalanır ama oyuncular farklı yerlerde
  kalır -> medyan boş sahayı verir. Sabit kamerada dönüşümler birim matristir,
  yöntem klasik "video medyanı" arka planına dönüşür. Hız için medyan her
  KEY_STEP karede bir hesaplanır, aradaki kareler en yakın anahtar kareden çevrilir.

Tespit: |kare - arka plan| + morfoloji + bağlı bileşenler; ayakları sahada
(çim bölgesinde) olmayan lekeler atılır. Oyuncu boyu videodan öğrenilir:
her çekimde boy ~ a + b * ayak_y doğrusu (perspektif) uydurulur; beklenenin
yarısından kısa lekeler (gürültü, tel örgü) elenir.

Takım: gövde (kutunun %15-%55'i) ön plan piksellerinin kaba Lab renk histogramı
(3 x 6 x 6 kutu). Çok renkli / çizgili formaları da temsil eder. Karekök alınmış
histogramlar (Hellinger uzaklığı) K-means ile 2 takıma ayrılır; iki merkeze de
uzak kalanlar "diğer" (kaleci / hakem). Takım, iz boyunca çoğunluk oyuyla kesinleşir.

Takip: Adım 7 takipçisi (Kalman + Macar), çekimin ilk karesine hizalanmış
(kamera hareketinden arındırılmış) koordinatlarda çalışır.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src.auto.scene import Scene
from src.detection.player_detector import TEAM_OTHER
from src.tracking.player_tracker import stitch_tracklets, track_players

KEY_STEP = 4
OFFSETS = [2, 4, 7, 11, 16, 23, 32, 45, 64, 90, 128, 180, 256]
MAX_NEIGHBORS = 14
MIN_VALID = 4              # bir pikselde en az bu kadar komşu yoksa arka plan bilinmiyor
FG_THRESH = 26
STATIC_FRAC = 0.85         # komşuların bu kadarında aynı yerde çim-dışı = sabit nesne
THICK_FRAC = 0.004          # renk ipucunda bundan ince yapılar (çizgi, file) silinir (x yükseklik)
ALIGN_TOL_PX = 2           # arka plan hizalama toleransı (px)
MIN_H_FRAC = 0.012         # oyuncu en az görüntü yüksekliğinin bu kadarı (uzak oyuncular)
TORSO = (0.15, 0.55)
L_EDGES = [80, 160]                          # koyu / orta / açık
A_EDGES = [104, 112, 120, 128, 136]          # yeşil <-> kırmızı ekseni (ince)
B_EDGES = [112, 124, 136, 148, 160]          # mavi <-> sarı ekseni (ince)
_NA, _NB = len(A_EDGES) + 1, len(B_EDGES) + 1
N_BINS = (len(L_EDGES) + 1) * _NA * _NB
MIN_GOOD = 5               # iz rengi için gereken en az büyük (net) tespit
OTHER_EXCESS = 0.5         # iki takımda da bulunmayan renk kütlesi bundan büyükse "diğer"
MIN_TORSO_PX = 12


def _warp(img: np.ndarray, T: np.ndarray, size: tuple[int, int], interp=cv2.INTER_LINEAR) -> np.ndarray:
    return cv2.warpAffine(img, T[:2], size, flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def background_at(sc: Scene, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Kare t için arka plan, geçerlilik maskesi ve SABİT NESNE maskesi.
    Sabit nesne: komşuların >= STATIC_FRAC'ında (çekim boyunca) sahnede aynı yerde
    çim olmayan şey — kale, file, tel örgü, reklam panosu. Oyuncular birkaç
    saniyede yer değiştirir, bu orana ulaşmaz.
    """
    H, W = sc.frames.shape[1:3]
    s = sc.shot[t]
    invCt = np.linalg.inv(sc.C[t])
    cands = [t + d * o for o in OFFSETS for d in (-1, 1)]
    cands = [j for j in cands if 0 <= j < sc.n and sc.shot[j] == s]
    usable = []
    for j in cands:
        T = invCt @ sc.C[j]                          # j -> t
        shift = np.linalg.norm((T @ [W / 2, H / 2, 1])[:2] - [W / 2, H / 2])
        if shift < 0.6 * max(W, H):
            usable.append((j, T))
    if len(usable) > MAX_NEIGHBORS:
        usable = [usable[k] for k in np.linspace(0, len(usable) - 1, MAX_NEIGHBORS).astype(int)]
    ok_src = cv2.bitwise_not(sc.overlay)
    stack, valid, nongrass = [], [], []
    for k, (j, T) in enumerate(usable):
        v = _warp(ok_src, T, (W, H), cv2.INTER_NEAREST) > 0
        img = _warp(sc.frames[j], T, (W, H))
        # geçersiz pikseller dönüşümlü 0/255: medyanı iki yöne de eşit iter (NaN'sız hızlı medyan)
        img[~v] = 0 if k % 2 else 255
        stack.append(img)
        valid.append(v)
        nongrass.append(v & (sc.grass_mask(img) == 0))
    if not stack:
        return sc.frames[t].copy(), np.zeros((H, W), bool), np.zeros((H, W), bool)
    bg = np.median(np.stack(stack), axis=0).astype(np.uint8)
    nv = np.sum(valid, axis=0)
    static = (nv >= MIN_VALID) & (np.sum(nongrass, axis=0) >= STATIC_FRAC * nv)
    return bg, nv >= MIN_VALID, static


def tolerant_diff(f: np.ndarray, bg: np.ndarray, r: int = ALIGN_TOL_PX) -> np.ndarray:
    """
    Hizalama hatasına dayanıklı fark: piksel, arka planın (2r+1)x(2r+1) komşuluğundaki
    en küçük ve en büyük değerlerin DIŞINDAYSA ön plandır. Balık gözü bükülmesi
    yüzünden 1-2 px kayan beyaz saha çizgileri böylece "hareket" sayılmaz.
    """
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    lo, hi = cv2.erode(bg, k), cv2.dilate(bg, k)
    f16, lo16, hi16 = f.astype(np.int16), lo.astype(np.int16), hi.astype(np.int16)
    return np.maximum(lo16 - f16, f16 - hi16).clip(0).max(axis=2)


def color_cue(sc: Scene, f: np.ndarray, thick_k: np.ndarray) -> np.ndarray:
    """
    Renk ipucu: saha içinde çim renginde OLMAYAN kalın lekeler. Hareket ipucunun
    kaçırdığını yakalar: kısa kliplerde / yavaş kamerada yerinde duran oyuncu
    medyan arka plana karışır ve farkta görünmez; ama rengi hâlâ çimden farklıdır.
    Saha çizgileri ve kale filesi incedir: morfolojik AÇMA (aşındır + genişlet)
    ile silinir. Çim rengindeki formalar (fosforlu yelek) bu ipucunda görünmez,
    onları hareket ipucu yakalar.
    """
    g = sc.grass_mask(f)
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    inside = _fill_holes(_largest(closed))                  # oyuncular sahanın içindeki deliklerdir
    cue = cv2.bitwise_and(cv2.bitwise_not(g), inside)
    return cv2.morphologyEx(cue, cv2.MORPH_OPEN, thick_k) > 0


def _largest(m: np.ndarray) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    return np.where(lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)


def _fill_holes(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    ff = np.pad(m, 1)
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    return m | cv2.bitwise_not(ff[1:-1, 1:-1])


def field_region(sc: Scene, bg: np.ndarray) -> np.ndarray:
    g = sc.grass_mask(bg)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA]
        keep = [1 + k for k in range(n - 1) if big[k] >= 0.1 * big.max()]
        g = np.isin(lab, keep).astype(np.uint8) * 255
    return cv2.dilate(g, np.ones((9, 9), np.uint8))


def kit_histogram(lab_px: np.ndarray) -> np.ndarray:
    L = np.digitize(lab_px[:, 0], L_EDGES)
    a = np.digitize(lab_px[:, 1], A_EDGES)
    b = np.digitize(lab_px[:, 2], B_EDGES)
    h = np.bincount((L * _NA + a) * _NB + b, minlength=N_BINS).astype(np.float32)
    return np.sqrt(h / h.sum())


def detect_all(sc: Scene, log=print) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Tüm analiz edilebilir karelerde oyuncu adayları + gövde renk histogramları
    + top adayları (aynı arka plan ve maskeler kullanılır, tek geçiş).
    """
    from src.auto.ball import CAND_COLUMNS, frame_candidates
    H, W = sc.frames.shape[1:3]
    min_h = max(8, MIN_H_FRAC * H)
    rows, hists, ball_rows = [], [], []
    k3 = np.ones((3, 3), np.uint8)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 7))
    r = max(1, int(round(H * THICK_FRAC)))
    thick_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    key_bg = {}
    for a, b in sc.shots():
        for t in range(a, b + 1):
            key = a + ((t - a) // KEY_STEP) * KEY_STEP
            if key not in key_bg:
                key_bg.clear()
                bg, valid, static = background_at(sc, key)
                static = cv2.dilate(static.astype(np.uint8), np.ones((5, 5), np.uint8))
                key_bg[key] = (bg, valid, field_region(sc, bg), static)
            bg, valid, field, static = key_bg[key]
            if key != t:                               # anahtar kareden t'ye çevir
                T = np.linalg.inv(sc.C[t]) @ sc.C[key]
                bg = _warp(bg, T, (W, H))
                valid = _warp(valid.astype(np.uint8), T, (W, H), cv2.INTER_NEAREST) > 0
                field = _warp(field, T, (W, H), cv2.INTER_NEAREST)
                static = _warp(static, T, (W, H), cv2.INTER_NEAREST)
            f = sc.frames[t]
            motion = (tolerant_diff(f, bg) > FG_THRESH) & valid
            raw = (motion | (color_cue(sc, f, thick_k) & (static == 0))) & (sc.overlay == 0)
            ball_rows += frame_candidates(sc, t, f, motion, static, field)
            fg = cv2.morphologyEx(raw.astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, close_k)
            n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
            labc = None
            for k in range(1, n):
                x, y, bw, bh, area = st[k]
                if bh < min_h or area < 0.25 * min_h ** 2 or bw > 2.5 * bh or bh > 0.5 * H:
                    continue
                fx, fy = min(x + bw // 2, W - 1), min(y + bh - 1, H - 1)
                if not field[fy, fx]:
                    continue
                if labc is None:
                    labc = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
                # renk için sadece gerçekten farklı pikseller (kapama ile doldurulan çim boşlukları değil)
                ys, xs = np.nonzero((lab[y:y + bh, x:x + bw] == k) & raw[y:y + bh, x:x + bw])
                torso = (ys > TORSO[0] * bh) & (ys < TORSO[1] * bh)
                px = labc[y + ys[torso], x + xs[torso]]
                if len(px) < MIN_TORSO_PX:
                    continue
                bgr = np.median(f[y + ys[torso], x + xs[torso]], axis=0)
                rows.append((t, x + bw / 2, y + bh, x, y, bw, bh, *bgr))
                hists.append(kit_histogram(px))
        log(f"  çekim {a / sc.fps:.1f}-{b / sc.fps:.1f} sn: {len(rows)} aday (toplam)")
    det = pd.DataFrame(rows, columns=["frame", "x", "y", "left", "top", "w", "h", "B", "G", "R"])
    hists = np.array(hists, np.float32).reshape(-1, N_BINS)
    models = size_models(sc, det)
    keep = np.ones(len(det), bool)
    shot_of = sc.shot[det.frame.to_numpy()]
    for s, (a_, b_) in models.items():
        m = shot_of == s
        keep[m] = det.h.to_numpy()[m] >= 0.5 * np.maximum(a_ + b_ * det.y.to_numpy()[m], 1)
    balls = pd.DataFrame(ball_rows, columns=CAND_COLUMNS)
    log(f"  top adayı: {len(balls)}")
    return det[keep].reset_index(drop=True), hists[keep], balls


def size_models(sc: Scene, det: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """
    Perspektif boy modeli, çekim başına: oyuncu boyu ~ a + b * ayak_y (piksel).
    Güvenilir (büyük, tek oyunculuk) tespitlerden, yani boyu medyanın üstündekilerden
    uydurulur. Az tespitli çekimde sabit boy (medyan) kullanılır.
    """
    out = {}
    shot_of = sc.shot[det.frame.to_numpy()]
    for s in np.unique(shot_of):
        d = det[shot_of == s]
        if len(d) >= 30:
            big = d[d.h >= d.h.quantile(0.5)]
            b, a = np.polyfit(big.y, big.h, 1)
        else:
            b, a = 0.0, float(d.h.median())
        out[int(s)] = (float(a), float(b))
    return out


def assign_teams(det: pd.DataFrame, hists: np.ndarray) -> pd.DataFrame:
    """Ön etiket (takipte takım uyuşmazlığı cezası için): tespit başına K-means k=2."""
    from sklearn.cluster import KMeans

    det = det.copy()
    det["team"] = KMeans(2, n_init=10, random_state=0).fit(hists).labels_
    return det


def bin_centers_lab() -> np.ndarray:
    """Her histogram kutusunun temsilî Lab rengi (renk adı / çizim rengi için)."""
    def mids(edges, lo, hi):
        e = [lo] + list(edges) + [hi]
        return [(e[k] + e[k + 1]) / 2 for k in range(len(e) - 1)]
    L, A, B = mids(L_EDGES, 20, 235), mids(A_EDGES, 96, 160), mids(B_EDGES, 100, 176)
    return np.array([(l, a, b) for l in L for a in A for b in B], np.float32)


def assign_track_teams(tracks: pd.DataFrame, det: pd.DataFrame, hists: np.ndarray
                       ) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """
    Kesin takım ataması İZ düzeyinde (tek karedeki renk gürültülü, iz ortalaması kararlı):
      - İzin ortalama renk histogramı, tercihen BÜYÜK (yakın, net) tespitlerinden;
        uzaktaki küçük oyuncuların rengi çime karışır.
      - Güvenilir izler (>= MIN_GOOD büyük tespit) K-means k=2 -> iki takım;
        diğerleri en yakın merkeze.
      - "Diğer" (kaleci/hakem): rengi İKİ TAKIMDA DA BULUNMAYAN kısmı büyük olan iz.
        fazlalık = toplam( max(0, p_iz - max(p_takım1, p_takım2)) )  (olasılık kütlesi)
        Uzaktaki oyuncu "takım rengi + çim" karışımıdır, fazlalığı küçüktür;
        sarı-siyah kaleci formasının sarısı hiçbir takımda yoktur.
    Dönüş: takımları güncellenmiş izler, takım -> ayırt edici Lab renk.
    """
    from sklearn.cluster import KMeans

    tracks = tracks.copy()
    big = det.h.to_numpy() >= det.h.median()
    ids, feats, good = [], [], []
    for pid, dl in tracks.dropna(subset=["det_id"]).groupby("player_id").det_id:
        j = dl.to_numpy(int)
        jg = j[big[j]]
        use = jg if len(jg) >= MIN_GOOD else j
        ids.append(pid)
        feats.append((hists[use] ** 2).mean(0))            # olasılık histogramı
        good.append(len(jg))
    if len(ids) < 2:
        return tracks, {}
    Pm, good = np.array(feats), np.array(good)
    rel = good >= MIN_GOOD
    if rel.sum() < 2:
        rel[:] = True
    X = np.sqrt(Pm)
    wts = np.maximum(good, 1)
    km = KMeans(2, n_init=10, random_state=0).fit(X[rel], sample_weight=wts[rel])
    lab = km.predict(X)
    cen = np.array([np.average(Pm[rel & (lab == c)], axis=0, weights=wts[rel & (lab == c)]) for c in (0, 1)])
    excess = np.clip(Pm - cen.max(0), 0, None).sum(1)
    lab[rel & (excess > OTHER_EXCESS)] = TEAM_OTHER
    tracks["team"] = tracks.player_id.map(dict(zip(ids, lab))).fillna(TEAM_OTHER).astype(int)

    labc = bin_centers_lab()
    colors = {}
    for c in (0, 1):
        w = np.clip(cen[c] - cen[1 - c], 0, None)           # bu takımı ayırt eden renkler
        colors[c] = (w[:, None] * labc).sum(0) / max(w.sum(), 1e-9)
    oth = lab == TEAM_OTHER
    if oth.any():
        w = np.clip(Pm[oth].mean(0) - cen.max(0), 0, None)
        colors[TEAM_OTHER] = (w[:, None] * labc).sum(0) / max(w.sum(), 1e-9)
    return tracks, colors


def track_all(sc: Scene, det: pd.DataFrame) -> pd.DataFrame:
    """Çekim başına takip; koordinatlar kamera hareketinden arındırılır."""
    out = []
    for n, (a, b) in enumerate(sc.shots()):
        d = det[det.frame.between(a, b)].copy()
        if d.empty:
            continue
        C = sc.C[d.frame.to_numpy()]
        P = np.stack([d.x, d.y, np.ones(len(d))], 1)
        Q = np.einsum("nij,nj->ni", C, P)
        s = np.sqrt(np.abs(np.linalg.det(C[:, :2, :2])))
        d["x"], d["y"], d["w"], d["h"] = Q[:, 0], Q[:, 1], d.w * s, d.h * s
        d["left"], d["top"] = d.x - d.w / 2, d.y - d.h
        d["det_id"] = d.index
        t = track_players(d.reset_index(drop=True))
        t = stitch_tracklets(t, sc.fps)
        # tespit edilen kareler, tespitin kutusunu aynen taşır -> hangi tespit olduğu bulunur
        key = ["frame", "left", "top", "w", "h"]
        t = t.merge(d[key + ["det_id"]], on=key, how="left")
        t.loc[t.status != "detected", "det_id"] = np.nan
        # çizim için görüntü koordinatına geri
        Ci = np.linalg.inv(sc.C[t.frame.to_numpy()])
        Q = np.einsum("nij,nj->ni", Ci, np.stack([t.x, t.y, np.ones(len(t))], 1))
        s = np.sqrt(np.abs(np.linalg.det(Ci[:, :2, :2])))
        t["sx"], t["sy"] = t.x, t.y                       # çekime hizalı koordinat
        t["x"], t["y"], t["w"], t["h"] = Q[:, 0], Q[:, 1], t.w * s, t.h * s
        t["left"], t["top"] = t.x - t.w / 2, t.y - t.h
        t["shot"] = n
        t["player_id"] = t.player_id + 1000 * n
        out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
