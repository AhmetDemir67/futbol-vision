"""
Top tespiti (Adım 4).

Top bu kamerada çok küçüktür (uzakta tam çözünürlükte ~5-10 px) ve beyaz
formalı takım nedeniyle "beyaz küçük leke" tek başına yeterli değildir.
Bu yüzden birden fazla klasik ipucu birleştirilir:

  1. Hareket   : |kare - medyan arka plan| > eşik  -> saha çizgileri, kale
                 direkleri gibi sabit beyaz yapılar elenir
  2. Renk      : düşük doygunluk (HSV S)            -> beyaz/gri nesneler
  3. Parlaklık : white top-hat (V kanalı)           -> çevresinden parlak lekeler
  4. Şekil     : kontur doluluk oranı, en/boy oranı, cv2.HoughCircles doğrulaması
  5. Boyut     : homografiden, adayın saha konumunda 22 cm'lik topun kaç piksel
                 görüneceği hesaplanır; beklenenden çok farklı lekeler elenir
  6. Yalıtım   : adayın çevresindeki halkada hareketli piksel oranı; oyuncu
                 üzerindeki beyaz parçalar (çorap, forma) çevrelerinde oyuncu
                 gövdesi olduğundan düşük puan alır

Çıktı: kare başına puanlı aday listesi. Tek bir seçim `detect()` ile en yüksek
puanlı aday olarak alınabilir; ancak asıl seçim zamansal tutarlılığı kullanan
takip modülünde (Adım 5, Kalman) yapılır. Top bulunamazsa None döner.

Koordinatlar her zaman TAM ÇÖZÜNÜRLÜK piksel cinsinden döndürülür; işleme
`scale` oranında küçültülmüş karede yapılır.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

import config
from cameras import CameraProfile
from src.preprocessing.background import foreground_diff, motion_threshold
from src.preprocessing.field_detection import FieldModel


@dataclass
class BallCandidate:
    x: float            # tam çözünürlük piksel
    y: float
    diameter: float     # tam çözünürlük piksel
    score: float        # 0..1
    circle: bool        # HoughCircles doğrulaması
    on_field: bool      # saha sınırları içinde mi
    features: dict = field(default_factory=dict)   # puanı oluşturan ipuçları (0..1)

    @property
    def xy(self) -> tuple[float, float]:
        return self.x, self.y


def score_features(feats: dict, weights: Optional[dict] = None) -> float:
    """İpuçlarının ağırlıklı ortalaması (0..1). Ağırlıklar config.BALL_SCORE_WEIGHTS."""
    w = weights or config.BALL_SCORE_WEIGHTS
    return float(sum(w[k] * feats[k] for k in w) / sum(w.values()))


class BallDetector:
    def __init__(self, field_model: FieldModel, background: np.ndarray,
                 scale: float, use_hough: bool = True, camera: Optional[CameraProfile] = None):
        """
        field_model : TAM ÇÖZÜNÜRLÜK homografi modeli
        background  : `scale` ölçeğinde medyan arka plan görüntüsü
        camera      : kameraya özgü eşikler (yoksa config.py değerleri)
        """
        self.camera = camera
        self.model = field_model
        self.scale = scale
        self.use_hough = use_hough
        self.background = background
        self.bg_hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
        h, w = background.shape[:2]

        k = int(self._p("BALL_TOPHAT_KERNEL_FULLRES") * scale) | 1
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.search_mask = self._build_search_mask((w, h))
        self.sky_mask = self._build_sky_mask((w, h))
        self.field_mask = cv2.resize(field_model.field_mask(), (w, h), interpolation=cv2.INTER_NEAREST)
        self.expected_diameter = self._build_expected_diameter_map((w, h))

    def _p(self, key: str):
        """Parametre: kamera profilinde özel değer varsa o, yoksa config.py."""
        return self.camera.get(key) if self.camera else getattr(config, key)

    @classmethod
    def for_source(cls, source, use_hough: bool = True) -> "BallDetector":
        """VideoSource için hazır dedektör (homografi + arka plan + kamera ayarları)."""
        det = cls(source.field_model(), source.background(), source.scale, use_hough, source.camera)
        if source.camera.get("BALL_NOISE_K"):
            det.set_noise(source.background_noise())
        return det

    def set_noise(self, noise: np.ndarray) -> None:
        """Piksel başına olağan fark: hareket eşiği max(BALL_FG_THRESH, BALL_NOISE_K x olağan fark)."""
        self.motion_thr = motion_threshold(self._p("BALL_FG_THRESH"), noise, self._p("BALL_NOISE_K"))

    # ------------------------------------------------------------------
    # Kurulum: arama bölgesi ve beklenen top boyutu haritası
    # ------------------------------------------------------------------
    def _build_search_mask(self, size: tuple[int, int]) -> np.ndarray:
        """Saha + pay + (havadaki toplar için) uzak kenarın üstündeki şerit."""
        w, h = size
        full = self.model.field_mask(margin_m=self._p("BALL_SEARCH_MARGIN_M"))
        poly = self.model.field_polygon_image()
        far_y = int(min(poly[0, 1], poly[1, 1]))
        x0, x1 = int(poly[:, 0].min()), int(poly[:, 0].max())
        top = max(0, far_y - self._p("BALL_SEARCH_ABOVE_PX"))
        full[top:far_y + 1, max(0, x0):x1] = 255
        return cv2.resize(full, (w, h), interpolation=cv2.INTER_NEAREST)

    def _build_sky_mask(self, size: tuple[int, int]) -> np.ndarray:
        """
        Uzak yan çizginin üstündeki şerit (ağaçlar/gökyüzü önündeki havadaki top).
        Burada top parlak gökyüzüne karşı KOYU görünebildiğinden sadece hareket
        ipucu kullanılır.
        """
        w, h = size
        m = np.zeros((self.model.image_size[1], self.model.image_size[0]), np.uint8)
        poly = self.model.field_polygon_image()
        far_y = int(min(poly[0, 1], poly[1, 1])) - 15
        x0, x1 = int(poly[:, 0].min()), int(poly[:, 0].max())
        m[max(0, far_y - self._p("BALL_SEARCH_ABOVE_PX")):max(0, far_y), max(0, x0):x1] = 255
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

    def _build_expected_diameter_map(self, size: tuple[int, int], cell: int = 16) -> np.ndarray:
        """
        Her piksel için beklenen top çapı (TAM ÇÖZÜNÜRLÜK px). Homografi ile
        pikselin saha konumu bulunur, orada 22 cm'lik bir parçanın görüntüdeki
        uzunluğu ölçülür. Saha dışına (ör. gökyüzü) düşen pikseller en yakın
        saha sınırına kırpılır. Hesap kaba bir ızgarada yapılıp büyütülür.

        Ufkun ÖTESİNDEKİ pikseller (yan açıda uzak kenarın üstü, havadaki top şeridi): homografi onları
        "yakın kenarın da ötesi" sanır ve beklenen çap kameranın dibindeki top kadar büyük çıkardı (yan dev:
        havadaki topların %15'i "beklenene göre çok küçük" diye eleniyordu; beklenen 24 px, gerçek 8 px).
        Ufkun ötesi = homografinin paydası (H[2] . [u, v, 1]) saha merkezindekinin tersi işaretli (tepeden
        bakışta ufuk yok: hiçbir piksel etkilenmez). Havadaki top en az uzak kenar kadar uzaktadır: bu
        piksellerde o sütundaki uzak kenar noktası kullanılır.
        """
        w, h = size
        gx, gy = np.meshgrid(np.arange(0, w, cell) + cell / 2, np.arange(0, h, cell) + cell / 2)
        px = np.stack([gx.ravel(), gy.ravel()], axis=1) / self.scale
        if self._p("IMAGE_SCALE_MODE") == "goruntu_yatay":
            # top küre: görüntüdeki çapı = 22 cm x görüntü-yatay ölçek (sahanın yönünden bağımsız)
            from src.preprocessing.field_detection import fill_invalid_by_column
            dd = self.model.image_px_per_m(px) * self._p("BALL_DIAMETER_M")
            d = fill_invalid_by_column(dd.reshape(gx.shape)).astype(np.float32)
            return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        f = self.model.to_field(px)
        m = self._p("BALL_SEARCH_MARGIN_M")
        far_x = np.linspace(-m, config.FIELD_LENGTH_M + m, 60)
        far_px = self.model.to_image(np.stack([far_x, np.zeros_like(far_x)], axis=1))
        o = np.argsort(far_px[:, 0])
        beyond = self.model.beyond_horizon(px)
        f[beyond, 0] = np.interp(px[beyond, 0], far_px[o, 0], far_x[o])
        f[beyond, 1] = 0.0
        f[:, 0] = np.clip(f[:, 0], -self._p("BALL_SEARCH_MARGIN_M"), config.FIELD_LENGTH_M + self._p("BALL_SEARCH_MARGIN_M"))
        f[:, 1] = np.clip(f[:, 1], 0, config.FIELD_WIDTH_M + self._p("BALL_SEARCH_MARGIN_M"))
        r = self._p("BALL_DIAMETER_M") / 2
        a = self.model.to_image(f - [r, 0])
        b = self.model.to_image(f + [r, 0])
        d = np.linalg.norm(a - b, axis=1).reshape(gx.shape).astype(np.float32)
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    # ------------------------------------------------------------------
    # Tespit
    # ------------------------------------------------------------------
    def candidate_mask(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aday piksel maskesi + (ara görüntüler: hareket maskesi, top-hat)."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        thr = getattr(self, "motion_thr", None)
        thr = self._p("BALL_FG_THRESH") if thr is None else thr
        diff = foreground_diff(frame, self.background)
        motion = (diff > thr).astype(np.uint8) * 255
        tophat = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, self._tophat_kernel)
        white = (hsv[..., 1] < self._p("BALL_MAX_SATURATION")) & (tophat > self._p("BALL_TOPHAT_THRESH"))
        mask = (white & (motion > 0) & (self.search_mask > 0)).astype(np.uint8) * 255
        # Havadaki top: gökyüzü şeridinde renk/parlaklık şartı olmadan sadece güçlü hareket
        sky = (diff > 2 * thr) & (self.sky_mask > 0)
        mask[sky] = 255
        # Küçük boşlukları kapat (top birkaç piksel -> açma yapılmaz, silinir)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        return mask, motion, tophat

    def detect_candidates(self, frame: np.ndarray,
                          max_candidates: Optional[int] = -1) -> list[BallCandidate]:
        """`scale` ölçeğindeki kareden puanlı top adayları (puana göre azalan)."""
        mask, motion, tophat = self.candidate_mask(frame)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        # Hareketli lekeler (oyuncu gövdeleri dahil): adayın içinde bulunduğu lekenin boyutu için
        _, mlabels, mstats, _ = cv2.connectedComponentsWithStats(motion, connectivity=8)
        max_blob_ratio = self._p("BALL_MAX_BLOB_RATIO")
        s = self.scale
        lo, hi = self._p("BALL_SIZE_TOLERANCE")
        v = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if self.use_hough else None
        cands: list[BallCandidate] = []
        hough_args: list[tuple] = []

        # Boyut ve şekil elemesi bütün lekelere tek seferde (dizi işlemi; döngüdeki eski kontrollerle aynı).
        # Halı saha ekran kaydında karede ~1850 leke (sentetik çim parıltısı + sıkıştırma gürültüsü) Python
        # döngüsünde tek tek eleniyordu.
        S = stats[1:].astype(np.int64)
        W_, H_, A_ = S[:, 2], S[:, 3], S[:, 4]
        C_ = cents[1:]
        big = np.maximum(W_, H_)
        d_all = big / s
        exp_all = self.expected_diameter[C_[:, 1].astype(int), C_[:, 0].astype(int)].astype(np.float64)
        # Anotasyonlarda top kutusu teorik çapın ~2 katı (bulanıklık), aralık geniş tutulur
        size_ok = (d_all >= self._p("BALL_MIN_DIAMETER_PX")) & (lo * exp_all <= d_all) & (d_all <= hi * 2 * exp_all + 4)
        # En çok 3 px'lik lekede yuvarlama en/boy oranını şişirmesin: 3x1 px'lik hafif bulanık uzak top 3.0
        # çıkıp eleniyordu (yan dev kaçan topların %27'si) -> (uzun + 1) / (kısa + 1). Daha büyük lekede
        # olduğu gibi (her lekeye uygulanınca 4x1'lik çizgi parçaları da geçiyordu: drone dev .862 -> .845).
        small = np.minimum(W_, H_)
        asp_all = np.where(big > 3, big / np.maximum(1, small), (big + 1) / (small + 1))
        fill_all = A_ / (W_ * H_).astype(np.float64)
        shape_ok = (asp_all <= self._p("BALL_MAX_ASPECT")) & (fill_all >= self._p("BALL_MIN_FILL"))

        for i in (np.flatnonzero(size_ok & shape_ok) + 1):
            x, y, w, h, area = stats[i]
            cx, cy = cents[i]
            d_full = max(w, h) / s
            exp_d = float(exp_all[i - 1])
            aspect, fill = float(asp_all[i - 1]), float(fill_all[i - 1])

            # Oyuncu gövdesi elemesi: aday, kendisinden çok büyük hareketli bir lekenin
            # (oyuncunun) parçasıysa top değil forma/çorap parçasıdır. Top kendi başına
            # küçük bir leke oluşturur (oran ~1); oyuncu üstündeki beyaz parça ise oran >> 1.
            ml = mlabels[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i]
            ml = ml[ml > 0]
            blob_ratio = 0.0
            if len(ml):
                blob_area = mstats[np.bincount(ml).argmax(), cv2.CC_STAT_AREA]
                blob_ratio = blob_area / max(1.0, 0.785 * max(w, h) ** 2)
            if blob_ratio > max_blob_ratio:
                continue

            # Yalıtım: bbox etrafındaki halkada hareketli piksel oranı
            pad = max(2, int(max(w, h)))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
            ring = motion[y0:y1, x0:x1].astype(bool)
            inner = np.zeros_like(ring)
            inner[y - y0:y - y0 + h, x - x0:x - x0 + w] = True
            ring_n = int((~inner).sum())
            isolation = 1.0 - (ring & ~inner).sum() / ring_n if ring_n else 0.0

            contrast = min(1.0, float(tophat[y0:y1, x0:x1][labels[y0:y1, x0:x1] == i].mean()) / 60.0)
            roundness = min(1.0, fill / 0.78) * (1.0 / aspect)   # daire: fill~0.785, aspect=1
            size_fit = float(np.exp(-abs(np.log(max(d_full, 1e-3) / (2 * max(exp_d, 1.0))))))

            on_field = bool(self.field_mask[int(cy), int(cx)])

            feats = {"isolation": float(isolation), "roundness": float(roundness),
                     "contrast": float(contrast), "size_fit": size_fit,
                     "circle": 0.0, "on_field": float(on_field)}
            cands.append(BallCandidate(cx / s, cy / s, d_full, 0.0, False, on_field, feats))
            hough_args.append((cx, cy, max(w, h)))

        # Hough çember doğrulaması (en pahalı adım). BALL_HOUGH_TOP_K verilmişse yalnız ön puana (Hough'suz)
        # göre en iyi o kadar adaya (GENEL: 300; halı saha ekran kaydında karede ~1850 leke, hepsine Hough kare
        # başına ~0.66 sn idi -> ~0.17 sn; en iyi aday her zaman korunur). SoccerTrack kameralarında None: hepsine
        # (sonuçlar eskisiyle birebir).
        weights = self._p("BALL_SCORE_WEIGHTS")
        top_k = self._p("BALL_HOUGH_TOP_K")
        if not self.use_hough:
            hough_set = set()
        elif top_k is None or len(cands) <= top_k:
            hough_set = set(range(len(cands)))
        else:
            pre = [score_features(c.features, weights) for c in cands]
            hough_set = set(np.argsort(pre)[::-1][:top_k].tolist())
        for j, c in enumerate(cands):
            if j in hough_set:
                circle = self._hough_verify(v, *hough_args[j])
                c.features["circle"] = float(circle)
                c.circle = circle
            c.score = score_features(c.features, weights)

        cands.sort(key=lambda c: c.score, reverse=True)
        if max_candidates == -1:
            max_candidates = self._p("BALL_MAX_CANDIDATES")
        if not max_candidates:
            return cands
        # Kale ağının içindeki adaylar sıralamadan bağımsız KORUNUR: ağdaki top golün en
        # güçlü kanıtı. Yan açıda karede ~100 aday var; ağın örgüsü arkasındaki küçük,
        # soluk top puanda 14.-21. sıraya düşüp ilk 12'den atılıyordu (gol kaçıyordu).
        keep = cands[:max_candidates]
        rest = cands[max_candidates:]
        if rest:
            from src.events.goal_detector import in_goal_net
            F = self.model.to_field(np.array([[c.x, c.y] for c in rest]))
            keep += [c for c, k in zip(rest, in_goal_net(F[:, 0], F[:, 1])) if k]
        return keep

    def detect(self, frame: np.ndarray) -> Optional[tuple[float, float]]:
        """En yüksek puanlı adayın tam çözünürlük (x, y) konumu; yoksa None."""
        c = self.detect_candidates(frame)
        return c[0].xy if c else None

    @staticmethod
    def _hough_verify(gray: np.ndarray, cx: float, cy: float, size: int, up: int = 4) -> bool:
        """
        Adayın çevresindeki küçük pencerede cv2.HoughCircles çalıştırır.
        Top birkaç piksel olduğundan pencere `up` kat büyütülür; HoughCircles'ın
        gradyan tabanlı merkez oylaması ancak bu şekilde anlamlı çalışır.
        """
        r = max(4, size)
        x0, y0 = int(cx) - r, int(cy) - r
        if x0 < 0 or y0 < 0 or x0 + 2 * r >= gray.shape[1] or y0 + 2 * r >= gray.shape[0]:
            return False
        patch = cv2.resize(gray[y0:y0 + 2 * r, x0:x0 + 2 * r], None, fx=up, fy=up,
                           interpolation=cv2.INTER_CUBIC)
        patch = cv2.GaussianBlur(patch, (5, 5), 1.0)
        rad = size * up / 2
        circles = cv2.HoughCircles(patch, cv2.HOUGH_GRADIENT, dp=1, minDist=patch.shape[0],
                                   param1=60, param2=8,
                                   minRadius=max(2, int(rad * 0.5)), maxRadius=int(rad * 1.6) + 2)
        if circles is None:
            return False
        ccx, ccy, _ = circles.reshape(-1, 3)[0]
        c = patch.shape[0] / 2
        return bool(np.hypot(ccx - c, ccy - c) < rad)

    # ------------------------------------------------------------------
    # Debug
    # ------------------------------------------------------------------
    @staticmethod
    def draw(frame_full_or_scaled: np.ndarray, cands: list[BallCandidate], scale: float = 1.0,
             gt: Optional[tuple[float, float]] = None) -> np.ndarray:
        out = frame_full_or_scaled.copy()
        for i, c in enumerate(cands):
            p = (int(c.x * scale), int(c.y * scale))
            color = (0, 0, 255) if i == 0 else (0, 200, 255)
            cv2.circle(out, p, max(6, int(c.diameter * scale)), color, 2)
            cv2.putText(out, f"{c.score:.2f}", (p[0] + 8, p[1] - 8), 0, 0.5, color, 1)
        if gt is not None:
            g = (int(gt[0] * scale), int(gt[1] * scale))
            cv2.drawMarker(out, g, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
        return out


# ---------------------------------------------------------------------------
# Tüm video için aday çıkarımı (önbellekli)
# ---------------------------------------------------------------------------
def candidates_cache_path(source) -> "Path":
    # Önbelleğe yazılan aday sayısı 12'den farklıysa dosya adında belirtilir (12 = eski önbellekler)
    k = source.camera.get("BALL_CACHE_CANDIDATES")
    tag = "" if k == 12 else f"_k{k}"
    return config.OUTPUT_DIR / "cache" / f"ball_candidates_{source.video.stem}_s{source.scale:g}{tag}.csv"


def cap_candidates(cands: dict[int, list[BallCandidate]], n: int, field_model) -> dict[int, list[BallCandidate]]:
    """
    Kare başına en yüksek puanlı n aday (+ kale ağı içindekiler her zaman). Önbellekte daha
    fazla aday (BALL_CACHE_CANDIDATES) saklanır; sınır okumada uygulanır ki farklı değerler
    videoyu yeniden işlemeden denenebilsin.
    """
    from src.events.goal_detector import in_goal_net

    out = {}
    for f, cs in cands.items():
        cs = sorted(cs, key=lambda c: c.score, reverse=True)
        keep, rest = cs[:n], cs[n:]
        if rest:
            F = field_model.to_field(np.array([[c.x, c.y] for c in rest]))
            keep += [c for c, k in zip(rest, in_goal_net(F[:, 0], F[:, 1])) if k]
        out[f] = keep
    return out


def detect_range(source, start: int, end: int, seek: bool = True, progress: bool = True) -> list[dict]:
    """[start, end) karelerinde top adayları (paralel işlemenin bir parçası; kareler bağımsız)."""
    det = BallDetector.for_source(source)
    rows = []
    n = source.info.frame_count
    for idx, frame in source.frames(start, end, seek=seek):
        for c in det.detect_candidates(frame, max_candidates=source.camera.get("BALL_CACHE_CANDIDATES")):
            rows.append({"frame": idx, "x": c.x, "y": c.y, "diameter": c.diameter, "score": c.score,
                         "circle": c.circle, "on_field": c.on_field, **c.features})
        if progress and idx % 250 == 0:
            print(f"  top adayları: kare {idx}/{n}", flush=True)
    return rows


def detect_video_candidates(video, use_cache: bool = True, progress: bool = True):
    """
    Videonun her karesi için top adaylarını çıkarır ve CSV olarak önbelleğe alır
    (tespit kare başına ~0.1 sn; takip parametreleri denenirken tekrar
    hesaplanmasın diye). Dönüş: {kare_no: [BallCandidate, ...]}
    Koordinatlar tam çözünürlük; drone için sabitlenmiş referans karesinde.
    """
    import pandas as pd

    from src.preprocessing.video_source import VideoSource

    source = video if isinstance(video, VideoSource) else VideoSource(video)
    path = candidates_cache_path(source)
    n_frames = source.info.frame_count
    weights = source.camera.get("BALL_SCORE_WEIGHTS")
    if use_cache and path.exists():
        return _candidates_from_df(pd.read_csv(path), n_frames, weights)

    from src.preprocessing.parallel import map_frames
    df = pd.DataFrame(map_frames("ball", source, progress=progress, label="top adayları"))   # çekirdeklere paylaştırılır
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return _candidates_from_df(df, n_frames, weights)


def _candidates_from_df(df, n_frames: int, weights: dict | None = None) -> dict[int, list[BallCandidate]]:
    feat_cols = list(config.BALL_SCORE_WEIGHTS)
    out: dict[int, list[BallCandidate]] = {i: [] for i in range(n_frames)}
    for r in df.itertuples(index=False):
        feats = {k: float(getattr(r, k)) for k in feat_cols}
        # Puan önbellekteki özelliklerden yeniden hesaplanır: ağırlık değişince video baştan işlenmesin
        out[int(r.frame)].append(BallCandidate(float(r.x), float(r.y), float(r.diameter), score_features(feats, weights),
                                               bool(r.circle), bool(r.on_field), feats))
    for cs in out.values():
        cs.sort(key=lambda c: c.score, reverse=True)
    return out
