"""
Oyuncu tespiti ve takım ayrımı (Adım 6).

Yöntem (her kare için, `scale` ölçeğinde):
  1. Arka plan çıkarma : |kare - medyan arka plan| > eşik (sabit / sabitlenmiş
                         kamera). Karşılaştırma için MOG2 de seçilebilir.
  2. Bölge             : sadece saha (+ küçük pay) — yedek kulübesi, seyirci hariç
  3. Morfoloji         : açma (gürültü) + kapama (vücut parçalarını birleştir)
  4. Kontur analizi    : bağlantılı bileşenler; homografiden hesaplanan "bu
                         noktada bir oyuncu kaç piksel olmalı" boyutuyla filtre
  5. Yapışık oyuncular : leke beklenen oyuncu alanının çok üstündeyse, leke
                         pikselleri K-means ile k = alan / beklenen alan parçaya bölünür
  6. Takım             : gövde bölgesindeki forma renginin (Lab) medyanı;
                         tüm video boyunca K-means ile kümelenir, en kalabalık
                         2 küme takımlar, diğerleri (kaleci, hakem) "diğer"

Konumlar TAM ÇÖZÜNÜRLÜK piksel (drone'da sabitlenmiş referans kare).
Oyuncunun zemin konumu (anchor): yan açıda ayaklar (kutunun alt ortası),
tepeden bakışta (drone) lekenin merkezi.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pandas as pd

import config
from cameras import CameraProfile
from src.preprocessing.background import foreground_diff, motion_threshold
from src.preprocessing.field_detection import FieldModel

TEAM_OTHER = 2       # kaleci / hakem / sınıflandırılamayan
TEAM_UNKNOWN = -1


@dataclass
class PlayerDetection:
    x: float             # zemin konumu (tam çöz. px)
    y: float
    left: float          # kutu (tam çöz. px)
    top: float
    w: float
    h: float
    color: tuple[float, float, float] = (np.nan, np.nan, np.nan)   # gövde rengi (L, a, b)
    team: int = TEAM_UNKNOWN
    color2: tuple[float, float, float] = (np.nan, np.nan, np.nan)  # gövdenin EN RENKLİ yarısının rengi


class PlayerDetector:
    def __init__(self, field_model: FieldModel, background: np.ndarray, scale: float,
                 camera: Optional[CameraProfile] = None):
        self.model = field_model
        self.scale = scale
        self.camera = camera
        self.background = background
        h, w = background.shape[:2]
        self.roi = cv2.resize(field_model.field_mask(margin_m=self._p("PLAYER_FIELD_MARGIN_M")), (w, h),
                              interpolation=cv2.INTER_NEAREST)
        self.px_per_m = self._build_px_per_m_map((w, h))   # ölçeklenmiş px / m (en için)
        # Boy için "dikey px / m": köşeden / yüksekten bakan kamerada ayakta oyuncunun boyu yatay ölçekle orantılı
        # değil (kenarlarda balıkgözü ve dik bakış). Kamera duruşu biliniyorsa 1.85 m'lik dik çubuk izdüşürülür.
        self.px_per_m_h = self._build_height_map((w, h))
        # Saha içi koşulu oyuncunun AYAĞI içindir, piksellerinin hepsi için değil: yan açıda
        # uzak kenarda 1 m zemin ~2.5 px olduğundan, çizgiye 10 m'den yakın oyuncunun gövdesi
        # görüntüde taç çizgisinin ÜSTÜNE taşar ve maske gövdeyi keserdi (leke "kısa" kalıp
        # atılıyordu; uzak 10 m şeritte bulma %0-2). Ön plan maskesi her sütunda oyuncu boyu kadar
        # yukarı uzatılır; ayak noktası ise saha + pay içinde olmalıdır (yedekler / seyirci elenir).
        self.feet_roi = self.roi
        # Uzak bölge: beklenen oyuncu boyu küçük (yan açının uzak kenarı). Orada oyuncular soluk
        # ve 3-4 px genişlikte; normal eşik ve 3x3 açma onları siler -> daha düşük eşik, açma yok.
        exp_h_px = self._p("PLAYER_HEIGHT_M") * self.px_per_m_h
        self.far = (exp_h_px < self._p("PLAYER_FAR_EXP_H_PX")).astype(np.uint8)
        if self._p("PLAYER_ANCHOR") != "center":
            self.roi = self._extend_up(self.roi, self.px_per_m_h, config.PLAYER_ROI_UP_HEIGHTS * self._p("PLAYER_HEIGHT_M"))
        # Sabit saha çizgileri: sabitleme 1-2 px kaydığında ince beyaz çizgiler
        # "hareketli" görünür (drone'da orta çizgi oyuncu sanılıyordu). Arka plan
        # görüntüsündeki çizgiler (top-hat) bulunup ön plandan çıkarılır.
        from src.preprocessing.field_detection import line_mask
        lines = line_mask(background, self.roi)
        self.static_lines = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        self.mog2 = None
        if self._p("PLAYER_BG_METHOD") == "mog2":
            self.mog2 = cv2.createBackgroundSubtractorMOG2(
                config.BG_HISTORY, config.BG_VAR_THRESHOLD, config.BG_DETECT_SHADOWS)

    def _p(self, key: str):
        return self.camera.get(key) if self.camera else getattr(config, key)

    @classmethod
    def for_source(cls, source) -> "PlayerDetector":
        det = cls(source.field_model(), source.background(), source.scale, source.camera)
        if source.camera.get("PLAYER_NOISE_K"):
            det.noise = source.background_noise()
        return det

    @staticmethod
    def _extend_up(roi: np.ndarray, px_per_m: np.ndarray, height_m: float) -> np.ndarray:
        """Maskenin her sütununu, üst sınırındaki oyuncu boyu (piksel) kadar yukarı uzatır."""
        out = roi.copy()
        has = roi.any(axis=0)
        top = np.argmax(roi > 0, axis=0)
        for c in np.nonzero(has)[0]:
            t = top[c]
            ext = int(np.ceil(height_m * px_per_m[t, c]))
            out[max(0, t - ext):t, c] = 255
        return out

    def _build_height_map(self, size: tuple[int, int], cell: int = 16) -> np.ndarray:
        """Boy için px / m haritası: görüntü-yatay kipte kamera duruşundan dik izdüşüm, yoksa en haritası."""
        if self._p("IMAGE_SCALE_MODE") != "goruntu_yatay":
            return self.px_per_m
        w, h = size
        gx, gy = np.meshgrid(np.arange(0, w, cell) + cell / 2, np.arange(0, h, cell) + cell / 2)
        H_M = self._p("PLAYER_HEIGHT_M")
        v = self.model.vertical_px(np.stack([gx.ravel(), gy.ravel()], axis=1) / self.scale, H_M)
        if v is None:
            return self.px_per_m
        from src.preprocessing.field_detection import fill_invalid_by_column
        d = fill_invalid_by_column((v * self.scale / H_M).reshape(gx.shape)).astype(np.float32)
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    def _build_px_per_m_map(self, size: tuple[int, int], cell: int = 16) -> np.ndarray:
        """Her piksel için o zemin noktasında 1 m'nin yatay piksel karşılığı (ölçeklenmiş)."""
        w, h = size
        gx, gy = np.meshgrid(np.arange(0, w, cell) + cell / 2, np.arange(0, h, cell) + cell / 2)
        if self._p("IMAGE_SCALE_MODE") == "goruntu_yatay":
            from src.preprocessing.field_detection import fill_invalid_by_column
            ppm = self.model.image_px_per_m(np.stack([gx.ravel(), gy.ravel()], axis=1) / self.scale) * self.scale
            d = fill_invalid_by_column(ppm.reshape(gx.shape)).astype(np.float32)
            return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        f = self.model.to_field(np.stack([gx.ravel(), gy.ravel()], axis=1) / self.scale)
        m = 3.0
        f[:, 0] = np.clip(f[:, 0], -m, config.FIELD_LENGTH_M + m)
        f[:, 1] = np.clip(f[:, 1], -m, config.FIELD_WIDTH_M + m)
        a, b = self.model.to_image(f - [0.5, 0]), self.model.to_image(f + [0.5, 0])
        d = (np.linalg.norm(a - b, axis=1) * self.scale).reshape(gx.shape).astype(np.float32)
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    # ------------------------------------------------------------------
    def foreground(self, frame: np.ndarray) -> np.ndarray:
        """Temizlenmiş oyuncu ön plan maskesi (0/255)."""
        if self.mog2 is not None:
            fg = self.mog2.apply(frame)
            fg = (fg == 255).astype(np.uint8) * 255          # 127 = gölge -> at
        else:
            diff = foreground_diff(frame, self.background)
            thr = np.where(self.far > 0, self._p("PLAYER_FG_THRESH_FAR"), self._p("PLAYER_FG_THRESH"))
            thr = motion_threshold(thr, getattr(self, "noise", None), self._p("PLAYER_NOISE_K"))
            fg = (diff > thr).astype(np.uint8) * 255
        fg = cv2.bitwise_and(fg, self.roi)
        if self._p("PLAYER_MASK_STATIC_LINES"):
            if self._p("PLAYER_LINE_KEEP_COLORED"):
                # Çizgi üstünde yalnız ÇİZGİYE ya da ÇİME benzeyen pikseller silinir (sabitleme titremesinde
                # çizgi 1-2 px kayınca fark "beyaz <-> yeşil" olur). Çizginin üstünde duran oyuncunun koyu /
                # renkli forması korunur: tamamı silinince ceza sahası çizgisindeki topu süren oyuncu
                # kayboluyordu (drone 14:40, 850. kare).
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
                white = (s < config.LINE_MAX_SATURATION) & (v > self._p("PLAYER_LINE_WHITE_V"))
                grass = (h >= 30) & (h <= 90) & (s >= 40)
                fg[(self.static_lines > 0) & (white | grass)] = 0
            else:
                fg[self.static_lines > 0] = 0
        opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if self._p("PLAYER_FAR_NO_OPEN"):
            # uzakta açma yerine tek piksellik gürültüyü at (8 komşudan en az 2'si ön plan)
            nb = cv2.filter2D((fg > 0).astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
            far_fg = np.where(nb >= 3, fg, 0).astype(np.uint8)
            fg = np.where(self.far > 0, far_fg, opened).astype(np.uint8)
        else:
            fg = opened
        # Dikey kapama: aynı oyuncunun kafa/gövde/bacak parçalarını birleştir
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 7)))
        return fg

    def detect(self, frame: np.ndarray) -> list[PlayerDetection]:
        fg = self.foreground(frame)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        H_M, W_M = self._p("PLAYER_HEIGHT_M"), self._p("PLAYER_WIDTH_M")
        center_anchor = self._p("PLAYER_ANCHOR") == "center"
        out: list[PlayerDetection] = []

        for i in range(1, n):
            x, y, w, h, area = stats[i]
            ax = min(x + w // 2, fg.shape[1] - 1)
            ay = min(y + (h // 2 if center_anchor else h - 1), fg.shape[0] - 1)
            ppm = float(self.px_per_m[ay, ax])
            exp_h, exp_w = H_M * float(self.px_per_m_h[ay, ax]), W_M * ppm
            exp_area = 0.6 * exp_h * exp_w       # insan silueti kutusunun ~%60'ı
            if area < self._p("PLAYER_MIN_AREA_FRAC") * exp_area or h < self._p("PLAYER_MIN_HEIGHT_FRAC") * exp_h:
                continue
            if w < self._p("PLAYER_MIN_WIDTH_FRAC") * exp_w:      # çok ince: çizgi parçası
                continue
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            xs, ys = xs + x, ys + y
            # Yapışık oyuncu sayısı: alana göre ve genişliğe göre tahminlerin büyüğü
            # (birbirinin önündeki oyuncuların toplam alanı az ama grup geniştir)
            k = max(round(area / exp_area) if area > self._p("PLAYER_SPLIT_AREA_FRAC") * exp_area else 1,
                    int(w / (self._p("PLAYER_SPLIT_WIDTH_FRAC") * exp_w)))
            k = int(np.clip(k, 1, self._p("PLAYER_MAX_SPLIT")))
            for pxs, pys in self._split(xs, ys, k):
                d = self._make(pxs, pys, lab, center_anchor)
                fx = min(int(d.x * self.scale), fg.shape[1] - 1)
                fy = min(int(d.y * self.scale), fg.shape[0] - 1)
                if self.feet_roi[fy, fx]:                     # ayak saha (+ pay) içinde
                    out.append(d)
        return out

    @staticmethod
    def _split(xs: np.ndarray, ys: np.ndarray, k: int):
        """Yapışık oyuncu lekesini piksel koordinatlarında K-means ile k parçaya böl."""
        if k <= 1 or len(xs) < 2 * k:
            yield xs, ys
            return
        # Oyuncular genelde yan yana yapışır: yatay eksen daha belirleyici
        pts = np.stack([xs, ys * 0.5], axis=1).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        # Sabit tohum: K-means++ başlangıcı OpenCV'nin ortak rastgele üretecini kullanır; tohum verilmezse sonuç
        # önceki karelerin geçmişine bağlı olur ve video parçalara bölünüp paralel işlenince birkaç leke
        # farklı bölünür (2 dk'lık videoda 64.402 tespitin 3'ü). Böylece her leke her zaman aynı bölünür.
        cv2.setRNGSeed(12345)
        _, lab, _ = cv2.kmeans(pts, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        for j in range(k):
            m = lab == j
            if m.sum() > 3:
                yield xs[m], ys[m]

    def _make(self, xs, ys, lab_img, center_anchor: bool) -> PlayerDetection:
        s = self.scale
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        w, h = x1 - x0, y1 - y0
        ax = (x0 + x1) / 2
        ay = (y0 + y1) / 2 if center_anchor else y1
        # Gövde bölgesindeki ön plan piksellerinin medyan rengi (Lab)
        t0, t1 = self._p("PLAYER_TORSO_REGION")
        m = (ys >= y0 + t0 * h) & (ys <= y0 + t1 * h)
        if m.sum() < 3:
            m = np.ones_like(xs, bool)
        px = lab_img[ys[m], xs[m]].astype(np.float32)
        col = np.median(px, axis=0)
        # Gövdenin en renkli yarısı (renk tonu doygunluğu ortancanın üstündeki pikseller): uzaktaki oyuncuda
        # yelek birkaç piksele iner, tüm gövdenin ortancası altındaki tişört / kol / zeminle nötre kayar
        # (halı saha kamera 1: kırmızı yelekli tespit oranı boy < 40 px'te %8, > 80 px'te %29). Renksiz
        # giysili oyuncuda en renkli yarı da nötr kalır.
        chroma = np.hypot(px[:, 1] - 128, px[:, 2] - 128)
        top = px[chroma >= np.median(chroma)]
        col2 = np.median(top, axis=0) if len(top) else col
        return PlayerDetection(ax / s, ay / s, x0 / s, y0 / s, w / s, h / s, tuple(float(v) for v in col),
                               color2=tuple(float(v) for v in col2))


# ---------------------------------------------------------------------------
# Takım ayrımı (forma rengi kümeleme)
# ---------------------------------------------------------------------------
class TeamClassifier:
    """
    Forma renklerini (Lab) K-means ile kümeler. En kalabalık iki küme iki
    takımdır (0, 1); küçük kümeler (kaleciler, hakem) ve merkezine çok uzak
    örnekler TEAM_OTHER olur. Aydınlığa (L) daha az ağırlık verilir; gölge ve
    bulut L'yi değiştirir, forma rengini (a, b) pek değiştirmez.
    """

    L_WEIGHT = 0.5

    def __init__(self, camera=None):
        get = camera.get if camera else (lambda key: getattr(config, key))
        self.k = get("TEAM_KMEANS_K")
        self.L_WEIGHT = get("TEAM_L_WEIGHT")

    def fit(self, colors: np.ndarray) -> "TeamClassifier":
        from sklearn.cluster import KMeans

        if self.L_WEIGHT == "auto":
            # Önce yalnız renk tonu (a, b): iki grubun tonu belirgin farklıysa (ör. kırmızı yelek / renksiz
            # karışık kıyafet) aydınlık neredeyse yok sayılır; ikisi de renksizse (beyaz / siyah forma) aydınlık
            # tam ağırlıkta. (Halı saha kamera 1: L ağırlığı 1 ile ayrım "açık / koyu" oldu, yelekli takım beyaz
            # formalılarla karıştı: tespitlerin 68 bini / 19 bini.)
            c = np.asarray(colors, np.float32)
            km0 = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.c_[0.1 * c[:, 0], c[:, 1], c[:, 2]])
            ab = km0.cluster_centers_[:, 1:]
            self.chroma_gap = float(np.linalg.norm(ab[0] - ab[1]))
            self.L_WEIGHT = 0.1 if self.chroma_gap >= config.TEAM_AUTO_CHROMA_GAP else 1.0
        X = self._feat(colors)
        k = self.k
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        counts = np.bincount(km.labels_, minlength=k)
        order = np.argsort(-counts)
        self.km = km
        self.team_of_cluster = {int(c): TEAM_OTHER for c in range(k)}
        for team, c in enumerate(order[:config.NUM_TEAMS]):
            self.team_of_cluster[int(c)] = team
        d = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
        self.typical = {c: float(np.median(d[km.labels_ == c])) + 1e-6 for c in range(k)}
        self.centers_lab = {team: colors[km.labels_ == c].mean(axis=0)
                            for c, team in self.team_of_cluster.items() if team != TEAM_OTHER}
        return self

    def predict(self, colors: np.ndarray) -> np.ndarray:
        X = self._feat(colors)
        lab = self.km.predict(X)
        d = np.linalg.norm(X - self.km.cluster_centers_[lab], axis=1)
        teams = np.array([self.team_of_cluster[int(c)] for c in lab])
        far = d > config.TEAM_OUTLIER_FACTOR * np.array([self.typical[int(c)] for c in lab])
        teams[far] = TEAM_OTHER
        return teams

    def _feat(self, colors: np.ndarray) -> np.ndarray:
        c = np.asarray(colors, np.float32)
        return np.stack([c[:, 0] * self.L_WEIGHT, c[:, 1], c[:, 2]], axis=1)


def team_display_colors(df: pd.DataFrame) -> dict[int, tuple[int, int, int]]:
    """
    Takımların ekranda gösterilecek rengi (BGR) = kendi forma renkleri (tespitlerin renk ortancası). Renksiz
    (beyaz / gri / siyah karışık) takım beyaz çizilir; iki takım birbirine çok benzerse None döner (sabit palet).
    """
    cols = ["L2", "a2", "b2"] if "a2" in df else ["L", "a", "b"]
    out = {}
    for team in (0, 1):
        g = df[df.team == team]
        if not len(g):
            return {}
        L, a, b = g[cols].median().to_numpy(np.float32)
        chroma = float(np.hypot(a - 128, b - 128))
        if chroma < 20:                                # renksiz takım (en renkli yarı ten rengini de yakalar)
            out[team] = (245, 245, 245)
            continue
        # canlı göster: aydınlığı ortaya çek, renk tonunu güçlendir
        lab = np.array([[[150, 128 + (a - 128) * 1.6, 128 + (b - 128) * 1.6]]], np.float32).clip(0, 255).astype(np.uint8)
        out[team] = tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])
    if np.linalg.norm(np.subtract(out[0], out[1])) < 80:
        return {}
    return out


# ---------------------------------------------------------------------------
# Tüm video (önbellekli)
# ---------------------------------------------------------------------------
def players_cache_path(source):
    return config.OUTPUT_DIR / "cache" / f"players_{source.video.stem}_s{source.scale:g}.csv"


def detect_range(source, start: int, end: int, seek: bool = True, progress: bool = True) -> list[tuple]:
    """[start, end) karelerinde oyuncu tespiti (paralel işlemenin bir parçası; kareler bağımsız)."""
    det = PlayerDetector.for_source(source)
    rows = []
    n = source.info.frame_count
    for idx, frame in source.frames(start, end, seek=seek):
        for d in det.detect(frame):
            rows.append((idx, d.x, d.y, d.left, d.top, d.w, d.h, *d.color, *d.color2))
        if progress and idx % 250 == 0:
            print(f"  oyuncular: kare {idx}/{n}", flush=True)
    return rows


def detect_video_players(video, use_cache: bool = True, progress: bool = True) -> pd.DataFrame:
    """
    Videonun her karesinde oyuncuları bulur, takımları atar.
    Dönüş: DataFrame [frame, x, y, left, top, w, h, L, a, b, team]
    """
    from src.preprocessing.video_source import VideoSource

    source = video if isinstance(video, VideoSource) else VideoSource(video)
    if source.camera.get("PLAYER_DETECTOR") == "yolo":
        why = _yolo_unavailable(source)
        if why is None:
            return detect_yolo_players(source, use_cache=use_cache, progress=progress)
        print(f"Uyarı: oyuncu modeli kullanılamıyor ({why}); klasik oyuncu tespitine dönülüyor.")
    path = players_cache_path(source)
    if use_cache and path.exists():
        df = pd.read_csv(path)
        # Takım ataması saklanan renklerden her seferinde yeniden yapılır (~1 sn): takım
        # ayarı değişince videoyu baştan işlemek gerekmesin.
        if len(df):
            df["team"] = assign_teams(df, source.camera)
        return df

    from src.preprocessing.parallel import map_frames
    rows = map_frames("players", source, progress=progress, label="oyuncular")      # çekirdeklere paylaştırılır
    df = pd.DataFrame(rows, columns=["frame", "x", "y", "left", "top", "w", "h", "L", "a", "b", "L2", "a2", "b2"])
    df["team"] = assign_teams(df, source.camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Derin öğrenme ile oyuncu kutusu (isteğe bağlı: PLAYER_DETECTOR = "yolo")
# ---------------------------------------------------------------------------
def _yolo_unavailable(source) -> Optional[str]:
    """Hazır insan modeli kullanılabilir mi? Değilse nedeni. Tespitler önbellekteyse GPU / kütüphane gerekmez."""
    from src.detection.yolo_detector import cache_path
    w = source.camera.get("PLAYER_YOLO_WEIGHTS")
    if cache_path(source.video, w).exists():
        return None
    if not (config.ROOT_DIR / w).exists():
        return f"{w} bulunamadı"
    try:
        import torch
        import ultralytics  # noqa: F401
    except ImportError:
        return "ultralytics / torch kurulu değil (requirements-yolo.txt)"
    if not torch.cuda.is_available():
        return "NVIDIA GPU (CUDA) yok"
    return None


def yolo_players_cache_path(source):
    return config.OUTPUT_DIR / "cache" / f"players_{source.video.stem}_yolo.csv"


def detect_yolo_players(source, use_cache: bool = True, progress: bool = True) -> pd.DataFrame:
    """
    Oyuncu kutuları hazır COCO modelinin "insan" sınıfından (models/yolo11x.pt, 1920 px). Klasik yolla aynı tablo:
    [frame, x, y, left, top, w, h, L, a, b, L2, a2, b2, team]. Model yalnız kutuyu verir; geri kalan klasik kalır:
      - zemin konumu = kutunun alt ortası (ayaklar); ayak saha + PLAYER_FIELD_MARGIN_M içinde olmalı (tel örgü
        arkasındaki seyirci, yedekler, kale arkasındakiler elenir)
      - forma rengi = gövde bölgesinde (kutunun orta yarısı, PLAYER_TORSO_REGION) medyan arka plandan farklı
        piksellerin Lab ortancası ve en renkli yarısı (kutudaki çim takım rengine karışmasın)
      - takım = aynı K-means kümelemesi (assign_teams)
    """
    from src.detection.yolo_detector import PERSON, run_video

    path = yolo_players_cache_path(source)
    if use_cache and path.exists():
        df = pd.read_csv(path)
        if len(df):
            df["team"] = assign_teams(df, source.camera)
        return df

    get = source.camera.get
    raw = run_video(source.video, get("PLAYER_YOLO_WEIGHTS"), imgsz=1920, conf=0.05, batch=2, progress=progress)
    raw = raw[(raw.cls == PERSON) & (raw.conf >= get("PLAYER_YOLO_CONF"))]
    feet_ok = source.field_model().field_mask(margin_m=get("PLAYER_FIELD_MARGIN_M"))
    H, W = feet_ok.shape[:2]
    fx = ((raw.x1 + raw.x2) / 2).clip(0, W - 1).astype(int).to_numpy()
    fy = raw.y2.clip(0, H - 1).astype(int).to_numpy()
    raw = raw[feet_ok[fy, fx] > 0]
    by_frame = {f: g for f, g in raw.groupby("frame")}

    bg = cv2.resize(source.background(), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.int16)
    t0, t1 = get("PLAYER_TORSO_REGION")
    rows = []
    n = source.info.frame_count
    for idx, frame in source.frames(0, n, scale=1.0):          # tam çözünürlük (kutular tam çöz. px)
        g = by_frame.get(idx)
        if g is None:
            continue
        lab = None
        for r in g.itertuples(index=False):
            x1, y1, x2, y2 = r.x1, r.y1, r.x2, r.y2
            w, h = x2 - x1, y2 - y1
            cx0, cx1 = int(x1 + 0.25 * w), int(np.ceil(x1 + 0.75 * w))
            cy0, cy1 = int(y1 + t0 * h), int(np.ceil(y1 + t1 * h))
            cx0, cy0 = max(cx0, 0), max(cy0, 0)
            cx1, cy1 = min(max(cx1, cx0 + 1), W), min(max(cy1, cy0 + 1), H)
            if lab is None:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            crop = lab[cy0:cy1, cx0:cx1].reshape(-1, 3).astype(np.float32)
            diff = np.abs(frame[cy0:cy1, cx0:cx1].astype(np.int16) - bg[cy0:cy1, cx0:cx1]).sum(axis=2).ravel()
            fg = diff > 3 * get("PLAYER_FG_THRESH")
            px = crop[fg] if fg.sum() >= 6 else crop
            if not len(px):
                continue
            col = np.median(px, axis=0)
            chroma = np.hypot(px[:, 1] - 128, px[:, 2] - 128)
            top = px[chroma >= np.median(chroma)]
            col2 = np.median(top, axis=0) if len(top) else col
            rows.append((idx, (x1 + x2) / 2, y2, x1, y1, w, h, *map(float, col), *map(float, col2)))
        if progress and idx % 500 == 0:
            print(f"  oyuncular (model): kare {idx}/{n}", flush=True)
    df = pd.DataFrame(rows, columns=["frame", "x", "y", "left", "top", "w", "h", "L", "a", "b", "L2", "a2", "b2"])
    if len(df):
        df["team"] = assign_teams(df, source.camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["team"], errors="ignore").to_csv(path, index=False)
    return df


def assign_teams(df: pd.DataFrame, camera=None, max_fit_samples: int = 20000) -> np.ndarray:
    get = camera.get if camera else (lambda key: getattr(config, key))
    cols = ["L2", "a2", "b2"] if get("TEAM_COLOR_FEATURE") == "renkli_yari" and "a2" in df else ["L", "a", "b"]
    colors = df[cols].to_numpy()
    fit_idx = np.random.default_rng(0).permutation(len(colors))[:max_fit_samples]
    clf = TeamClassifier(camera).fit(colors[fit_idx])
    return clf.predict(colors)
