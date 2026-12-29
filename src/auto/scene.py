"""
Genel analiz 1/2 — sahne çözümlemesi: videonun kendisinden öğrenilenler.

Hiçbir değer videoya özel elle verilmez; hepsi videodan ölçülür:
  1. Çim rengi   : oyun karelerindeki doygun piksellerin ton (hue) histogramının
                   yeşil bölgedeki tepe noktası; çim = tepe ± HUE_WIDTH.
  2. Oyun karesi : çim oranı düşük kareler (logo animasyonu, yakın çekim,
                   seyirci, reklam) analiz dışı.
  3. Kamera hareketi: ardışık kareler arasında ORB köşe eşleştirme + RANSAC ile
                   benzerlik dönüşümü (öteleme + dönme + ölçek/zoom). Başarısız
                   eşleşme veya renk dağılımında sıçrama = kurgu kesmesi.
  4. Çekim (shot): kesmeler arası, oyun karelerinden oluşan kesintisiz parça.
                   Her çekimde kareler ilk kareye göre hizalanır (C_t matrisleri).
  5. Yazı/logo   : kamera kayarken EKRANDA yerinde duran kenarlar. Kamera
                   belirgin şekilde kaymış kare çiftlerinde, aynı pikselde iki
                   karede de kenar varsa bu sahnenin değil ekranın parçasıdır.
                   Kamera hiç kaymıyorsa yazı zaten arka plana karışır, maske gerekmez.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.frame_utils import get_video_info, iter_frames

PROC_MAX_PIXELS = 1.6e6     # işlem çözünürlüğü: kare en fazla bu kadar piksel (geniş panoramada
                            # uzun kenara göre küçültmek oyuncuları birkaç piksele indirir)
JPEG_QUALITY = 95
CACHE_FRAMES = 64
MOTION_MAX_PIXELS = 2.5e5   # kamera hareketi bu çözünürlükte ölçülür (piksel sayısı)
HUE_WIDTH = 14              # çim ton aralığı: tepe ± bu (OpenCV hue 0-180)
MIN_GRASS_FRAC = 0.15       # bundan az çimi olan kare oyun görüntüsü değil
MIN_INLIERS = 20            # kamera hareketi için gereken en az eşleşen köşe
CUT_HIST_CORR = 0.6         # ardışık kare renk histogramı benzerliği bunun altındaysa kesme
MIN_SHOT_SEC = 0.6          # daha kısa çekimler analiz edilmez
OVERLAY_MIN_SHIFT = 0.12    # yazı tespiti için kamera en az görüntü genişliğinin bu kadarı kaymış olmalı
OVERLAY_VOTE = 0.4
WHITE_SAT_RATIO = 0.7


@dataclass
class Scene:
    path: Path
    fps: float
    scale: float                        # işlem çözünürlüğü / orijinal
    frames: "FrameStore"                # N kare, işlem çözünürlüğünde
    grass: tuple                        # (h_lo, h_hi, s_min, v_min)
    grass_frac: np.ndarray              # (N,)
    play: np.ndarray                    # (N,) bool
    shot: np.ndarray                    # (N,) çekim no, -1 = analiz dışı
    C: np.ndarray                       # (N, 3, 3) kare -> çekimin ilk karesi koordinatı
    overlay: np.ndarray                 # (H, W) uint8, 255 = eklenmiş yazı/logo
    camera_moves: bool
    notes: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.frames)

    def grass_mask(self, img: np.ndarray) -> np.ndarray:
        lo, hi, smin, vmin = self.grass
        return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (lo, smin, vmin), (hi, 255, 255))

    def white_mask(self, img: np.ndarray, hsv: np.ndarray | None = None) -> np.ndarray:
        """
        Beyaz (saha çizgisi, top): çimden belirgin şekilde AZ doygun ve daha parlak.
        Eşikler bu karenin çiminden ölçülür (gece / sis / gün ışığına uyum):
        doygunluk < çim medyanının WHITE_SAT_RATIO katı, parlaklık > çim medyanı.
        Parlayan sentetik çim de parlaktır ama hâlâ doygun yeşildir -> elenir.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        g = self.grass_mask(img) > 0
        if g.sum() < 100:
            return np.zeros(img.shape[:2], bool)
        s_med = np.median(hsv[:, :, 1][g])
        v_med = np.median(hsv[:, :, 2][g])
        return (hsv[:, :, 1] < WHITE_SAT_RATIO * s_med) & (hsv[:, :, 2] > v_med + 15)

    def shots(self) -> list[tuple[int, int]]:
        """(ilk, son) kare aralıkları."""
        out = []
        for s in np.unique(self.shot[self.shot >= 0]):
            idx = np.nonzero(self.shot == s)[0]
            out.append((int(idx[0]), int(idx[-1])))
        return out


# ---------------------------------------------------------------------------
class FrameStore:
    """
    Kareler bellekte JPEG olarak sıkıştırılmış tutulur (~10 kat küçük), istenince
    açılır; son açılanlar önbellekte. Arka plan için bir kareye onlarca kez erişilir,
    videoyu her seferinde baştan okumak (seek) çok yavaş olurdu.
    """

    def __init__(self, shape_hw: tuple[int, int]):
        self._jpg: list[bytes] = []
        self.hw = shape_hw
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def append(self, img: np.ndarray) -> None:
        self._jpg.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes())

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (len(self._jpg), *self.hw, 3)

    def __len__(self) -> int:
        return len(self._jpg)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        i = int(i)
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        img = cv2.imdecode(np.frombuffer(self._jpg[i], np.uint8), cv2.IMREAD_COLOR)
        self._cache[i] = img
        if len(self._cache) > CACHE_FRAMES:
            self._cache.popitem(last=False)
        return img

    def __iter__(self):
        return (self[k] for k in range(len(self)))


def load_frames(path: Path, max_sec: float | None = None) -> tuple[FrameStore, float, float]:
    info = get_video_info(path)
    scale = min(1.0, float(np.sqrt(PROC_MAX_PIXELS / (info.width * info.height))))
    w, h = int(round(info.width * scale)), int(round(info.height * scale))
    end = int(max_sec * info.fps) + 1 if max_sec else None
    store = FrameStore((h, w))
    for _, f in iter_frames(path, end_frame=end):
        store.append(f if scale == 1.0 else cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA))
    return store, info.fps, scale


def estimate_grass(frames: np.ndarray) -> tuple:
    """Çim rengi: yeşil bölgedeki (hue 25-100) baskın ton."""
    sample = frames[:: max(1, len(frames) // 40)]
    hsv = np.concatenate([cv2.cvtColor(f[::4, ::4], cv2.COLOR_BGR2HSV).reshape(-1, 3) for f in sample])
    H, S, V = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    m = (S > 40) & (V > 40) & (H >= 25) & (H <= 100)
    hist = np.bincount(H[m], minlength=181).astype(float)
    hist = np.convolve(hist, np.ones(5) / 5, "same")
    peak = int(np.argmax(hist))
    lo, hi = max(peak - HUE_WIDTH, 20), min(peak + HUE_WIDTH, 105)
    g = m & (H >= lo) & (H <= hi)
    smin = int(max(30, np.percentile(S[g], 3))) if g.any() else 40
    vmin = int(max(30, np.percentile(V[g], 2))) if g.any() else 40
    return lo, hi, smin, vmin


def _gray_small(img: np.ndarray, r: float) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _dominant_motion(p0: np.ndarray, p1: np.ndarray, models: int = 3) -> np.ndarray | None:
    """
    Eşleşmelerde birden fazla hareket olabilir: sahne (kamera), ekrandaki yazı
    (hiç kıpırdamaz), koşan bir oyuncu. RANSAC ile sırayla en fazla `models` model
    bulunur (her seferinde öncekinin inlier'ları çıkarılır); kamera hareketi,
    inlier noktaları görüntüde EN GENİŞ ALANA yayılan modeldir (yazı ince bir
    şerit, oyuncu küçük bir leke kaplar).
    """
    best, best_area = None, 0.0
    rest = np.ones(len(p0), bool)
    for _ in range(models):
        if rest.sum() < MIN_INLIERS:
            break
        A, inl = cv2.estimateAffinePartial2D(p0[rest], p1[rest], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if A is None or inl.sum() < MIN_INLIERS:
            break
        pts = p0[rest][inl[:, 0] > 0]
        area = cv2.contourArea(cv2.convexHull(pts))
        if area > best_area:
            best, best_area = A, area
        idx = np.nonzero(rest)[0]
        rest[idx[inl[:, 0] > 0]] = False
    return best


def estimate_motion(frames: np.ndarray, play: np.ndarray, overlay: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    """
    M[t]: kare t-1 koordinatını kare t koordinatına götüren 3x3 benzerlik dönüşümü
    (işlem çözünürlüğünde). ok[t]=False -> eşleşme başarısız veya kesme.
    """
    n, H, W = frames.shape[:3]
    r = min(1.0, float(np.sqrt(MOTION_MAX_PIXELS / (H * W))))
    orb = cv2.ORB_create(1500, fastThreshold=10)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    fmask = None
    if overlay is not None:
        fmask = cv2.resize(cv2.bitwise_not(cv2.dilate(overlay, np.ones((9, 9), np.uint8))), None, fx=r, fy=r,
                           interpolation=cv2.INTER_NEAREST)
    M = np.tile(np.eye(3), (n, 1, 1))
    ok = np.zeros(n, bool)
    prev_kp = prev_des = prev_hist = None
    S = np.diag([1 / r, 1 / r, 1])
    for t in range(n):
        g = _gray_small(frames[t], r)
        kp, des = orb.detectAndCompute(g, fmask)
        hsv = cv2.cvtColor(frames[t][::4, ::4], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if t and play[t] and play[t - 1] and des is not None and prev_des is not None:
            same_scene = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) >= CUT_HIST_CORR
            matches = bf.match(prev_des, des) if same_scene else []
            if len(matches) >= MIN_INLIERS:
                p0 = np.float32([prev_kp[m.queryIdx].pt for m in matches])
                p1 = np.float32([kp[m.trainIdx].pt for m in matches])
                A = _dominant_motion(p0, p1)
                if A is not None:
                    A3 = np.vstack([A, [0, 0, 1]])
                    A3 = S @ A3 @ np.linalg.inv(S)            # işlem çözünürlüğüne
                    if np.abs(A3[:2, 2]).max() < 0.3 and abs(np.linalg.det(A3[:2, :2]) - 1) < 0.002:
                        A3 = np.eye(3)                         # titreşim: sabit kamera
                    M[t], ok[t] = A3, True
        prev_kp, prev_des, prev_hist = kp, des, hist
    return M, ok


def build_shots(play: np.ndarray, ok: np.ndarray, M: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(play)
    shot = np.full(n, -1)
    C = np.tile(np.eye(3), (n, 1, 1))
    sid, start = -1, None
    for t in range(n):
        if not play[t]:
            start = None
            continue
        if start is None or not ok[t]:
            sid += 1
            start = t
            C[t] = np.eye(3)
        else:
            C[t] = C[t - 1] @ np.linalg.inv(M[t])
        shot[t] = sid
    for s in range(sid + 1):                           # çok kısa çekimleri at
        idx = shot == s
        if idx.sum() < MIN_SHOT_SEC * fps:
            shot[idx] = -1
    _, shot[shot >= 0] = np.unique(shot[shot >= 0], return_inverse=True)
    return shot, C


def detect_overlay(frames: np.ndarray, shot: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Kamera belirgin kaymışken aynı pikselde kalan kenarlar = eklenmiş yazı/logo."""
    n, H, W = frames.shape[:3]
    idx = np.nonzero(shot >= 0)[0]
    pairs = []
    for t in idx[:: max(1, len(idx) // 200)]:
        for u in idx[(idx > t) & (shot[idx] == shot[t])][::7]:
            shift = np.linalg.norm((np.linalg.inv(C[u]) @ C[t] @ [W / 2, H / 2, 1])[:2] - [W / 2, H / 2])
            if shift > OVERLAY_MIN_SHIFT * W:
                pairs.append((t, u))
                break
    if len(pairs) < 5:
        return np.zeros((H, W), np.uint8)
    pairs = pairs[:: max(1, len(pairs) // 60)]
    # Sık dokulu yüzeylerde (tel örgü, tribün) kenarlar tesadüfen çakışır; yazıda ise
    # piksel değerleri de birebir aynıdır -> kenar çakışması + gri değer eşitliği
    k3 = np.ones((3, 3), np.uint8)
    votes = np.zeros((H, W), np.float32)
    for t, u in pairs:
        gt, gu = (cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY) for i in (t, u))
        et, eu = (cv2.dilate(cv2.Canny(g, 60, 150), k3) > 0 for g in (gt, gu))
        same = cv2.absdiff(cv2.blur(gt, (5, 5)), cv2.blur(gu, (5, 5))) < 10
        votes += et & eu & same
    ov = (votes / len(pairs) >= OVERLAY_VOTE).astype(np.uint8) * 255
    ov = cv2.morphologyEx(ov, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n_cc, lab, st, _ = cv2.connectedComponentsWithStats(ov)
    keep = np.zeros_like(ov)
    for k in range(1, n_cc):                            # tek tük tesadüfi kenarları at
        if st[k, cv2.CC_STAT_AREA] >= 0.0005 * H * W:       # harf içleri de dahil: dışbükey örtü
            pts = cv2.findNonZero((lab == k).astype(np.uint8))
            cv2.fillConvexPoly(keep, cv2.convexHull(pts), 255)
    return cv2.dilate(keep, np.ones((7, 7), np.uint8))


def analyze_scene(path: Path, max_sec: float | None = None, log=print) -> Scene:
    frames, fps, scale = load_frames(path, max_sec)
    n, H, W = frames.shape[:3]
    log(f"  {n} kare, {fps:.2f} fps, işlem çözünürlüğü {W}x{H}")
    grass = estimate_grass(frames)
    sc = Scene(Path(path), fps, scale, frames, grass, np.zeros(n), np.zeros(n, bool), np.full(n, -1),
               np.tile(np.eye(3), (n, 1, 1)), np.zeros((H, W), np.uint8), False)
    sc.grass_frac = np.array([(sc.grass_mask(f[::2, ::2]) > 0).mean() for f in frames])
    sc.play = sc.grass_frac >= MIN_GRASS_FRAC
    log(f"  çim tonu {grass[0]}-{grass[1]} (hue); oyun görüntüsü: %{100 * sc.play.mean():.0f} kare")

    M, ok = estimate_motion(frames, sc.play)
    sc.shot, sc.C = build_shots(sc.play, ok, M, fps)
    sc.overlay = detect_overlay(frames, sc.shot, sc.C)
    if sc.overlay.any():                                # yazı köşeleri hareketi yanıltmasın: tekrar ölç
        log(f"  eklenmiş yazı/logo: görüntünün %{100 * (sc.overlay > 0).mean():.1f}'i maskelendi")
        M, ok = estimate_motion(frames, sc.play, sc.overlay)
        sc.shot, sc.C = build_shots(sc.play, ok, M, fps)
    shifts = [np.linalg.norm(M[t][:2, 2]) for t in range(n) if ok[t]]
    sc.camera_moves = bool(shifts) and float(np.percentile(shifts, 75)) > 0.5
    log(f"  kamera: {'hareketli' if sc.camera_moves else 'sabit'}; {len(sc.shots())} çekim, "
        f"analiz edilebilir: %{100 * (sc.shot >= 0).mean():.0f} kare")
    return sc
