"""
Saha tespiti ve perspektif dönüşüm / homografi (Adım 3).

Koordinat sistemi (saha, metre):
    x: 0 -> 105  (sol kale çizgisinden sağ kale çizgisine)
    y: 0 -> 68   (kameradan uzak yan çizgiden yakın yan çizgiye)

İşlem akışı:
  1. HSV'de çim yeşilini maskele, morfolojik açma/kapama ile temizle,
     en büyük bileşeni saha bölgesi olarak al              -> grass_mask()
  2. Saha içindeki beyaz çizgileri white top-hat ile çıkar,
     Canny + Hough Line Transform ile doğru parçalarını bul -> detect_field_lines()
  3. Saha noktası <-> piksel eşleşmelerinden homografi hesapla
     (>=4 nokta; 4 nokta için cv2.getPerspectiveTransform, fazlası için
     cv2.findHomography + RANSAC)                           -> compute_homography()
  4. Saha şablonunu kareye geri yansıtıp tespit edilen beyaz çizgilerle
     örtüşmesini ölçerek homografiyi doğrula               -> line_alignment_score()

Kamera sabit (drone ise sabitlenmiş) olduğundan homografi kamera başına bir
kez hesaplanır ve data/calibration/homography_<kamera>.json dosyasına kaydedilir.

Komut satırı (kalibrasyon + debug görselleri):
    python -m src.preprocessing.field_detection                          # yan açı
    python -m src.preprocessing.field_detection --video data/raw_videos/test_2min_D_20220220_1_0000_0120.mp4
    python -m src.preprocessing.field_detection --video X.mp4 --manual   # elle nokta seçimi
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

import config
from src.preprocessing.frame_utils import save_frame

# ---------------------------------------------------------------------------
# 1) Çim / saha bölgesi segmentasyonu
# ---------------------------------------------------------------------------


def grass_mask(frame: np.ndarray, keep_largest: bool = True) -> np.ndarray:
    """
    Çim piksellerinin ikili maskesi (0/255).

    HSV eşikleme gürültülü sonuç verir (oyuncular, çizgiler çimde delik açar,
    ağaçlar vb. yanlış pozitif üretir). Bu yüzden:
      - açma (opening): küçük yanlış pozitif lekeleri siler
      - kapama (closing): oyuncu/çizgi kaynaklı delikleri doldurur
      - en büyük bağlantılı bileşen: saha dışındaki yeşil alanları eler
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(config.GRASS_HSV_LOWER), np.array(config.GRASS_HSV_UPPER))

    k = max(3, int(round(frame.shape[1] / 650)) | 1)  # çözünürlüğe göre çekirdek
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    kc = k * 5
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))

    if keep_largest:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    return mask


# ---------------------------------------------------------------------------
# 2) Saha çizgisi tespiti
# ---------------------------------------------------------------------------


def line_mask(frame: np.ndarray, field_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Beyaz saha çizgilerinin ikili maskesi.

    White top-hat = görüntü - açılış(görüntü): çekirdekten ince olan parlak
    yapıları (çizgiler) bırakır, geniş parlak alanları (gökyüzü, aydınlık çim)
    bastırır. Böylece mutlak parlaklığa değil yerel kontrasta bakılır.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    k = config.LINE_TOPHAT_KERNEL
    tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    mask = ((tophat > config.LINE_TOPHAT_THRESH) & (s < config.LINE_MAX_SATURATION)).astype(np.uint8) * 255
    if field_mask is not None:
        # Saha kenarındaki çizgiler maskenin hemen sınırında kalabilir -> maskeyi biraz genişlet
        grown = cv2.dilate(field_mask, np.ones((15, 15), np.uint8))
        mask = cv2.bitwise_and(mask, grown)
    return mask


def detect_field_lines(frame: np.ndarray, field_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Canny + olasılıksal Hough dönüşümü ile saha çizgisi doğru parçaları.
    Dönüş: (N, 4) dizi, her satır x1, y1, x2, y2.
    """
    if field_mask is None:
        field_mask = grass_mask(frame)
    lm = line_mask(frame, field_mask)
    edges = cv2.Canny(lm, config.CANNY_LOW, config.CANNY_HIGH)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=config.HOUGH_LINE_THRESHOLD,
        minLineLength=config.HOUGH_MIN_LINE_LENGTH,
        maxLineGap=config.HOUGH_MAX_LINE_GAP,
    )
    # OpenCV 4: (N,1,4), OpenCV 5: (N,4) -> ikisini de (N,4) yap
    return np.zeros((0, 4), np.int32) if lines is None else lines.reshape(-1, 4).astype(np.int32)


# ---------------------------------------------------------------------------
# 3) Saha şablonu (metre cinsinden çizgi geometrisi)
# ---------------------------------------------------------------------------


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 48) -> np.ndarray:
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def fill_invalid_by_column(grid: np.ndarray) -> np.ndarray:
    """Izgara haritasında NaN hücreler (ufkun ötesi) aynı sütundaki en yakın geçerli değerle doldurulur."""
    g = np.array(grid, np.float64)
    fallback = np.nanmedian(g) if np.isfinite(g).any() else 1.0
    for j in range(g.shape[1]):
        col = g[:, j]
        ok = np.isfinite(col)
        if not ok.any():
            col[:] = fallback
        elif not ok.all():
            col[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), col[ok])
    return g


def pitch_polylines(length: float | None = None, width: float | None = None) -> list[np.ndarray]:
    """
    Sahanın tüm çizgileri, saha koordinatında polyline listesi (ölçüler config'ten, çağrı anında:
    halı saha gibi farklı ölçülü sahalarda da doğru çizilsin).
    Daire/yaylar örneklenmiş noktalarla temsil edilir; homografi doğruları
    doğruya götürdüğü için düz çizgilerde iki uç nokta yeterlidir.
    """
    L = config.FIELD_LENGTH_M if length is None else length
    W = config.FIELD_WIDTH_M if width is None else width
    cy = W / 2
    pa_d, pa_w = config.PENALTY_AREA_DEPTH_M, config.PENALTY_AREA_WIDTH_M
    ga_d, ga_w = config.GOAL_AREA_DEPTH_M, config.GOAL_AREA_WIDTH_M
    r, spot_m = config.CENTER_CIRCLE_R_M, config.PENALTY_SPOT_M
    lines = [
        np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float),     # sınır
        np.array([[L / 2, 0], [L / 2, W]], float),                      # orta çizgi
        _arc(L / 2, cy, r, 0, 360, 96),                                 # orta yuvarlak
    ]
    for x0, sgn in ((0.0, 1), (L, -1)):  # sol ve sağ yarı saha
        lines.append(np.array([[x0, cy - pa_w / 2], [x0 + sgn * pa_d, cy - pa_w / 2],
                               [x0 + sgn * pa_d, cy + pa_w / 2], [x0, cy + pa_w / 2]], float))
        lines.append(np.array([[x0, cy - ga_w / 2], [x0 + sgn * ga_d, cy - ga_w / 2],
                               [x0 + sgn * ga_d, cy + ga_w / 2], [x0, cy + ga_w / 2]], float))
        # Ceza yayı: penaltı noktası merkezli, ceza sahası dışında kalan kısım (yalnız yay dışarı taşıyorsa)
        if 0 < pa_d - spot_m < r:
            spot = x0 + sgn * spot_m
            half = np.degrees(np.arccos((pa_d - spot_m) / r))
            base = 0 if sgn == 1 else 180
            lines.append(_arc(spot, cy, r, base - half, base + half))
    return lines


def render_topview_template(px_per_m: int = config.TOPVIEW_PX_PER_M, margin_m: float = 5.0) -> np.ndarray:
    """Kuşbakışı saha şablonu görüntüsü (yeşil zemin + beyaz çizgiler)."""
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    img = np.full((int((W + 2 * margin_m) * px_per_m), int((L + 2 * margin_m) * px_per_m), 3),
                  (60, 130, 60), np.uint8)
    for pl in pitch_polylines():
        pts = ((pl + margin_m) * px_per_m).round().astype(np.int32)
        cv2.polylines(img, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# 4) Homografi
# ---------------------------------------------------------------------------


def load_keypoints(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    SoccerTrack formatındaki keypoint dosyasını okur:
        {"(x_m, y_m)": [px, py], ...}
    Dönüş: (saha_noktaları Nx2 [m], görüntü_noktaları Nx2 [px])
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    field_pts, img_pts = [], []
    for key, (px, py) in data.items():
        fx, fy = (float(v) for v in key.strip("() ").split(","))
        field_pts.append((fx, fy))
        img_pts.append((px, py))
    return np.array(field_pts, np.float64), np.array(img_pts, np.float64)


@dataclass
class FieldModel:
    """
    Görüntü (tam çözünürlük piksel) <-> saha (metre) dönüşümü.

    H     : görüntü -> saha homografisi (3x3)
    H_inv : saha -> görüntü
    Lens (isteğe bağlı, meta["lens"] = {"f", "cx", "cy", "k": [k1, k2, k3, k4]}; tam çözünürlük px):
    geniş açılı / balıkgözü kameralarda (halı saha) saha çizgileri görüntüde EĞRİDİR, tek homografi yetmez.
    O zaman H, bükülmesi giderilmiş piksel -> saha dönüşümüdür: noktalar önce düzeltilir
    (cv2.fisheye.undistortPoints), saha -> görüntüde tersine bükülür (cv2.fisheye.distortPoints).
    meta["scale"]: lensli modelde küçültülmüş karelerde çalışırken ölçek (scaled()).
    """
    H: np.ndarray
    image_size: tuple[int, int]                 # (genişlik, yükseklik)
    reprojection_error_m: float = float("nan")
    num_inliers: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    # --- lens ----------------------------------------------------------
    @property
    def lens(self) -> dict | None:
        return self.meta.get("lens")

    def _lens_kd(self):
        L = self.lens
        K = np.array([[L["f"], 0, L["cx"]], [0, L["f"], L["cy"]], [0, 0, 1]], np.float64)
        return K, np.asarray(L["k"], np.float64).reshape(4, 1)

    def undistort(self, pts_px: np.ndarray) -> np.ndarray:
        """Piksel (bu modelin ölçeğinde) -> bükülmesi giderilmiş TAM ÇÖZÜNÜRLÜK piksel (lens yoksa aynen)."""
        pts = np.asarray(pts_px, np.float64).reshape(-1, 2)
        if not self.lens:
            return pts
        pts = pts / self.meta.get("scale", 1.0)
        K, D = self._lens_kd()
        return cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)

    def distort(self, pts_u: np.ndarray) -> np.ndarray:
        """Bükülmesi giderilmiş tam çöz. piksel -> görüntü pikseli (bu modelin ölçeğinde)."""
        pts = np.asarray(pts_u, np.float64).reshape(-1, 2)
        if not self.lens:
            return pts
        K, D = self._lens_kd()
        n = (pts - [self.lens["cx"], self.lens["cy"]]) / self.lens["f"]
        out = cv2.fisheye.distortPoints(n.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        return out * self.meta.get("scale", 1.0)

    def beyond_horizon(self, pts_px: np.ndarray) -> np.ndarray:
        """Homografide ufkun ötesine düşen pikseller (payda saha merkezindekinin tersi işaretli)."""
        u = self.undistort(pts_px)
        den = np.c_[u, np.ones(len(u))] @ self.H[2]
        c = self.undistort(self.to_image(np.array([[config.FIELD_LENGTH_M / 2, config.FIELD_WIDTH_M / 2]])))[0]
        return np.sign(den) != np.sign(np.r_[c, 1.0] @ self.H[2])

    # --- nokta dönüşümleri ---------------------------------------------
    def to_field(self, pts_px: np.ndarray) -> np.ndarray:
        """Piksel noktaları (Nx2) -> saha koordinatı (Nx2, metre)."""
        pts = self.undistort(pts_px) if self.lens else np.asarray(pts_px, np.float64)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def to_image(self, pts_m: np.ndarray) -> np.ndarray:
        """Saha koordinatı (Nx2, metre) -> piksel (Nx2)."""
        pts = np.asarray(pts_m, np.float64).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)
        return self.distort(out) if self.lens else out

    def is_on_field(self, pts_px: np.ndarray, margin_m: float = 0.0) -> np.ndarray:
        f = self.to_field(pts_px)
        return ((f[:, 0] >= -margin_m) & (f[:, 0] <= config.FIELD_LENGTH_M + margin_m) &
                (f[:, 1] >= -margin_m) & (f[:, 1] <= config.FIELD_WIDTH_M + margin_m))

    def scaled(self, scale: float) -> "FieldModel":
        """
        Kareler `scale` oranında küçültülerek işlendiğinde kullanılacak model.
        Küçük karedeki p' = s*p olduğundan H' = H @ diag(1/s, 1/s, 1).
        """
        w, h = self.image_size
        if self.lens:                       # lensli modelde H tam çözünürlükte kalır; ölçek dönüşümde uygulanır
            s0 = self.meta.get("scale", 1.0)
            return FieldModel(self.H, (int(round(w * scale)), int(round(h * scale))), self.reprojection_error_m,
                              self.num_inliers, dict(self.meta, scale=s0 * scale))
        S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])
        return FieldModel(self.H @ S_inv, (int(round(w * scale)), int(round(h * scale))),
                          self.reprojection_error_m, self.num_inliers, dict(self.meta, scale=scale))

    # --- görsel yardımcılar --------------------------------------------
    def field_polygon_image(self, margin_m: float = 0.0) -> np.ndarray:
        """Saha sınırının (+ her yönde margin_m pay) görüntüdeki dörtgeni (4x2, piksel)."""
        L, W, m = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M, margin_m
        return self.to_image(np.array([[-m, -m], [L + m, -m], [L + m, W + m], [-m, W + m]], float))

    def field_outline_image(self, margin_m: float = 0.0, n: int = 60) -> np.ndarray:
        """Saha sınırı, kenar başına n noktayla (lensli kamerada kenarlar eğri)."""
        L, W, m = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M, margin_m
        c = np.array([[-m, -m], [L + m, -m], [L + m, W + m], [-m, W + m], [-m, -m]], float)
        dense = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b in zip(c[:-1], c[1:])])
        return self.to_image(dense)

    def field_mask(self, margin_m: float = 0.0) -> np.ndarray:
        """
        Homografiden elde edilen saha bölgesi maskesi. Renk tabanlı çim
        maskesinden daha güvenilirdir (yan sahalar, kum alan vb. dahil olmaz).
        Taç/korner için topun saha dışına çıktığı anlar da görülmeli -> margin_m.
        """
        w, h = self.image_size
        if self.lens:
            # Lensli kamerada saha sınırını çokgen olarak çizmek güvenilmez: görüntünün çok dışındaki köşeler
            # (ör. kameranın altında kalan yakın köşe) lens / homografi tersinde "katlanır", çokgen kendini keser
            # ve dolguda sahayı çapraz kesen boşluk açılır (halı saha kamera 1'de görüldü). Bunun yerine her
            # piksel sahaya çevrilip içeride mi diye bakılır (2 px ızgara, sonra büyütme).
            step = 2
            gx, gy = np.meshgrid(np.arange(0, w, step) + step / 2, np.arange(0, h, step) + step / 2)
            P = np.stack([gx.ravel(), gy.ravel()], axis=1)
            f = self.to_field(P)
            L, W, mm = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M, margin_m
            ok = ((f[:, 0] >= -mm) & (f[:, 0] <= L + mm) & (f[:, 1] >= -mm) & (f[:, 1] <= W + mm)
                  & ~self.beyond_horizon(P))
            small = (ok.reshape(gx.shape) * 255).astype(np.uint8)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [self.field_polygon_image(margin_m).round().astype(np.int32)], 255)
        return m

    def camera_pose(self):
        """
        Homografiden kameranın sahaya göre duruşu: (K, r1, r2, r3, t); +Z yukarı (kameranın olduğu taraf).
        Zemin homografisi H^-1 = K [r1 r2 t] (ölçek çarpanıyla). K: lensli modelde lens odağı; lens yoksa odak,
        ana nokta görüntü ortası ve kare piksel varsayımıyla r1 . r2 = 0 ve |r1| = |r2| koşullarından (Zhang).
        Bulunamazsa None.
        """
        if getattr(self, "_pose_cache", "yok") != "yok":
            return self._pose_cache
        pose = None
        try:
            if self.lens:
                f, cx, cy = self.lens["f"], self.lens["cx"], self.lens["cy"]
            else:
                w, h = self.image_size
                cx, cy = w / 2.0, h / 2.0
                B = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float) @ self.H_inv
                b1, b2 = B[:, 0], B[:, 1]
                est = []
                den, num = b1[2] * b2[2], -(b1[0] * b2[0] + b1[1] * b2[1])
                if abs(den) > 1e-12 and num / den > 0:
                    est.append(num / den)
                den, num = b2[2] ** 2 - b1[2] ** 2, (b1[0] ** 2 + b1[1] ** 2) - (b2[0] ** 2 + b2[1] ** 2)
                if abs(den) > 1e-12 and num / den > 0:
                    est.append(num / den)
                f = float(np.sqrt(np.mean(est))) if est else None
            if f:
                K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
                A = np.linalg.inv(K) @ self.H_inv
                lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
                r1, r2, t = lam * A[:, 0], lam * A[:, 1], lam * A[:, 2]
                if (r1 * config.FIELD_LENGTH_M / 2 + r2 * config.FIELD_WIDTH_M / 2 + t)[2] < 0:
                    r1, r2, t = -r1, -r2, -t           # saha kameranın önünde olmalı
                r3 = np.cross(r1, r2)
                if -(r3 @ t) < 0:                       # kamera merkezi zeminin üstünde (+Z) olmalı
                    r3 = -r3
                pose = (K, r1, r2, r3, t)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            pose = None
        self._pose_cache = pose
        return pose

    def vertical_px(self, pts_px: np.ndarray, height_m: float) -> np.ndarray | None:
        """
        Pikselin altındaki zemin noktasında dikilen height_m boyundaki nesnenin (ayakta oyuncu) görüntüdeki boyu
        (bu modelin ölçeğinde px). Kamera duruşu bulunamazsa None; geçersiz noktalar NaN.
        """
        pose = self.camera_pose()
        if pose is None:
            return None
        K, r1, r2, r3, t = pose
        F = self.to_field(pts_px)

        def proj(Z):
            p = (np.outer(F[:, 0], r1) + np.outer(F[:, 1], r2) + Z * r3 + t) @ K.T
            u = p[:, :2] / p[:, 2:3]
            u[p[:, 2] <= 0] = np.nan
            return self.distort(u) if self.lens else u

        d = np.linalg.norm(proj(0.0) - proj(height_m), axis=1)
        d[self.beyond_horizon(pts_px)] = np.nan
        return d

    def image_px_per_m(self, pts_px: np.ndarray, delta: float = 3.0) -> np.ndarray:
        """
        Pikselde, görüntüde YATAY 1 m'nin piksel karşılığı (zemin düzleminde; bu modelin ölçeğinde). Uzaktaki bir
        nesnenin (oyuncu, top) görüntüdeki eni bu ölçekle orantılıdır; sahanın görüntüdeki yönünden bağımsız.
        (Eski yöntem "saha uzunluğu yönünde 1 m": yan açıda saha uzunluğu görüntüde yatay olduğu için aynı şey;
        köşeden bakan kamerada o yön görüntüde dik / kısalmış olabilir ve beklenen boy 3-4 kat küçük çıkıyordu.)
        Ufkun ötesi ve geçersiz pikseller NaN.
        """
        P = np.asarray(pts_px, np.float64).reshape(-1, 2)
        a = self.to_field(P - [delta, 0.0])
        b = self.to_field(P + [delta, 0.0])
        mpp = np.linalg.norm(a - b, axis=1) / (2 * delta)
        good = np.isfinite(mpp) & (mpp > 0)
        out = np.full(len(P), np.nan)
        out[good] = 1.0 / mpp[good]
        out[self.beyond_horizon(P)] = np.nan
        return out

    def draw_pitch(self, frame: np.ndarray, color=(0, 0, 255), thickness: int = 2) -> np.ndarray:
        """Saha şablonunu kareye yansıtarak çizer (homografinin görsel kontrolü)."""
        out = frame.copy()
        for pl in pitch_polylines():
            if self.lens:                   # düz çizgi lensli görüntüde eğri: sık noktalarla
                pl = np.concatenate([np.linspace(a, b, 30, endpoint=False) for a, b in zip(pl[:-1], pl[1:])]
                                    + [pl[-1:]])
            pts = self.to_image(pl).round().astype(np.int32)
            cv2.polylines(out, [pts], False, color, thickness, cv2.LINE_AA)
        return out

    def warp_to_topview(self, frame: np.ndarray, px_per_m: int = config.TOPVIEW_PX_PER_M,
                        margin_m: float = 5.0) -> np.ndarray:
        """Kareyi kuşbakışı saha görünümüne dönüştürür (cv2.warpPerspective)."""
        L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
        T = np.array([[px_per_m, 0, margin_m * px_per_m],
                      [0, px_per_m, margin_m * px_per_m],
                      [0, 0, 1]], np.float64)
        size = (int((L + 2 * margin_m) * px_per_m), int((W + 2 * margin_m) * px_per_m))
        if self.lens:                       # lensli: her kuşbakışı pikselin görüntüdeki yeri (remap)
            gx, gy = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
            F = np.stack([gx.ravel() / px_per_m - margin_m, gy.ravel() / px_per_m - margin_m], axis=1)
            P = self.to_image(F).astype(np.float32)
            return cv2.remap(frame, P[:, 0].reshape(gx.shape), P[:, 1].reshape(gx.shape), cv2.INTER_LINEAR)
        return cv2.warpPerspective(frame, T @ self.H, size, flags=cv2.INTER_LINEAR)

    # --- kayıt ----------------------------------------------------------
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "H_image_to_field": self.H.tolist(),
            "image_size": list(self.image_size),
            "reprojection_error_m": self.reprojection_error_m,
            "num_inliers": self.num_inliers,
            "meta": self.meta,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "FieldModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(d["H_image_to_field"], np.float64), tuple(d["image_size"]),
                   d.get("reprojection_error_m", float("nan")), d.get("num_inliers", 0), d.get("meta", {}))


def compute_homography(img_pts: np.ndarray, field_pts: np.ndarray, image_size: tuple[int, int],
                       ransac_thresh_m: float = config.HOMOGRAPHY_RANSAC_THRESH_M) -> FieldModel:
    """
    Piksel -> saha homografisi.

    - Tam 4 nokta: cv2.getPerspectiveTransform (kesin çözüm, fazlalık yok)
    - >4 nokta  : cv2.findHomography + RANSAC (en küçük kareler, hatalı
                  etiketlenmiş noktalar aykırı değer olarak elenir)
    """
    img_pts = np.asarray(img_pts, np.float64)
    field_pts = np.asarray(field_pts, np.float64)
    n = len(img_pts)
    if n < 4:
        raise ValueError("Homografi için en az 4 nokta gerekir")
    if n == 4:
        H = cv2.getPerspectiveTransform(img_pts.astype(np.float32), field_pts.astype(np.float32))
        inliers = np.ones(4, bool)
        method = "getPerspectiveTransform"
    else:
        H, mask = cv2.findHomography(img_pts, field_pts, cv2.RANSAC, ransac_thresh_m)
        if H is None:
            raise RuntimeError("Homografi hesaplanamadı")
        inliers = mask.ravel().astype(bool)
        method = "findHomography+RANSAC"

    model = FieldModel(H, image_size, meta={"method": method, "num_points": n})
    err = np.linalg.norm(model.to_field(img_pts) - field_pts, axis=1)
    model.reprojection_error_m = float(err[inliers].mean())
    model.num_inliers = int(inliers.sum())
    model.meta["outliers"] = [field_pts[i].tolist() for i in np.where(~inliers)[0]]
    return model


def line_alignment_score(frame: np.ndarray, model: FieldModel, tolerance_px: int = 6) -> float:
    """
    Homografi doğrulaması: yansıtılan saha şablonu piksellerinin ne kadarının
    görüntüde tespit edilen beyaz çizgilere `tolerance_px` mesafede düştüğü (0-1).
    Kötü homografi -> şablon çizgileri çimin üstüne düşer -> skor düşük.
    """
    h, w = frame.shape[:2]
    template = np.zeros((h, w), np.uint8)
    for pl in pitch_polylines():
        cv2.polylines(template, [model.to_image(pl).round().astype(np.int32)], False, 255, 1)
    detected = line_mask(frame, model.field_mask(margin_m=2.0))
    near = cv2.dilate(detected, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance_px + 1,) * 2))
    total = int(np.count_nonzero(template))
    return float(np.count_nonzero(template & near)) / total if total else 0.0


def refine_homography_ecc(frame: np.ndarray, model: FieldModel, work_scale: float = 0.25,
                          blur_sigma: float = 3.0) -> tuple[FieldModel, dict]:
    """
    Homografiyi görüntüdeki gerçek saha çizgilerine hizalayarak iyileştirir.

    Referans noktaları (keypoint) videonun başka bir anında işaretlenmişse
    veya kamera biraz kaymışsa şablon çizgileri gerçek çizgilerden sapar.
    Çözüm (ECC görüntü hizalaması, Evangelidis & Psarakis 2008):
      şablon  T : mevcut homografiyle kareye çizilen saha çizgileri (bulanık)
      hedef   I : karede top-hat ile bulunan gerçek beyaz çizgiler (bulanık)
      cv2.findTransformECC, I(W·x) ≈ T(x) olacak W'yi (3x3) korelasyonu
      en büyükleyerek bulur; önce afin (kaba), sonra homografi (ince).
    Bulanıklaştırma, ince çizgiler arasında gradyan "çekim alanı" oluşturur.

    Yeni saha->görüntü dönüşümü: H_inv' = W · H_inv  (W tam çözünürlüğe ölçeklenir).
    Sonuç çizgi örtüşmesi iyileşmezse orijinal model döndürülür.
    """
    s = work_scale
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    ms = model.scaled(s)

    def blurred(mask: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), blur_sigma)

    tmpl = np.zeros((h, w), np.uint8)
    for pl in pitch_polylines():
        cv2.polylines(tmpl, [ms.to_image(pl).round().astype(np.int32)], False, 255, 2)
    field_roi = cv2.resize(model.field_mask(margin_m=3.0), (w, h), interpolation=cv2.INTER_NEAREST)
    target = line_mask(small, field_roi)
    T, I = blurred(tmpl), blurred(target)

    before = line_alignment_score(frame, model)
    info = {"before": before, "after": before, "applied": False}
    W = np.eye(3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        A = np.eye(2, 3, dtype=np.float32)
        _, A = cv2.findTransformECC(T, I, A, cv2.MOTION_AFFINE, crit, None, 5)
        W[:2] = A
        _, W = cv2.findTransformECC(T, I, W, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
    except cv2.error:
        return model, info

    S = np.diag([s, s, 1.0])
    W_full = np.linalg.inv(S) @ W.astype(np.float64) @ S
    H_inv_new = W_full @ model.H_inv
    refined = FieldModel(np.linalg.inv(H_inv_new), model.image_size, model.reprojection_error_m,
                         model.num_inliers, dict(model.meta))
    after = line_alignment_score(frame, refined)
    info["after"] = after
    if after <= before:
        return model, info
    info["applied"] = True
    shift = np.linalg.norm(refined.to_field(model.to_image(np.array([[52.5, 34.0]]))) - [[52.5, 34.0]])
    info["center_shift_m"] = float(shift)
    refined.meta["ecc_refinement"] = info
    return refined, info


# ---------------------------------------------------------------------------
# Elle nokta seçimi (keypoint dosyası olmayan yeni videolar için)
# ---------------------------------------------------------------------------


def select_points_interactively(frame: np.ndarray, field_pts: Sequence[tuple[float, float]],
                                display_scale: float = 0.3) -> np.ndarray:
    """
    Verilen her saha noktası için kullanıcının karede tıklamasını ister.
    Sol tık: nokta seç, sağ tık / 'u': geri al, Enter: bitir, Esc: iptal.
    Dönüş: tam çözünürlük piksel koordinatları (Nx2).
    """
    disp = cv2.resize(frame, None, fx=display_scale, fy=display_scale)
    clicked: list[tuple[float, float]] = []
    win = "Saha noktasi secimi"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < len(field_pts):
            clicked.append((x / display_scale, y / display_scale))
        elif event == cv2.EVENT_RBUTTONDOWN and clicked:
            clicked.pop()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = disp.copy()
        for (px, py), fp in zip(clicked, field_pts):
            p = (int(px * display_scale), int(py * display_scale))
            cv2.circle(img, p, 4, (0, 0, 255), -1)
            cv2.putText(img, f"{fp}", (p[0] + 5, p[1] - 5), 0, 0.4, (0, 255, 255), 1)
        msg = (f"Tikla: saha noktasi {field_pts[len(clicked)]}" if len(clicked) < len(field_pts)
               else "Tamam - Enter'a bas")
        cv2.putText(img, msg, (10, 25), 0, 0.7, (255, 255, 255), 2)
        cv2.imshow(win, img)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(win)
            raise KeyboardInterrupt("Nokta seçimi iptal edildi")
        if key == ord("u") and clicked:
            clicked.pop()
        if key in (13, 10) and len(clicked) == len(field_pts):
            break
    cv2.destroyWindow(win)
    return np.array(clicked, np.float64)


# Elle seçim için varsayılan referans noktaları: ceza sahası köşeleri ve orta
# çizgi uçları — bu kamerada hepsi görünür ve kolay ayırt edilir.
DEFAULT_MANUAL_FIELD_POINTS = [
    (0.0, 68.0), (105.0, 68.0), (52.5, 68.0), (52.5, 0.0),
    (16.5, 54.16), (88.5, 54.16), (16.5, 13.84), (88.5, 13.84),
]


# ---------------------------------------------------------------------------
# Kalibrasyon + debug çıktıları
# ---------------------------------------------------------------------------


def calibrate(video: Path, frame_idx: int = 0, manual: bool = False,
              out_dir: Optional[Path] = None) -> FieldModel:
    """
    Videonun bir karesinden homografiyi hesaplar, kameranın kalibrasyon
    dosyasına kaydeder ve görsel doğrulama için debug görüntüleri üretir.
    Hareketli kamerada (drone) kare sabitlenmiş referans koordinatındadır.
    """
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    cam = src.camera
    out_dir = Path(out_dir or config.OUTPUT_DIR / "debug" / f"field_{cam.name}")
    frame = src.read(frame_idx, scale=1.0)
    h, w = frame.shape[:2]

    if manual:
        field_pts = np.array(DEFAULT_MANUAL_FIELD_POINTS, np.float64)
        img_pts = select_points_interactively(frame, DEFAULT_MANUAL_FIELD_POINTS)
    else:
        field_pts, img_pts = load_keypoints(cam.keypoints_file)

    model = compute_homography(img_pts, field_pts, (w, h))
    model.meta.update(video=Path(video).name, frame=frame_idx, camera=cam.name)
    model, ecc = refine_homography_ecc(frame, model)
    model.meta["line_alignment"] = ecc["after"] if ecc["applied"] else ecc["before"]
    model.meta["line_alignment_before_ecc"] = ecc["before"]
    model.save(src.homography_file)

    # --- Debug görselleri (panoramik kare çok geniş: sadece saha şeridini kırp) ---
    out_dir = Path(out_dir)
    poly = model.field_polygon_image()
    y0 = max(0, int(poly[:, 1].min()) - 60)
    y1 = min(h, int(poly[:, 1].max()) + 60)

    gm = grass_mask(frame)
    roi = model.field_mask(margin_m=2.0)          # Hough'u saha bölgesiyle sınırla
    lm = line_mask(frame, roi)
    lines = detect_field_lines(frame, roi)

    hough_img = frame.copy()
    for x1, yy1, x2, yy2 in lines:
        cv2.line(hough_img, (x1, yy1), (x2, yy2), (0, 0, 255), 3)

    overlay = model.draw_pitch(frame, (0, 0, 255), 3)
    for fp, ip in zip(field_pts, img_pts):
        cv2.circle(overlay, tuple(int(v) for v in ip), 7, (0, 255, 255), -1)

    topview = model.warp_to_topview(frame)
    tv_lines = render_topview_template()
    topview_check = cv2.addWeighted(topview, 1.0, np.where(tv_lines == 255, 255, 0).astype(np.uint8), 0.6, 0)

    # Çok büyük görüntüleri (4K drone) debug için küçült
    ds = min(1.0, 3000 / w)

    def small(img):
        return cv2.resize(img, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA) if ds < 1 else img

    save_frame(small(cv2.cvtColor(gm, cv2.COLOR_GRAY2BGR)[y0:y1]), out_dir / "1_grass_mask.jpg")
    save_frame(small(cv2.cvtColor(lm, cv2.COLOR_GRAY2BGR)[y0:y1]), out_dir / "2_line_mask.jpg")
    save_frame(small(hough_img[y0:y1]), out_dir / "3_hough_lines.jpg")
    save_frame(small(overlay[y0:y1]), out_dir / "4_pitch_overlay.jpg")
    save_frame(topview_check, out_dir / "5_topview.jpg")
    save_frame(tv_lines, out_dir / "pitch_template.png")
    model.meta["num_hough_lines"] = int(len(lines))
    return model


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Saha kalibrasyonu (homografi)")
    ap.add_argument("--video", type=Path, default=config.DEFAULT_VIDEO)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--manual", action="store_true", help="Noktaları fare ile seç")
    args = ap.parse_args()

    m = calibrate(args.video, args.frame, args.manual)
    print(f"Yöntem              : {m.meta['method']}")
    print(f"İç nokta            : {m.num_inliers}/{m.meta['num_points']}")
    print(f"Yeniden izdüşüm hata: {m.reprojection_error_m:.2f} m (iç noktalar ortalaması)")
    print(f"Aykırı noktalar     : {m.meta['outliers']}")
    print(f"Çizgi örtüşme skoru : {m.meta['line_alignment_before_ecc']:.1%} -> ECC iyileştirme sonrası {m.meta['line_alignment']:.1%}")
    print(f"Hough çizgi sayısı  : {m.meta['num_hough_lines']}")
    print(f"Kamera              : {m.meta['camera']}")


if __name__ == "__main__":
    _cli()
