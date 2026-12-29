"""
Video kaynağı: kamera profili + ölçekleme + (gerekirse) görüntü sabitleme.

Tüm analiz modülleri kareleri bu sınıf üzerinden okur; böylece sabit kamera
(wide) ile havada süzülen drone aynı şekilde işlenir.

Görüntü sabitleme (video stabilization)
---------------------------------------
Drone havada 40 px'e kadar kayar ve ~1° döner. Arka plan çıkarma ve tek
seferlik homografi sabit kamera varsayar, bu yüzden her kare bir REFERANS
kareye (klibin ilk karesi) hizalanır:

  1. Referans ve güncel karede ORB öznitelik noktaları + tanımlayıcılar
  2. Hamming mesafesiyle eşleştirme (çapraz kontrol)
  3. RANSAC ile benzerlik dönüşümü (öteleme + dönme + ölçek):
     cv2.estimateAffinePartial2D — hareketli oyuncular aykırı değer olarak elenir
  4. Kare, cv2.warpAffine ile referans koordinatına çevrilir

Sonuç olarak sabitlenmiş kareler "sabit kamera" gibi davranır ve bütün
koordinatlar (tespitler, homografi) referans karenin piksel sisteminde olur.
Dönüşümler video başına bir kez hesaplanıp önbelleğe alınır.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

import config
from cameras import CameraProfile, camera_for_video
from src.preprocessing.frame_utils import VideoInfo, get_video_info, iter_frames

STAB_SCALE = 0.5          # Öznitelik çıkarımı için küçültme (hız)
STAB_MIN_INLIERS = 80     # Bundan azsa eşleşme güvenilmez -> önceki dönüşüm kullanılır


def _stab_cache_path(video: Path) -> Path:
    return config.CALIBRATION_DIR / f"stab_{Path(video).stem}.npy"


def compute_stabilization(video: Path, progress: bool = True) -> np.ndarray:
    """
    Her kare için 2x3 afin matris (N, 2, 3): TAM ÇÖZÜNÜRLÜK kare koordinatı ->
    referans (ilk kare) koordinatı.
    """
    orb = cv2.ORB_create(nfeatures=4000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    n = get_video_info(video).frame_count
    out = np.zeros((n, 2, 3), np.float32)
    out[:, 0, 0] = out[:, 1, 1] = 1.0
    ref_kp = ref_des = None
    last = np.array([[1, 0, 0], [0, 1, 0]], np.float32)

    for idx, frame in iter_frames(video, scale=STAB_SCALE):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(gray, None)
        if ref_des is None:
            ref_kp, ref_des = kp, des
            out[idx] = last
            continue
        M = None
        if des is not None and len(kp) > STAB_MIN_INLIERS:
            matches = bf.match(des, ref_des)
            src = np.float32([kp[m.queryIdx].pt for m in matches])
            dst = np.float32([ref_kp[m.trainIdx].pt for m in matches])
            M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is None or inl is None or inl.sum() < STAB_MIN_INLIERS:
                M = None
        if M is not None:
            M = M.astype(np.float32)
            M[:, 2] /= STAB_SCALE           # öteleme küçük ölçekten tam çözünürlüğe
            last = M
        out[idx] = last
        if progress and idx % 300 == 0:
            print(f"  sabitleme: kare {idx}/{n}", flush=True)
    return out


def load_or_compute_stabilization(video: Path) -> np.ndarray:
    path = _stab_cache_path(video)
    if path.exists():
        return np.load(path)
    T = compute_stabilization(video)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, T)
    return T


def apply_affine(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return pts @ T[:, :2].T.astype(np.float64) + T[:, 2].astype(np.float64)


class VideoSource:
    """
    Kameraya göre ayarlanmış kare kaynağı.

        src = VideoSource(video)
        for idx, frame in src.frames():      # ölçeklenmiş + sabitlenmiş kareler
            ...
        src.scale, src.camera, src.field_model(), src.to_reference(idx, pts)
    """

    def __init__(self, video, camera: Optional[CameraProfile] = None):
        self.video = Path(video)
        self.camera = camera or camera_for_video(self.video)
        # Bu sahanın ölçüleri: videonun kalibrasyon dosyasında (elle kalibrasyon) varsa o, yoksa kamera
        # profili, yoksa standart 105x68
        config.apply_pitch(self.camera, self._calibration_pitch())
        self.info: VideoInfo = get_video_info(self.video)
        self.scale = self.camera.processing_scale or self._auto_scale()
        self.transforms = load_or_compute_stabilization(self.video) if self.camera.stabilize else None

    @property
    def fps(self) -> float:
        """Gerçek çekim hızı (kare/sn). Zaman ve hız hesapları için bunu kullanın."""
        return self.camera.true_fps or self.info.fps

    # --- kareler ---------------------------------------------------------
    def frames(self, start_frame: int = 0, end_frame: Optional[int] = None,
               step: int = 1, scale: Optional[float] = None, seek: bool = True) -> Iterator[tuple[int, np.ndarray]]:
        s = self.scale if scale is None else scale
        for idx, frame in iter_frames(self.video, step=step, scale=s,
                                      start_frame=start_frame, end_frame=end_frame, seek=seek):
            yield idx, self._stabilize(idx, frame, s)

    def read(self, idx: int, scale: Optional[float] = None) -> np.ndarray:
        return next(self.frames(idx, idx + 1, scale=scale))[1]

    def _stabilize(self, idx: int, frame: np.ndarray, s: float) -> np.ndarray:
        if self.transforms is None:
            return frame
        T = self.transforms[idx].copy()
        T[:, 2] *= s     # tam çözünürlük ötelemesi -> ölçeklenmiş kare
        h, w = frame.shape[:2]
        return cv2.warpAffine(frame, T, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # --- koordinatlar ----------------------------------------------------
    def to_reference(self, idx: int, pts: np.ndarray) -> np.ndarray:
        """Orijinal kare pikselleri (tam çöz.) -> sabitlenmiş referans pikselleri."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        return pts if self.transforms is None else apply_affine(self.transforms[idx], pts)

    # --- kalibrasyon -----------------------------------------------------
    @property
    def homography_file(self) -> Path:
        """
        Sabit kamerada kamera başına tek kalibrasyon. Sabitlenen kamerada (drone)
        her klibin referansı kendi ilk karesi olduğundan (drone arada kaymış
        olabilir) kalibrasyon klip başınadır.
        """
        if self.camera.stabilize or self.camera.get("PER_VIDEO_CALIBRATION"):
            own = config.CALIBRATION_DIR / f"homography_{self.camera.name}_{self.video.stem}.json"
            if not own.exists() and self.camera.get("PER_VIDEO_CALIBRATION"):
                # Aynı kameranın kısa klipleri (ör. halisaha_kamera1_gol03.mp4): adı kalibre edilmiş bir videonun
                # adıyla başlıyorsa onun kalibrasyonu kullanılır (kamera ve saha aynı; her klip ayrı kalibre edilmez)
                pre = f"homography_{self.camera.name}_"
                bases = sorted(config.CALIBRATION_DIR.glob(pre + "*.json"), key=lambda q: -len(q.stem))
                for q in bases:
                    if self.video.stem.startswith(q.stem[len(pre):] + "_"):
                        return q
            return own
        return self.camera.homography_file

    def _auto_scale(self) -> float:
        """
        İşleme ölçeği videoya göre: top (en küçük nesne) küçültülmüş karede ortanca ~2.5 px kalsın, ama kare
        genişliği 960 px'in altına inmesin (büyük oyuncular / hız); [0.25, 1] aralığında, 0.05'e yuvarlı.
        SoccerTrack yan açıda (ortanca top 4.5 px) 0.55 verir (elle seçilmiş 0.5'e yakın); 1080p halı sahada 0.5.
        Kalibrasyon henüz yoksa yalnız genişlik kuralı.
        """
        w = self.info.width
        s = 960.0 / w
        if self.homography_file.exists():
            from src.preprocessing.field_detection import FieldModel
            fm = FieldModel.load(self.homography_file)
            L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
            # görüntüde sahanın içine düşen piksellerde topun beklenen çapı (görüntü-yatay ölçek: sahanın
            # görüntüdeki yönünden bağımsız; saha noktalarını görüntüye çevirmek lensli kamerada kameranın
            # arkasına düşen köşelerde katlanıyordu)
            iw, ih = fm.image_size
            gx, gy = np.meshgrid(np.linspace(0, iw - 1, 40), np.linspace(0, ih - 1, 24))
            P = np.stack([gx.ravel(), gy.ravel()], axis=1)
            f = fm.to_field(P)
            inside = (f[:, 0] >= 0) & (f[:, 0] <= L) & (f[:, 1] >= 0) & (f[:, 1] <= W)
            d = fm.image_px_per_m(P[inside]) * 0.22
            d = d[np.isfinite(d) & (d > 0)]
            if len(d):
                s = max(s, 2.5 / float(np.median(d)))
        return float(np.clip(round(s * 20) / 20, 0.25, 1.0))

    def _calibration_pitch(self) -> dict | None:
        """Kalibrasyon dosyasına yazılmış saha ölçüleri (elle kalibre edilen yeni sahalar)."""
        import json
        try:
            return json.loads(self.homography_file.read_text(encoding="utf-8")).get("meta", {}).get("pitch")
        except (OSError, ValueError):
            return None

    def field_model(self):
        from src.preprocessing.field_detection import FieldModel, calibrate
        if not self.homography_file.exists():
            if self.camera.get("PER_VIDEO_CALIBRATION") and not self.camera.keypoints_file.exists():
                raise FileNotFoundError(
                    f"{self.video.name} için saha kalibrasyonu yok. Önce elle kalibre et: "
                    f"python -m src.preprocessing.manual_calibration --video {self.video} --uzunluk <m> --genislik <m>")
            calibrate(self.video)      # referans noktaları + ECC ile otomatik
        return FieldModel.load(self.homography_file)

    def background(self):
        from src.preprocessing.background import load_or_compute_background
        return load_or_compute_background(self)

    def background_noise(self):
        """Piksel başına olağan arka plan farkı (yalnız *_NOISE_K ayarlı kameralarda kullanılır)."""
        from src.preprocessing.background import load_or_compute_noise
        return load_or_compute_noise(self)
