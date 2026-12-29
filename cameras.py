"""
Kamera profilleri.

Aynı maç iki farklı kamerayla çekilmiştir (SoccerTrack):
  wide  : saha kenarındaki sabit panoramik kamera  (F_*.mp4, 6500x1000, 25 fps)
  drone : sahanın üstünde süzülen drone, kuşbakışı (D_*.mp4, 3840x2160, 29.97 fps)

Genel ayarlar (saha ölçüleri, eşikler) config.py'dedir. Kameraya özgü olanlar
(kalibrasyon dosyaları, işleme ölçeği, top boyutu, sabitleme ihtiyacı) burada
tutulur. Hangi kameranın kullanılacağı video dosya adından anlaşılır.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

import config


@dataclass(frozen=True)
class CameraProfile:
    name: str
    title: str
    file_regex: str                 # Video/anotasyon adındaki ön ek, ör. F_20200220_1
    archive_subdir: str             # archive/ altındaki klasör
    keypoints_file: Path            # Saha noktası (m) -> piksel eşleşmeleri
    processing_scale: Optional[float]   # None: videoya göre otomatik
    stabilize: bool                 # Kamera hareket ediyorsa kareleri referansa hizala
    overrides: dict = field(default_factory=dict)   # config.py değerlerini bu kamera için değiştir
    true_fps: Optional[float] = None   # Dosyadaki fps yanlışsa gerçek çekim hızı

    @property
    def homography_file(self) -> Path:
        return config.CALIBRATION_DIR / f"homography_{self.name}.json"

    @property
    def annotation_dir(self) -> Path:
        return config.ROOT_DIR / "archive" / self.archive_subdir / "annotations"

    def get(self, key: str):
        """Kameraya özgü değer varsa onu, yoksa config.py'deki genel değeri döndürür."""
        return self.overrides.get(key, getattr(config, key))


WIDE = CameraProfile(
    name="wide",
    title="Yan açı (panoramik)",
    file_regex=r"F_\d{8}_\d",
    archive_subdir="wide_view",
    keypoints_file=config.CALIBRATION_DIR / "wide_view_keypoints.json",
    processing_scale=0.5,
    stabilize=False,
    overrides={
        # Yan açıda derinlik yönünde konum çok titrer (uzak kenarda 1 px ~ 1 m).
        # GT'ye göre pencere taraması (mesafe hatası / hız MAE): 1 sn %45 / 5.1 km/s,
        # 2 sn %16 / 3.3, 3 sn %8 / 2.8, 4 sn %3.8 / 2.6, 5 sn %4.5 / 2.5 -> 4 sn.
        "SPEED_SMOOTH_SEC": 4.0,
        "BALL_CACHE_CANDIDATES": 40,           # uzak kenarda gerçek top puan sırasında ortanca 6., %25i 14+ (dev)
        "BALL_MAX_CANDIDATES": 40,             # dev: 12 -> 40 görünür %54.2 -> %56.0, yanlış konum %57.5 -> %56.0
        # Aday puanı ağırlıkları yan dev adaylarından lojistik regresyonla öğrenildi (klip yarısıyla öğren, öbür
        # yarıda ölç; aday havuzu her değişince yeniden öğrenilir): gerçek top 1. sırada %50 -> %67. Eşik bu
        # ağırlıklarla tarandı: .74 .668, .76 .673, .78 .673 (örtülü .320, yanlış .464), .80 .617 (dedektör v3).
        "BALL_SCORE_WEIGHTS": {"isolation": 0.601, "roundness": 0.12, "contrast": 0.018,
                               "size_fit": 0.118, "circle": 0.062, "on_field": 0.081},
        "BALL_DP_SCORE_BIAS": 0.78,
        # Ekranda sadece GÖRÜLEN top: yan açıda tahmin / "oyuncuda" konumları gerçek topa medyan
        # 186 / 204 px uzak (drone'da 27 / 14 px) -> yanıltıcı, gösterilmez. Olay kararında ise
        # kalırlar: çıkarınca takip "kopuk" görünüp sahte olaylar arttı (2 dk: 3 -> 6, gol kayboldu).
        "DISPLAY_BALL_STATUSES": ("detected",),
        # Oyuncu x konum hatası (GT, %84'lük dilim): 1.29 m (medyan 0.37); y'de 3.6 m
        "VAR_PLAYER_SIGMA_M": 1.3,
        # VAR çizgi kararı: GT'ye göre top doğru verilse bile %35 doğru (top çizgi yakınında çoğu
        # zaman havada/elde, yükseklik bilinmiyor) -> ölçüm gösterilir, kesin karar verilmez
        "VAR_LINE_DECISIVE": False,
        # Olaylar ve topun saha konumu aynı anı çeken drone'dan (varsa): tek yan kamerada top
        # takibi ~%66, drone'da ~%95 ve olay kararları kusursuz (src/tracking/multicam.py)
        "MULTICAM_USE_PARTNER": True,
        # Drone eşi YOKSA yan açının kendi pas / şut tespiti güvenilir değil (ölçüldü, dev: pas doğruluğu
        # %10-12; top takibi karelerin %29'unda 8 m'den fazla yanlış) -> demoda uyarı gösterilir
        "POSSESSION_STANDALONE_OK": False,
    },
)

DRONE = CameraProfile(
    name="drone",
    title="Üst açı (drone)",
    file_regex=r"D_\d{8}_\d",
    archive_subdir="top_view",
    keypoints_file=config.CALIBRATION_DIR / "top_view_keypoints.json",
    processing_scale=0.5,
    stabilize=True,     # Drone havada 40 px'e kadar kayıyor, ~1° dönüyor (ölçüldü)
    # Dosya 29.97 fps diyor ama GT oyuncu dizilişleri karşılaştırıldığında drone'un
    # n. karesi yan açının n. karesiyle aynı an (maç boyunca 1-3 m fark): gerçek hız 25 fps.
    # Video %20 hızlı oynuyor; hız (m/s) hesapları bu değerle yapılmalı.
    true_fps=25.0,
    overrides={
        # Tepeden bakış: yukarıda gökyüzü/havadaki top şeridi yok
        "BALL_SEARCH_ABOVE_PX": 0,
        # Top tam çözünürlükte ~6-10 px (anotasyonlara göre ayarlanacak)
        "BALL_TOPHAT_KERNEL_FULLRES": 31,
        "BALL_SEARCH_MARGIN_M": 4.0,
        # Tepeden bakınca beyaz formalı oyuncu kendi başına küçük bir leke olur, bu yüzden
        # leke oranı ayırt etmez (gerçek topların %5'ini de eler) -> kapalı.
        "BALL_MAX_BLOB_RATIO": 1e9,
        # Bunun yerine boyut ayırt eder: gerçek top 8-12 px, sahte adaylar ~20 px (ölçüldü).
        # Üst sınır = 1.1 * 2 * beklenen(~6 px) + 4 ≈ 17 px
        "BALL_SIZE_TOLERANCE": (0.35, 1.1),
        # Tepeden bakışta perspektif yok -> hız sınırı metrede güvenilir.
        # Ölçüldü: oyuncu arkasındaki top tahmini %39 -> %50, yanlış konum %31 -> %27
        "BALL_DP_METRIC_GATING": True,
        "BALL_DP_SCORE_BIAS": 0.76,             # dev (dedektör v4, elle ayarlı ağırlık): .66 .869, .72 .883, .76 .884 (örtülü .506, yanlış .184), .78 .884 (yanlış .141 ama en kötü klip .56 -> .47), .80 .877
        # Tepeden bakış: oyuncu ~1.4 m'lik yuvarlak leke, konumu lekenin merkezi
        "PLAYER_HEIGHT_M": 1.4,
        "PLAYER_WIDTH_M": 1.4,
        "PLAYER_ANCHOR": "center",
        "PLAYER_MIN_HEIGHT_FRAC": 0.3,
        "PLAYER_TORSO_REGION": (0.0, 1.0),
        # Sabitleme 1-2 px kaydığında orta çizgi "oyuncu" sanılıyordu. Ölçüldü:
        # kesinlik %75 -> %89. (Yan açıda uzak oyuncuların pikselleri de silindiği
        # için duyarlılığı %82 -> %75 düşürüyor, orada kapalı.)
        "PLAYER_MASK_STATIC_LINES": True,
        "PLAYER_SPLIT_ENCOUNTERS": True,       # tepeden oyuncular ayrık: kesme + yeniden bağlama dev MOTA .790 -> .806
        "TEAM_KMEANS_K": 3,                     # drone dev takım doğruluğu: K=4 %86, K=3 %89 (L ağırlığı 0.5)
        "TEAM_L_WEIGHT": 0.5,
        # Tepeden bakışta top oyuncunun ayağındayken kutusunun içinde görünür; eleme
        # doğru topu da siler. Ölçüldü: görünür isabet %95 -> %93, örtülü %50 -> %22.
        # Beyaz formaları burada boyut filtresi zaten ayırıyor -> kapalı.
        "BALL_SUPPRESS_ON_PLAYERS": False,
        # Penaltı noktası (beyaz, yuvarlak, top boyutunda) sabitleme titremesiyle "hareketli"
        # görünüyor; top kadrajdan çıkınca iz oraya atlıyordu. Görünür %94,8 -> %95,5.
        "BALL_DROP_ON_MARKINGS": True,
        # Tepeden bakışta konum temiz: 0.5 sn %0.9 / 1.4 km/s, 1 sn %1.3 / 1.1 km/s,
        # 2 sn %2.2 / 1.0 km/s (fazlası dönüşleri kırpıp mesafeyi azaltıyor) -> 1 sn.
        "SPEED_SMOOTH_SEC": 1.0,
        # Olaylar sadece GÖRÜLEN top karelerinden: tahmin (Kalman boşluk doldurma) karelerini
        # çıkarınca 2 dk klipte 5 olay/3 doğru -> 4 olay/4 doğru; gol klibi 1/1 korunur.
        # (Yan açıda aynı ayar golü kaybettirdi: orada tahminler kalıyor.)
        "EVENT_TRACK_STATUSES": ("detected",),
        # Oyuncu x konum hatası (GT, %84'lük dilim): 0.26 m (medyan 0.14)
        "VAR_PLAYER_SIGMA_M": 0.26,
        "MULTICAM_REFERENCE": True,
        "EVENT_USE_AIRBORNE": False,
    },
)

# GENEL: SoccerTrack dışındaki HER video (halı saha, kulüp maçı, telefonla tribünden çekim ...). Sabit kamera
# varsayılır; video ilk açıldığında elle kalibre edilir (main.py / demo.py kalibrasyon aracını kendisi açar) ve saha
# ölçüsü + lens kalibrasyon dosyasından okunur. Videoya göre kendiliğinden ayarlananlar: işleme ölçeği (topun
# beklenen boyutundan), oyuncu / top boyutu (kalibrasyondan), takım renkleri (kümeleme), diziliş için oyuncu sayısı.
# Top puanı ağırlıkları ve DP eşiği bilerek GENEL (elle ayarlı) değerler: bir kameradan öğrenilmiş ağırlık başka
# kamerada aday listesini bozabiliyor (yan açıdan öğrenilen ağırlık drone'u .862 -> .842 düşürmüştü).
GENEL = CameraProfile(
    name="genel",
    title="Sabit kamera (yeni video)",
    file_regex=r"(?!x)x",                 # hiçbir adla eşleşmez: tanınmayan videoların varsayılanı
    archive_subdir="genel",
    keypoints_file=config.CALIBRATION_DIR / "genel_keypoints.json",       # yok: elle kalibrasyon
    processing_scale=None,                # None: videoya göre (VideoSource._auto_scale)
    stabilize=False,
    overrides={**{k: v for k, v in WIDE.overrides.items()
                  if k not in ("MULTICAM_USE_PARTNER", "BALL_SCORE_WEIGHTS", "BALL_DP_SCORE_BIAS",
                               "POSSESSION_STANDALONE_OK", "SPEED_SMOOTH_SEC")},
               "PER_VIDEO_CALIBRATION": True,
               "IMAGE_SCALE_MODE": "goruntu_yatay",   # köşeden / balıkgözüyle bakan kameralar
               "BALL_VALIDATED": False,               # etiketle ölçülene kadar topa bağlı sonuçlar gösterilmez
               "TEAM_L_WEIGHT": "auto",               # yelekli takım / karışık renkli takım: önce renk tonu
               "TEAM_COLOR_FEATURE": "renkli_yari",   # uzakta silikleşen yelek: gövdenin en renkli yarısı
               "BALL_NOISE_K": 3.0,
               "BALL_NET_STATIC_WINDOW_FRAMES": 1500, # ±60 sn: ağda bütün maç duran yedek top gol sayılmasın
               "BALL_NET_STATIC_MIN_PRESENCE": 0.3,   #   (kamera 2'de yedek top karelerin %46'sında; gol topu en çok ~%12)
               "BALL_SEARCH_ABOVE_PX": 0,
               "BALL_HOTSPOT_MAX_FRAC": 0.3,          # kalıcı gürültü hücreleri (kale köşesi / ağ / parlama)
               "BALL_DROP_FAR_OUTSIDE": True,         # halı saha: sahanın 1.5 m ötesi duvar (ağın içi hariç)
               "BALL_TRACK_OUTSIDE_MARGIN_M": 1.5,
               "BALL_DROP_GOAL_MOUTH_M": (0.5, 1.5),  # kale çerçevesi / ağ / arkadaki tel örgü
               "BALL_NEAR_MIN_SIZE": (15.0, 0.6),     # yakında top büyük: küçük çim dokusu lekeleri top değil
               "BALL_MOTION_WEIGHT": 0.35,
               "BALL_DP_SCORE_BIAS": 0.56,            # yörünge desteğiyle puanlar yeniden ölçeklendi: desteksiz sabit
                                                      #   kirlilik ~0.52 (altında), bir kez doğrulanan top ~0.64 (üstünde)
               "BALL_OFFFIELD_M": 0.3,                # takip sahanın 0.3 m dışında 1 sn'den uzun kalamaz (tel örgü
               "BALL_AIR_MAX_SEC": 1.0,               #   arkasındaki insanlar, duvar dibi; halı saha duvarlı)             # yörünge doğrulaması (art arda 3 karede sabit hızlı düz çizgi)             # "havadaki top" şeridi yok: kapalı salonda orası çatı / lamba                   # titreyen doku (ağ örgüsü, iskelet, çim parıltısı) hareket sayılmasın
               "BALL_DETECTOR": "yolo",               # top adayları halı sahaya ince ayarlı YOLO'dan (models/top_v1.pt);
                                                      #   ultralytics / ağırlık / NVIDIA GPU yoksa klasik adaylara düşer
               "PLAYER_DETECTOR": "yolo",             # halı saha: arka plan çıkarma uzak kaleyi / duvar dibini oyuncu
                                                      #   sanıyor, uzaktaki oyuncuları tek kutuda birleştiriyordu
                                                      #   (veri3: karede 21 kutu, ~12 oyuncu) -> hazır YOLO "insan"
               "BALL_HOUGH_TOP_K": 300,              # gürültülü kayıtta karede ~1850 leke: Hough yalnız en iyi 300e
               "MULTICAM_USE_PARTNER": False,
               "SPEED_SMOOTH_SEC": 2.0,           # yan açı (4 sn, uzak kenar çok gürültülü) ile drone (1 sn) arası
               "FORMATION_N_OUTFIELD": None},     # 5-11 kişilik takımlar: oyuncu sayısı görüntüden
)

CAMERAS = {c.name: c for c in (WIDE, DRONE, GENEL)}


def camera_for_video(video) -> CameraProfile:
    stem = Path(video).stem
    for cam in CAMERAS.values():
        if re.search(cam.file_regex, stem):
            return cam
    return GENEL  # bilinmeyen videolar: kendi kalibrasyonunu kullanan genel sabit kamera
