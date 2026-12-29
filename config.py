"""
FutbolAI global ayarları.

Renk aralıkları, eşik değerleri ve saha boyutları burada tutulur; modüller
sabit değer yazmak yerine bu dosyadan okur. Değerler SoccerTrack wide_view
videolarına (6500x1000, 25 fps, sabit panoramik kamera) göre başlangıç
tahminleridir ve ilgili adımlarda test videosuna göre ayarlanacaktır.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Yollar
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_VIDEO_DIR = DATA_DIR / "raw_videos"
CALIBRATION_DIR = DATA_DIR / "calibration"
OUTPUT_DIR = DATA_DIR / "output"

# Aynı maçın aynı 2 dakikası, iki kamera açısından (bkz. cameras.py)
DEFAULT_VIDEO = RAW_VIDEO_DIR / "test_2min_F_20200220_1_0000_0120.mp4"          # yan açı
DEFAULT_VIDEO_DRONE = RAW_VIDEO_DIR / "test_2min_D_20220220_1_0000_0120.mp4"    # drone
TEST_VIDEOS = {"wide": DEFAULT_VIDEO, "drone": DEFAULT_VIDEO_DRONE}
# Gol içeren ikinci test klibi (Adım 8). Drone kare n = yan açı kare n olduğundan klipler
# farklı dosya saniyelerinden kesildi; ikisi de gerçek zamanda ~22:00-24:00 aralığını kapsar.
GOAL_VIDEOS = {"wide": RAW_VIDEO_DIR / "test_goal_F_20220220_1_1320_1440.mp4",
               "drone": RAW_VIDEO_DIR / "test_goal_D_20220220_1_1110_1230.mp4"}

# ---------------------------------------------------------------------------
# Video işleme
# ---------------------------------------------------------------------------
# Kareler işlenmeden önce küçültülür; oran kameraya göre cameras.py'de
# (processing_scale). Top çok küçük olduğundan fazla küçültmemek gerekir.
FRAME_STEP = 1  # Her N karede bir işle (hızlı deneme için >1 yapılabilir)

# ---------------------------------------------------------------------------
# Saha boyutları (metre) — FIFA standart saha, SoccerTrack sahası 105x68
# ---------------------------------------------------------------------------
FIELD_LENGTH_M = 105.0
FIELD_WIDTH_M = 68.0
GOAL_WIDTH_M = 7.32
PENALTY_AREA_DEPTH_M = 16.5
PENALTY_AREA_WIDTH_M = 40.32
GOAL_AREA_DEPTH_M = 5.5
GOAL_AREA_WIDTH_M = 18.32
CENTER_CIRCLE_R_M = 9.15
PENALTY_SPOT_M = 11.0

# Saha ölçüleri kameraya / sahaya göre değişebilir (ör. halı saha ~40x25 m): kamera profili bu anahtarları
# verirse video açılırken (VideoSource) apply_pitch() ile o sahanın ölçüleri devreye girer; vermezse
# yukarıdaki standart değerler. Kod ölçüleri çağrı anında config'ten okur.
PITCH_KEYS = ("FIELD_LENGTH_M", "FIELD_WIDTH_M", "GOAL_WIDTH_M", "PENALTY_AREA_DEPTH_M", "PENALTY_AREA_WIDTH_M",
              "GOAL_AREA_DEPTH_M", "GOAL_AREA_WIDTH_M", "CENTER_CIRCLE_R_M", "PENALTY_SPOT_M")
PITCH_DEFAULTS = {k: globals()[k] for k in PITCH_KEYS}


def apply_pitch(camera=None, pitch: dict | None = None) -> None:
    """
    Saha ölçülerini etkinleştir: önce `pitch` (videonun kalibrasyon dosyasındaki ölçüler), sonra kamera
    profili, yoksa standart 105x68 değerleri.
    """
    over = getattr(camera, "overrides", {}) or {}
    for k in PITCH_KEYS:
        globals()[k] = (pitch or {}).get(k, over.get(k, PITCH_DEFAULTS[k]))

# Kuşbakışı saha şablonunun piksel çözünürlüğü (1 m = N px)
TOPVIEW_PX_PER_M = 10

# ---------------------------------------------------------------------------
# Saha kalibrasyonu
# ---------------------------------------------------------------------------
# Keypoint ve homografi dosyaları kamera başına: cameras.py
HOMOGRAPHY_RANSAC_THRESH_M = 1.5   # RANSAC iç nokta eşiği (metre)

# ---------------------------------------------------------------------------
# Saha (çim) segmentasyonu — HSV aralıkları (OpenCV: H 0-179, S/V 0-255)
# Örneklenen çim değerleri: H 34-41, S 84-126, V 69-88
# ---------------------------------------------------------------------------
GRASS_HSV_LOWER = (28, 40, 30)
GRASS_HSV_UPPER = (85, 255, 200)

# Beyaz saha çizgileri: çizgiler uzakta ve sıkıştırma nedeniyle mutlak olarak
# parlak değil (V~100), bu yüzden sabit eşik yerine morfolojik white top-hat
# (piksel - açılış) ile "çevresinden parlak ve ince" yapılar aranır.
LINE_TOPHAT_KERNEL = 15      # Çizgi kalınlığından büyük olmalı (piksel)
LINE_TOPHAT_THRESH = 18      # Top-hat yanıtı eşiği
LINE_MAX_SATURATION = 90     # Çizgiler renksiz (düşük doygunluk)

# Canny / Hough çizgi parametreleri
CANNY_LOW = 50
CANNY_HIGH = 150
HOUGH_LINE_THRESHOLD = 80
HOUGH_MIN_LINE_LENGTH = 80
HOUGH_MAX_LINE_GAP = 15

# ---------------------------------------------------------------------------
# Top tespiti
# ---------------------------------------------------------------------------
# Top beyaz ama mutlak parlaklığı karede V=77..181 arasında değişiyor; bu yüzden
# sabit HSV aralığı yerine: arka plandan fark + düşük doygunluk + yerel parlaklık.
BALL_DIAMETER_M = 0.22
BALL_FG_THRESH = 22              # |kare - medyan arka plan| eşiği
BALL_MAX_SATURATION = 110        # Beyaz top: düşük doygunluk
BALL_TOPHAT_THRESH = 12          # Çevresinden bu kadar parlak olmalı
BALL_TOPHAT_KERNEL_FULLRES = 41  # Yakındaki en büyük top (~35 px) sığmalı
BALL_SIZE_TOLERANCE = (0.35, 3.5)  # Beklenen çapa göre izin verilen oran aralığı
BALL_MIN_DIAMETER_PX = 2         # Tam çözünürlükte (4 -> 2: uzak kenarda top 0.5 ölçekte 1 px; yan dev uzak kenar örneğinde gerçek top adaylarda %64 -> %83, aday/kare 38 -> 55)
BALL_MAX_ASPECT = 2.5            # Hareket bulanıklığı topu uzatabilir
BALL_MIN_FILL = 0.35             # Kontur alanı / bbox alanı
# Adayın içinde bulunduğu hareketli leke / adayın kendi alanı. Top ~1, oyuncu üzerindeki
# beyaz parça >> 1. Yan açıda eşik 4: gerçek topların %0'ı, sahte adayların %24'ü elenir.
BALL_MAX_BLOB_RATIO = 4.0
BALL_SEARCH_MARGIN_M = 5.0       # Taç/korner için saha dışında da ara
BALL_SEARCH_ABOVE_PX = 400       # Havadaki toplar için uzak kenarın üstü (tam çöz.)
BALL_MAX_CANDIDATES = 12       # Takip modülü bunlar arasından seçer (okumada uygulanır)
BALL_CACHE_CANDIDATES = 12     # Önbelleğe yazılan aday sayısı (yan açı 40: sınır videoyu yeniden işlemeden denenir)
# Aday puanı = ipuçlarının ağırlıklı ortalaması. Değerler
# src/evaluation/tune_ball_weights.py ile (10 sn blok, eğitim/test ayrımı) ayarlandı.
# Elle seçilen başlangıç (0.30/0.25/0.20/0.15/0.10/0.10) test top-k %77.5 -> ayarlı %79.0
# Aday puanı ağırlıkları (kamera profili kendi ağırlığını verebilir: cameras.py). Önbelleğe her karede yalnız en
# yüksek puanlı adaylar yazıldığından ağırlık, hangi adayın listeye gireceğini de belirler: yan açıdan öğrenilen
# ağırlık drone'da küçük yuvarlak topu ilk 12'den düşürdü (drone dev .862 -> .842) -> ağırlıklar kameraya özel.
BALL_SCORE_WEIGHTS = {
    "isolation": 0.3, "roundness": 0.3, "contrast": 0.1,
    "size_fit": 0.1, "circle": 0.1, "on_field": 0.1,
}

# ---------------------------------------------------------------------------
# Oyuncu tespiti (Adım 6) — arka plan çıkarma + morfoloji + kontur analizi
# ---------------------------------------------------------------------------
# Kare işlemeyi kaç işlemci çekirdeğine paylaştır (oyuncu / top adayı tespiti; sonuç aynı, yalnız hız).
# Bu bilgisayar 8 çekirdek / 16 iş parçacığı; 6 bilgisayarı kullanılabilir bırakır. main.py / demo.py --is
N_WORKERS = 6
# Oyuncu / top dedektöründe "burada 1 m kaç piksel": "saha_x" = saha uzunluğu yönünde 1 m (SoccerTrack'te
# ayarlandı; yan açıda saha uzunluğu görüntüde yatay), "goruntu_yatay" = görüntüde yatay 1 m (köşeden bakan /
# balıkgözü kameralar; GENEL profil)
IMAGE_SCALE_MODE = "saha_x"
# Top takibi bu kamera için etiketlerle ölçüldü mü. Hayırsa (yeni videolar) topa bağlı sonuçlar (olaylar, sahiplik,
# pas, şut, ofsayt) hesaplanır ama demoda / raporda "doğrulanmadı" diye gösterilmez (yanlış sonucu gerçek gibi
# sunmamak için; halı saha kaydında top 2-3 px, olaylar doğrulanamadı).
BALL_VALIDATED = True
# Top adaylarının kaynağı: "klasik" (6 ipuçlu görüntü işleme) | "yolo" (halı sahaya ince ayarlı derin öğrenme modeli,
# src/detection/yolo_detector.py; ultralytics + NVIDIA GPU gerekir). "klasik" seçiliyken model hiç yüklenmez.
BALL_DETECTOR = "klasik"
BALL_YOLO_WEIGHTS = "models/top_v1.pt"
BALL_YOLO_CONF = 0.10
BALL_YOLO_DP_SCORE_BIAS = 0.10  # DP ödülü = puan - eşik (model güveni için)
BALL_NOISE_K = None              # top hareket eşiği: None = sabit; sayı = max(eşik, k x pikselin olağan farkı)
PLAYER_NOISE_K = None            # oyuncu ön plan eşiği için aynısı (gürültülü / ekran kaydı videolar, GENEL)
# Oyuncu tespitinin kaynağı: "klasik" (arka plan çıkarma + morfoloji + kontur) | "yolo" (hazır COCO modelinin "insan"
# sınıfı, src/detection/player_detector.py::detect_yolo_players). Takip, takım rengi kümeleme ve istatistikler iki
# yolda da aynı klasik zincirdir. "yolo" seçiliyken model / GPU / önbellek yoksa klasik yola dönülür.
PLAYER_DETECTOR = "klasik"
PLAYER_YOLO_WEIGHTS = "models/yolo11x.pt"
PLAYER_YOLO_CONF = 0.25
BALL_HOUGH_TOP_K = None          # Hough doğrulaması: None = bütün adaylara; sayı = ön puana göre en iyi o kadarına
PLAYER_BG_METHOD = "median"      # "median" (tüm videonun medyanı) veya "mog2" (karşılaştırma için)
BG_HISTORY = 500                 # MOG2
BG_VAR_THRESHOLD = 16            # MOG2
BG_DETECT_SHADOWS = True         # MOG2
PLAYER_FG_THRESH = 25            # |kare - arka plan| eşiği
PLAYER_FAR_EXP_H_PX = 16.0       # Beklenen oyuncu boyu (ölçeklenmiş px) bundan küçükse "uzak bölge" (0 = kapalı)
PLAYER_FG_THRESH_FAR = 12        # Uzak bölgede fark eşiği (oyuncular küçük ve soluk); tarama: 12 > 18
PLAYER_FAR_NO_OPEN = True        # Uzak bölgede 3x3 açma yerine hafif gürültü temizliği
PLAYER_FIELD_MARGIN_M = 1.0      # Saha dışında bu kadar payla ara (yan hakem/yedekler hariç)
PLAYER_ROI_UP_HEIGHTS = 1.3      # Arama maskesi üst kenarda bu kadar oyuncu boyu yukarı uzar (gövde kesilmesin)
# Beklenen oyuncu boyutu = (metre) x (o noktadaki yatay piksel/metre). Anotasyonlardan ölçüldü:
# yan açı: kutu yüksekliği 1.85 m, genişliği 0.9 m (ayakta insan); drone: 1.4 x 1.4 m kare.
PLAYER_HEIGHT_M = 1.85
PLAYER_WIDTH_M = 0.9
PLAYER_ANCHOR = "bottom"         # Oyuncunun zemin konumu: "bottom" (ayak) | "center" (tepeden bakış)
PLAYER_MIN_AREA_FRAC = 0.2       # Leke alanı >= beklenen alanın bu oranı
PLAYER_MIN_HEIGHT_FRAC = 0.45    # Leke yüksekliği >= beklenen yüksekliğin bu oranı
PLAYER_MASK_STATIC_LINES = False # Arka plandaki saha çizgilerini ön plandan çıkar (drone: açık, cameras.py)
PLAYER_LINE_KEEP_COLORED = True  # ... ama çizgi üstündeki koyu / renkli (forma) pikselleri koru
POSSESSION_STANDALONE_OK = True  # Kamera tek başına pas / şut tespiti için yeterli mi (yan açı: hayır, cameras.py)
PER_VIDEO_CALIBRATION = False    # Her video kendi kalibrasyonunu (ve saha ölçüsünü) kullanır (halı saha: her saha farklı)
PLAYER_LINE_WHITE_V = 150        # çizgi pikseli sayılan beyazın en düşük parlaklığı (HSV V)
PLAYER_MIN_WIDTH_FRAC = 0.3      # Beklenen genişliğin bu oranından ince lekeler çizgi parçasıdır
PLAYER_SPLIT_AREA_FRAC = 1.7     # Leke beklenenin bu katından büyükse yapışık oyuncular: böl
PLAYER_SPLIT_WIDTH_FRAC = 1.5    # Leke beklenen genişliğin bu katının her katı için +1 oyuncu
PLAYER_MAX_SPLIT = 5
# Takım rengi: gövde bölgesi (kutu yüksekliğinin oranı, üstten) — bacak/çim karışmasın
PLAYER_TORSO_REGION = (0.15, 0.55)
NUM_TEAMS = 2
TEAM_KMEANS_K = 2                # Renk kümesi sayısı; en kalabalık 2 küme takım, merkezden uzak örnekler "diğer"
                                 # (yan açı dev, tespit düzeyi takım doğruluğu: K=4 %66, K=3 %80, K=2 %83 -
                                 #  K>2'de lacivert forma ışığa göre ikiye bölünüp yarısı "diğer" oluyordu)
TEAM_L_WEIGHT = 1.0              # Kümelemede aydınlığın (L) ağırlığı (renk a, b = 1); "auto": renk tonu farkına göre
TEAM_COLOR_FEATURE = "ortanca"   # takım rengi: "ortanca" = gövde ortancası; "renkli_yari" = gövdenin en renkli yarısı
TEAM_AUTO_CHROMA_GAP = 12.0      # "auto": renk-tonu kümeleri (a, b) en az bu kadar ayrıksa aydınlık yok sayılır
TEAM_OUTLIER_FACTOR = 3.0        # Küme merkezine uzaklık > faktör * tipik uzaklık -> "diğer"

# ---------------------------------------------------------------------------
# Top takibi (Adım 5) — koordinatlar tam çözünürlük piksel, zaman birimi kare
# ---------------------------------------------------------------------------
BALL_KF_PROCESS_NOISE = 4.0      # İvme belirsizliği (px/kare^2): vuruşlarda yön değişir
BALL_KF_MEASUREMENT_NOISE = 3.0  # Tespit konumu belirsizliği (px)
BALL_MAX_SPEED_PX = 70.0         # Kare başına en fazla yer değiştirme (~yakın kenarda 100 km/s)
BALL_MAX_PREDICT_FRAMES = 25     # Tespit olmadan en fazla bu kadar kare tahminle devam (1 sn)
# Saha dışında uzun süre aynı yerde duran adaylar = yedek toplar (top toplayıcının yanında)
BALL_STATIC_WINDOW_FRAMES = 150  # ±5 sn
BALL_STATIC_RADIUS_PX = 6.0      # "aynı yer" (tam çözünürlük px)
BALL_STATIC_MIN_PRESENCE = 0.4   # Pencerenin en az %40'ında orada görülüyorsa sabit say
BALL_NET_STATIC_WINDOW_FRAMES = None  # Ağdaki yedek top: None = kapalı; ±bu kadar karede ağda aynı yerde duran aday
BALL_NEAR_MIN_SIZE = None        # (beklenen çap px, oran): top büyük görünmesi gereken yerde küçük leke silinir
BALL_DROP_GOAL_MOUTH_M = None    # (önü m, yanı m): kale ağzındaki adaylar silinir; None = kapalı (SoccerTrack: ağdaki top gol kanıtı)
BALL_MOTION_WEIGHT = None        # yörünge doğrulaması: None = kapalı; aday puanı = (1-w) puan + w x hareket desteği
BALL_HOTSPOT_MAX_FRAC = None     # sıcak nokta: None = kapalı; videonun bu oranından fazla karesinde aday çıkan hücre silinir
BALL_HOTSPOT_CELL_PX = 24.0      #   hücre boyu (tam çözünürlük px)
BALL_LONG_STATIC_MIN_PRESENCE = 0.6   # aynı pencerede ağ dışındaki (saha içi dahil) adaylar için: maç topu ~30 sn'den uzun durmaz
BALL_NET_STATIC_MIN_PRESENCE = 0.5    #   pencerenin en az bu oranında orada görülüyorsa silinir (gol topu birkaç sn durur)
# Oyuncu gövdesi üzerindeki top adaylarını ele (Adım 6 oyuncu tespitiyle).
# Yan açı ölçümü: görünür isabet %58 -> %66, yanlış konum %59 -> %54.
BALL_SUPPRESS_ON_PLAYERS = True
# Takipte saha dışında bu kadar metreden uzak adayları kullanma (gökyüzü şeridi)
# Ölçüldü: yan açıda görünür isabeti %66 -> %55 düşürüyor (havadaki toplar da gidiyor) -> kapalı
BALL_DROP_FAR_OUTSIDE = False
# İz sahanın BALL_OFFFIELD_M dışında BALL_AIR_MAX_SEC'ten uzun kalırsa (havadaki top o kadar
# kalmaz) o adaylar atılıp yol yeniden seçilir: sahanın arkasında yürüyen kişi / nesne
BALL_OFFFIELD_M = 15.0
BALL_AIR_MAX_SEC = 3.0
BALL_OFFFIELD_ITERS = 3
BALL_DESPIKE_WINDOW_SEC = 0.5    # Sivri uç temizleme penceresi (±sn; 0 = kapalı)
BALL_DESPIKE_MIN_M = 2.0         # Ortancadan en az bu kadar (m) sapan kısa sıçrama atılır (dev drone örtülü %49 -> %52)
BALL_DESPIKE_K_MAD = 3.0         # ... ve sapma > k * komşuların ortanca sapması (hızlı topta pencere geniş yayılır)
# Ağ gözcüsü: takibin bulduğu golün zamanı, ağdaki top adaylarının zincirinin başına çekilir
NET_BACKTRACK_SEC = 12.0
# Olay kararında kullanılan top takibi durumları (kamera profili değiştirebilir)
EVENT_TRACK_STATUSES = ("detected", "predicted", "held")
# Demoda topun gösterildiği takip durumları (kamera profili değiştirebilir)
DISPLAY_BALL_STATUSES = ("detected", "predicted", "held")
EVENT_ABOVE_FAR_LINE_PX = 15     # görüntüde uzak yan çizginin bu kadar üstündeki top: zeminde değil (tam çöz. px)
EVENT_MOUTH_MARGIN_M = 3.0       # kale ağzı + bu kadar: hızlı çıkış kuralından muaf (şut)
EVENT_MAX_EXIT_SPEED_MPS = 40.0  # son saha içi konumdan çıkış konumuna bundan hızlıysa takip sıçramasıdır
EVENT_UNSEEN_EXIT_SEC = 3.0      # top çizgiden EVENT_UNSEEN_EXIT_M'den uzakta son görülüp bundan uzun süre kaybolduysa
EVENT_UNSEEN_EXIT_M = 15.0       # ... dışarıda bulunması çıkış sayılmaz (takip yedek topa / başka nesneye atlamıştır)
EVENT_AIRBORNE_OVERSHOOT_M = 30.0 # çıkışta izdüşüm çizginin bu kadar ötesine fırlarsa top havadadır (olay yok)
EVENT_BORDER_PX = 0              # (kapalı) görüntü kenarında kaybolan top: kadrajdan çıktı say. Ölçüldü: sahte olayları azaltmadı, yakın çizgide görüntünün altından çıkan GERÇEK taçı sildi
NET_GAP_SEC = 3.0
NET_MAX_BASELINE = 0.05        # ağ videonun bundan fazlasında "dolu" görünüyorsa gözcü kullanılmaz
# Sabit saha işaretleri (çizgi, penaltı/orta nokta) üzerindeki adayları ele (drone: açık, cameras.py).
# Yan açıda top sık sık çizgilerin üstünden geçtiği için zararlı (görünür %66,5 -> %60,6).
BALL_DROP_ON_MARKINGS = False
BALL_TRACK_OUTSIDE_MARGIN_M = 6.0
BALL_PLAYER_SUPPRESS_REGION = (0.0, 0.85)  # Kutunun üstten bu kısmı (ayaklar hariç). 0.7 -> 0.85: sahte adaylar
                                           # baldır / çorap hizasında (boyun %84ü), gerçek top ayakta (%93); yan dev görünür .560 -> .579
BALL_PLAYER_SUPPRESS_SHRINK = 0.0          # Yatayda kenarlardan daraltma oranı
# "Işınlanma" kontrolü: top kaybolduktan sonra ulaşamayacağı yerde çıkan segment reddedilir
BALL_JUMP_SPEED_MPS = 30.0       # Görünmezken en fazla bu hızla yer değiştirebilir
BALL_JUMP_SLACK_M = 5.0          # Ölçüm/perspektif hatası payı
BALL_TRUST_SEGMENT_SEC = 2.0     # Bu süreden uzun segmentler her zaman kabul
BALL_HOLD_MAX_SEC = 10.0         # Segmentler arası bu kadar boşluk tahminle doldurulur
# "Top bu oyuncuda": top kaybolurken en yakın oyuncu <= ATTACH boy uzakta ve top yeniden
# o oyuncunun <= KEEP boy yakınında görünürse aradaki sürede top oyuncuyla birlikte hareket eder
BALL_POSSESSION_ATTACH = 1.0
BALL_POSSESSION_KEEP = 1.5
# Güven kontrolü: ±pencere içinde fiziksel olarak imkânsız sıçrama -> "belirsiz" (gösterilmez)
BALL_UNCERTAIN_WINDOW_FRAMES = 3
BALL_UNCERTAIN_SPEED_MPS = 35.0
# Zincir içindeki tespitsiz boşluklarda da ışınlanma kontrolü: zincir bu kadar karelik
# boşluklardan alt parçalara bölünür (top elde tutulurken iz uzak nesnelere atlıyordu)
BALL_SPLIT_GAP_FRAMES = 0        # 0 = kapalı. Ölçüldü: yan açıda etkisiz, drone'da zararlı

# Çevrimiçi takip
BALL_GATE_BASE_PX = 40.0         # Tahmin etrafındaki arama yarıçapı
BALL_GATE_GROWTH_PX = 5.0        # Her kayıp karede yarıçap artışı (büyük olursa iz oyunculara kayar)
BALL_INIT_MIN_SCORE = 0.70       # Yeni iz başlatmak için gereken aday puanı
BALL_REINIT_AFTER_MISSES = 3     # Bu kadar kayıp kareden sonra başka yerde yeniden başlatmaya izin ver
BALL_SWITCH_MARGIN = 0.10       # En güçlü aday kapıdakinden bu kadar yüksek puanlıysa ona geç
BALL_ONLINE_MAX_PREDICT_FRAMES = 12   # Çevrimiçi takipte tahminle en fazla ~0.5 sn devam

# Çevrimdışı (dinamik programlama) eşleştirme
BALL_DP_MAX_GAP = 12             # Zincirde iki tespit arası en fazla kare boşluğu
BALL_DP_SCORE_BIAS = 0.66        # Ödül = puan - bias (düşük puanlı adaylar zinciri uzatmaz); yan açı / drone kendi değerini verir
BALL_DP_DIST_WEIGHT = 0.004      # Kare başına hareket (px) cezası (saha modeli yoksa)
BALL_DP_DIST_WEIGHT_M = 0.06     # Kare başına hareket (m) cezası
BALL_MAX_SPEED_MPS = 30.0        # Topun en yüksek hızı (m/s) — sert şut ~30 m/s
BALL_DP_METRIC_GATING = False    # DP hız sınırını saha metresinde uygula (kamera başına, cameras.py)
BALL_DP_PPM_GATING = False       # Piksel kapısını noktanın yatay ölçeğine göre ayarla (ölçüldü: fark yok)
BALL_GATE_PPM_SLACK = 1.5        # Yatay ölçekli piksel kapısında pay (dikey hareket, havadaki top)
BALL_DP_GAP_PENALTY = 0.03       # Atlanan her kare için ceza
BALL_DP_JUMP_PENALTY = 1.5       # Zinciri kırıp başka yerden devam etme cezası
BALL_DP_NET_BONUS = 0.12         # Kale ağının içindeki adayın DP ödülüne ek (ağ örgüsü arkasındaki top soluk görünür)

# ---------------------------------------------------------------------------
# Oyuncu takibi
# ---------------------------------------------------------------------------
# (Adım 7) Mesafeler oyuncu boyu (kutu yüksekliği) biriminde: perspektiften bağımsız
PLAYER_GATE = 0.9                # Tahmin ile tespit arası en fazla bu kadar "boy" uzaklık
PLAYER_GATE_GROWTH = 0.15        # Her kayıp karede kapı bu kadar genişler
PLAYER_TEAM_MISMATCH_COST = 0.3  # Farklı takım tespitine eşleşme cezası (yumuşak; dev yan: 5 -> IDF1 .731, 0.3 -> .781; 0 -> .738)
PLAYER_MIN_HITS = 5              # İz bu kadar eşleşmeden onaylanmaz (gürültü izleri)
PLAYER_MAX_MISSES = 50           # Onaylı iz ~2 sn görünmezse silinir (sonra yeni ID; birleştirme toparlar)
PLAYER_TENTATIVE_MAX_MISSES = 2  # Onaylanmamış iz hızla silinir
PLAYER_KF_PROCESS_NOISE = 0.02   # İvme belirsizliği (oyuncu boyu / kare^2)
PLAYER_KF_MEASUREMENT_NOISE = 0.2   # Tespit konumu belirsizliği (oyuncu boyu)
# İz birleştirme: kopan iz kısa süre içinde yakında aynı takımdan başlayan izle birleşir
PLAYER_STITCH_MAX_GAP_SEC = 15.0   # tarama (4 klip): 3 sn -> ort. IDF1 .66, 15 sn -> .75
# Kaleci: "diğer" renkli iz zamanının >= %70'ini kale çizgisine bu kadar yakın geçirirse
KEEPER_MAX_DIST_FROM_GOAL_M = 20.0
KEEPER_MIN_FRAMES = 25
KEEPER_MIN_DEEPEST_FRAC = 0.6     # 2. geçiş: karelerin bu kadarında kaleye en yakın oyuncu olan iz kalecidir
KEEPER_MAX_MEDIAN_DEPTH_M = 30.0  # ... ve kaleye ortanca uzaklığı bundan az
KEEPER_MAX_DY_M = 20.0            # Kaleci kale ağzının önünde durur: sahanın ortasına (y) ortanca uzaklığı bundan az
LINESMAN_BAND_M = 3.0            # Kenar çizgisine bu kadar yakın ...
LINESMAN_MIN_FRAC = 0.65         # ... ömrünün bu kadarını geçiren ... (yan 2 dk: yan hakem izi %73, kanat oyuncusu en çok %32)
LINESMAN_MIN_SEC = 5.0           # ... en az bu kadar uzun iz yan hakemdir (takım: diğer)
PLAYER_STITCH_SPEED = 4.0        # Görünmezken en fazla (oyuncu boyu / sn) — ~7 m/s
PLAYER_STITCH_BASE_M = 2.0       # Saha metresiyle birleştirme: taban pay (konum hatası)
PLAYER_STITCH_SPEED_MPS = 7.0    # Görünmezken koşulabilecek en fazla hız (m/sn)
PLAYER_STITCH_EXTRAP_SEC = 1.0   # Son hızla en fazla bu kadar ileri tahmin (oyuncu yön değiştirir)
PLAYER_STITCH_FIT_SEC = 1.0      # Bitiş / başlangıç konumu ve hızı bu süredeki karelere doğru uydurularak
PLAYER_STITCH_TIME_COST = 0.05   # Birleştirme maliyetinde saniye başına ceza (kısa boşluk tercih)
PLAYER_SPLIT_ENCOUNTERS = False  # Karşılaşmada izi kes + yeniden bağla (dev: yan açıda MOTA .777 -> .674 zararlı; drone'da açık, cameras.py)
PLAYER_STITCH_MAX_ROUNDS = 2000  # Birleştirme turları (yeni bağlantı kalmayınca durur; kesme yüzlerce parça üretir)
PLAYER_ENCOUNTER_DIST = 0.8      # Başka ize bu kadar "oyuncu boyu"ndan yakınsa riskli kare
PLAYER_ENCOUNTER_MIN_CLEAN_SEC = 0.2   # Bundan kısa temiz parçalar atılır (karşılaşmanın parçası)
PLAYER_SPLIT_KEEP_RISKY = False  # True: riskli kareler ayrı parça (denendi: her iki kamerada en kötüsü)
PLAYER_FILL_MAX_GAP_SEC = 2.0    # Birleşen parçalar arası bu kadarlık boşluk ara değerlemeyle doldurulur

# ---------------------------------------------------------------------------
# Analitik
# ---------------------------------------------------------------------------
FORMATION_WINDOW_SEC = 30
FORMATION_N_OUTFIELD = 10        # takım başına saha oyuncusu (kaleci hariç); None: görülen oyuncu sayısından (halı saha)
HEATMAP_SIGMA = 2.0
MAX_PLAYER_SPEED_KMH = 40.0       # Bunun üstündeki anlık hızlar gürültü sayılır
SPEED_SMOOTH_SEC = 1.0           # Konum yumuşatma penceresi (Savitzky-Golay)
SPRINT_KMH = 20.0                # 1 sn ortalama hız bunu aşarsa sprint
STATS_MIN_TRACK_SEC = 10.0       # Daha kısa izler istatistik tablosuna girmez
HIGHLIGHT_Z_THRESHOLD = 2.0

# ---------------------------------------------------------------------------
# Olaylar: taç / korner / aut / gol (Adım 8)
# ---------------------------------------------------------------------------
EVENT_OUT_MARGIN_M = 0.5         # Top sınırın bu kadar dışındaysa "dışarıda" (ölçüm hatası payı)
EVENT_MIN_OUT_SEC = 1.0          # Bu süreden kısa çıkışlar sayılmaz (havadaki topun izdüşümü)
EVENT_EDGE_M = 2.0               # Top çizgiye bu kadar yakınken kaybolursa "dışarı çıktı" sayılabilir
EVENT_MIN_IN_SEC = 0.5           # Oyunun başladığını kabul etmek için içeride kalma süresi
EVENT_REENTRY_SEC = 1.0          # Olaydan sonra top bu kadar içeride kalınca oyun yeniden başlar
EVENT_POST_TOLERANCE_M = 0.5     # Direk aralığına pay (top çapı + ölçüm hatası)
GOAL_NET_DEPTH_M = 2.5
# Görüntüdeki top (bulanıklık dahil) gerçek 22 cm'den ~2 kat büyük görünür (anotasyonlardan)
BALL_BBOX_TO_REAL = 2.0           # Kale ağının kale çizgisi arkasındaki derinliği
EVENT_IN_NET_SEC = 0.5           # Top çıktıktan sonra ağın içinde bu kadar görülürse GOL
EVENT_LAST_TOUCH_SEC = 1.5       # Son dokunanı çıkıştan önceki bu süre içinde ara
EVENT_TOUCH_DIST_M = 3.0         # Topa bu kadar yaklaşan oyuncu "dokunmuş" sayılır
EVENT_AIRBORNE_RATIO = 4.0       # Görünen / beklenen top boyutu bunu aşarsa top havada (yan açı)
EVENT_USE_AIRBORNE = True        # Kamera başına (drone: tepeden bakış, gerek yok)
EVENT_REENTRY_NEAR_M = 10.0      # Top çıktığı yerin bu kadar yakınında görünürse hemen geri dönmüş sayılır
EVENT_RESTART_SEC = 3.0          # Uzak bir noktadan dönüş ancak bu süre geçtikten sonra kabul edilir
EVENT_MAX_OVERSHOOT_M = 1e9     # (kapalı) Çizginin çok dışındaki topu havada say — ölçüldü: yan açıda etkisiz
EVENT_KICKOFF_RADIUS_M = 3.0     # Golden sonra top orta noktanın bu kadar yakınında görülünce oyun başlar

# ---------------------------------------------------------------------------
# VAR
# ---------------------------------------------------------------------------
# Oyuncu saha konumunun (kale yönünde, x) 1 sigma hatası; GT ile ölçüldü (kamera profili değiştirir)
VAR_PLAYER_SIGMA_M = 0.5
# Çizgi kararı kesin verilebilir mi (kamera profili kapatır: tek yan kamera, top yüksekliği bilinmiyor)
VAR_LINE_DECISIVE = True

# ---------------------------------------------------------------------------
# Çoklu kamera (src/tracking/multicam.py)
# ---------------------------------------------------------------------------
MULTICAM_REFERENCE = False       # bu kamera diğerlerine top konumu verebilir mi (drone: evet)
MULTICAM_USE_PARTNER = False     # olaylar / topun saha konumu varsa referans kameradan alınsın mı (yan açı: evet)
