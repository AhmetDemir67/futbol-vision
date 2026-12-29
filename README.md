# FutbolAI

**Tek kameralı futbol videosundan oyuncu, takım, top, olay ve maç istatistiği çıkaran görüntü işleme sistemi.**

Sabit (ya da yazılımla sabitlenmiş) bir kameranın kaydından oyuncuları bulup takip eder, takımları forma
renginden ayırır, topun yolunu çıkarır; gol, taç, korner ve autu tespit eder; koşu mesafesi, hız, ısı
haritası, diziliş, topa sahip olma ve pas istatistiklerini hesaplar. Sonuçlar etkileşimli bir demoda ve tek
dosyalık bir HTML maç raporunda gösterilir.

Sistem **klasik görüntü işleme** üzerine kuruludur. Derin öğrenme (YOLO) yalnız halı saha videolarında,
klasik yöntemin yetmediği iki adımda kullanılır; SoccerTrack sonuçlarının tamamı derin öğrenmesizdir.

> Fırat Üniversitesi, Yazılım Mühendisliği — YMH463 Sayısal Görüntü İşleme dersi dönem projesi.

![Demo: SoccerTrack drone videosunda gol anı](assets/demo_drone_gol.jpg)
*Demo ekranı: oyuncu kutuları ve numaraları, topun izi, büyüteç, kuşbakışı mini saha ve topa sahip olma paneli.*

---

## Öne çıkan sonuçlar

SoccerTrack veri setinde, ayar sırasında hiç kullanılmamış **test setinde** ölçüldü:

| | Yan açı | Drone |
|---|---|---|
| Oyuncu tespiti kesinlik / duyarlılık | .92 / .87 | .89 / .85 |
| Oyuncu takibi **MOTA** | **.83** | **.80** |
| Kimlik tutarlılığı (IDF1) | .79 | .88 |
| Top: görünür karelerde isabet | .68 | .80 |
| Olaylar (gol, taç, korner/aut) | 4 klipte etiketlerle birebir | |

Halı saha videolarında, eğitimde hiç görülmemiş kameralarda topu bulma oranı ince ayarlı modelle
**%2,4 → %45** (hazır YOLO11x → ince ayarlı YOLO11m).

---

## Nasıl çalışıyor?

![Mimari](assets/mimari.png)

Bütün analiz tek bir fonksiyonda (`src/pipeline.py` → `analyze()`) sırayla yapılır; demo, HTML rapor ve
komut satırı aynı sonucu kullanır.

| Adım | Yöntem | Not |
|---|---|---|
| Görüntü sabitleme | ORB öznitelikleri + RANSAC | drone kaydı için |
| Saha modeli | Homografi (+ balıkgözü lens modeli) | her pikseli sahada metreye çevirir; hız, mesafe, ofsayt, olaylar buna dayanır |
| Oyuncu tespiti | Medyan arka plan çıkarma + morfoloji | halı sahada: hazır YOLO11x ("insan" sınıfı) |
| Takım ayrımı | Lab renk uzayı + K-means | gölge forma rengini bozmaz |
| Oyuncu takibi | Kalman filtresi + Macar algoritması | kopan izler çevrimdışı birleştirilir |
| Top adayları | 6 ipucu (hareket, beyazlık, top-hat, yuvarlaklık/HoughCircles, boyut, yalıtım) + lojistik regresyon | halı sahada: ince ayarlı YOLO11m |
| Top yolu | Dinamik programlama + Kalman/RTS yumuşatma | bütün videoya bakıp fiziksel olarak tutarlı yolu seçer |
| Olaylar | Kural tabanlı durum makinesi | çıkış noktası: taç / gol / korner / aut |
| İstatistikler | Savitzky-Golay, 2B histogram, Farneback optik akış | mesafe, hız, ısı haritası, öne çıkan anlar |

**Oyuncu tespiti:** kare → medyan arka plan → ön plan maskesi → tespitler.

![Oyuncu tespiti adımları](assets/oyuncu_tespiti.jpg)

**Top takibi:** gri noktalar 30 saniyedeki ~7.400 top adayı; kırmızı dinamik programlamanın seçtiği yol,
yeşil gerçek top (yalnız karşılaştırma için).

![Dinamik programlama ile top yolu](assets/top_dinamik_programlama.png)

| Isı haritası (üst: sistem, alt: gerçek) | VAR görünümü |
|---|---|
| ![Isı haritası](assets/isi_haritasi.jpg) | ![VAR](assets/var.jpg) |

---

## Veri seti

| Veri | Kaynak | İçerik |
|---|---|---|
| **SoccerTrack** | https://github.com/AtomScott/SoccerTrack (Scott vd., CVPR Workshops 2022) | Aynı amatör maçın yan açı panorama (66 klip) ve drone (60 klip) kaydı, 30'ar sn; her karede 22 oyuncu ve topun elle işaretlenmiş konumu. Ayar (dev: 39 / 33 klip) ve test (27 / 27 klip) olarak ayrıldı. |
| **Halı saha kayıtları** | https://sosyalhalisaha.com | 9 kayıt, 7 köşe kamerası, balıkgözü lens, 1920×1080. Videolar telif ve kişisel veri nedeniyle depoda yoktur. |
| **Proje etiketleri** | bu depo: `data/labels/` | 3.036 doğrulanmış halı saha top etiketi (iz bazlı doğrulama), halı saha gol/olay etiketleri, elle doğrulanmış şut etiketleri |

Videolar depoya eklenmez. SoccerTrack veri seti `archive/` klasörüne açılır (`archive/wide_view`,
`archive/top_view`); test klipleri 30 sn'lik parçalar birleştirilerek üretilir:

```bash
python -m src.preprocessing.frame_utils concat archive/top_view/videos/D_20220220_1_0000_0030.mp4 archive/top_view/videos/D_20220220_1_0030_0060.mp4 archive/top_view/videos/D_20220220_1_0060_0090.mp4 archive/top_view/videos/D_20220220_1_0090_0120.mp4 -o data/raw_videos/test_2min_D_20220220_1_0000_0120.mp4
```

Etiketler sistemin analizinde kullanılmaz; yalnız ölçüm ve halı saha top modelinin eğitimi içindir.

---

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux / macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Halı saha modelleri için (isteğe bağlı, NVIDIA GPU):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-yolo.txt
```

Model ağırlıkları depoda yoktur; `src/training/` ile yeniden eğitilebilir. Ağırlık, `ultralytics` / `torch` ya da
GPU yoksa sistem uyarı verip klasik yöntemle çalışır.

---

## Kullanım

### Analiz + HTML maç raporu

```bash
python main.py --video data/raw_videos/test_goal_D_20220220_1_1110_1230.mp4
```

Çıktı `data/output/rapor_<video>.html` (bitince tarayıcıda açılır): skor, olay zaman çizelgesi, oyuncu
istatistikleri, ısı haritaları, dizilişler, pas ağı ve şut haritası, öne çıkan anlar.

### Etkileşimli demo

```bash
python demo.py --camera drone --gol                 # SoccerTrack drone, gol klibi
python demo.py --video <video.mp4>                  # herhangi bir sabit kamera videosu
```

| Tuş | İşlev |
|---|---|
| boşluk | duraklat / oynat |
| m | menü (numaralar, hız, mesafe, ısı haritası, diziliş, ofsayt çizgisi…) |
| n | sonraki öne çıkan an |
| v | VAR görünümü |
| p | pas haritası |
| q | çıkış |

### Yeni bir video

SoccerTrack dışındaki her video genel kamera profiliyle açılır. İlk açılışta saha ölçüleri sorulur ve bir
kerelik kalibrasyon penceresi açılır: görüntüde bir noktaya, sonra saha şemasında eşine tıklanır (en az 4,
tercihen 8+ nokta). Kenar çizgileri eğriyse (balıkgözü lens) çizgi üzerine birkaç nokta eklenir; lens modeli
kendiliğinden uydurulur. İşleme ölçeği, oyuncu/top boyutu ve takım renkleri videodan hesaplanır.

```bash
python main.py --video mac.mp4 --uzunluk 40 --genislik 25 --kale 3
```

İlk analiz ağır adımları önbelleğe yazar (2 dk'lık panoramada ~8 dk, kareler 6 çekirdekte paralel işlenir);
sonraki açılışlar saniyeler sürer.

### Ölçüm ve testler

```bash
python -m src.evaluation.benchmark --camera wide --set test          # oyuncu takibi (MOTA, IDF1)
python -m src.evaluation.benchmark --camera drone --set test --what ball
pytest                                                               # 110 birim testi
```

---

## Sınırlamalar

- **Yan açı derinliği:** uzak kenarda 1 piksel ≈ 1 m; uzaktaki top birkaç piksel ve konum derinlikte kayabilir.
- **Havadaki top:** tek kamerada yüksekliği bilinemez.
- **Kimlikler:** kalabalıkta karışabilir; numaralar forma değil takip numarasıdır.
- **Halı saha:** köşe kameralarda kale görüntünün kenarında kaldığı için gol ve olaylar güvenilir bulunamaz ve
  gösterilmez; demoda görünen gol yazısı elle etiketlenmiş bilgidir.
- **Kamera:** sabit (ya da sabitlenebilir) kamera ve kurgusuz video gerekir.

---

## Proje yapısı

```
main.py                 analiz + HTML rapor
demo.py                 etkileşimli demo (menü, VAR, pas haritası, mini saha)
config.py, cameras.py   ayarlar ve kamera profilleri
src/pipeline.py         ana akış (demo, rapor ve ölçüm ortak kullanır)
src/preprocessing/      video okuma, sabitleme, arka plan, saha modeli, kalibrasyon
src/detection/          oyuncu ve top tespiti, takım ayrımı, YOLO modülü
src/tracking/           oyuncu takibi (Kalman + Macar), top takibi (dinamik programlama)
src/events/             gol, taç, korner / aut
src/analytics/          mesafe / hız, ısı haritası, diziliş, sahiplik / pas / şut, ofsayt
src/highlights/         öne çıkan anlar (optik akış)
src/report/             HTML maç raporu
src/extensions/         VAR görünümü
src/training/           halı saha top modeli: iz bazlı etiketleme, veri seti, eğitim
src/evaluation/         ölçüm (MOTA / IDF1, top, olaylar, sahiplik)
data/calibration/       kamera kalibrasyonları
data/labels/            proje etiketleri
tests/                  birim testleri
```

**Teknolojiler:** Python · OpenCV · NumPy · SciPy · scikit-learn · pandas · matplotlib · PyTorch + Ultralytics (isteğe bağlı) · pytest
