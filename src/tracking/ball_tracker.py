"""
Top takibi (Adım 5).

Top tespiti (Adım 4) her karede birden fazla aday üretir ve tek kareye bakarak
en iyi aday sadece ~%40 oranında doğrudur. Takip, zamansal tutarlılığı
kullanarak adaylar arasından gerçek topu seçer ve top görünmediğinde
konumunu tahmin eder.

Hareket modeli: sabit hızlı Kalman filtresi (cv2.KalmanFilter)
    durum  = [x, y, vx, vy]   (tam çözünürlük piksel, piksel/kare)
    ölçüm  = [x, y]
Takip GÖRÜNTÜ koordinatında yapılır: top havadayken homografi (zemin düzlemi)
geçersizdir, görüntüdeki hareket ise her zaman süreklidir.

İki yöntem:
  1. OnlineBallTracker   : kare kare; Kalman tahmini + kapı (gating) içinde en iyi
                           aday. Gelecek kareleri bilmez (canlı yayın senaryosu).
  2. track_ball_offline  : tüm videonun adayları üzerinde dinamik programlama ile
                           en tutarlı top yolunu seçer, ardından Kalman + RTS
                           yumuşatıcı ile boşlukları doldurur. Tek bir yanlış
                           seçim sonraki kareleri bozamaz.

Çıktı (her iki yöntem): DataFrame [frame, x, y, status]
    status: "detected"  -> bir adayla eşleşti
            "predicted" -> tespit yok, Kalman tahmini (ör. oyuncu arkasında)
            "held"      -> top görünmüyor; kaybolduğu ve yeniden göründüğü yerde aynı
                           oyuncu var -> o oyuncuyla birlikte (track_ball ile)
            "uncertain" -> konum var ama ±0.25 sn içinde fiziksel olarak imkânsız
                           bir sıçrama var (track_ball ile; ekranda gösterilmez)
            "lost"      -> top konumu bilinmiyor (x, y = NaN)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pandas as pd

import config
from src.detection.ball_detector import BallCandidate

DETECTED, PREDICTED, LOST = "detected", "predicted", "lost"
UNCERTAIN = "uncertain"   # konum var ama fiziksel olarak tutarsız bir sıçramanın içinde
HELD = "held"             # top görünmüyor, bir oyuncuda (ayağında/elinde) varsayılıyor


# ---------------------------------------------------------------------------
# Kalman filtresi
# ---------------------------------------------------------------------------
class BallKalman:
    """cv2.KalmanFilter üzerine ince sarmalayıcı (sabit hız modeli, dt = 1 kare)."""

    def __init__(self, x: float, y: float,
                 process_noise: float = config.BALL_KF_PROCESS_NOISE,
                 measurement_noise: float = config.BALL_KF_MEASUREMENT_NOISE):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                        [0, 1, 0, 1],
                                        [0, 0, 1, 0],
                                        [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                         [0, 1, 0, 0]], np.float32)
        # Beyaz ivme modeli: G = [dt^2/2, dt]^T, Q = G G^T * q^2
        q = process_noise ** 2
        kf.processNoiseCov = np.array([[0.25, 0, 0.5, 0],
                                       [0, 0.25, 0, 0.5],
                                       [0.5, 0, 1, 0],
                                       [0, 0.5, 0, 1]], np.float32) * q
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise ** 2
        kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
        # Başlangıçta hız bilinmiyor -> hız varyansı büyük
        kf.errorCovPost = np.diag([measurement_noise ** 2] * 2 + [30.0 ** 2] * 2).astype(np.float32)
        self.kf = kf

    def predict(self) -> np.ndarray:
        # OpenCV predict() sonrası statePost = statePre olur; ölçüm gelmezse tahmin geçerli kalır
        return self.kf.predict()[:2, 0].astype(float)

    def correct(self, x: float, y: float) -> np.ndarray:
        return self.kf.correct(np.array([[x], [y]], np.float32))[:2, 0].astype(float)

    @property
    def position(self) -> np.ndarray:
        return self.kf.statePost[:2, 0].astype(float)

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.statePost[2:, 0].astype(float)

    def innovation_std(self) -> float:
        """
        predict() sonrası ölçüm tahmininin belirsizliği (px, 1 sigma):
        S = H P⁻ Hᵀ + R  matrisinin en büyük özdeğerinin karekökü.
        Top görünmedikçe P büyür -> arama kapısı kendiliğinden genişler.
        """
        H = self.kf.measurementMatrix.astype(float)
        S = H @ self.kf.errorCovPre.astype(float) @ H.T + self.kf.measurementNoiseCov.astype(float)
        return float(np.sqrt(np.linalg.eigvalsh(S).max()))


# ---------------------------------------------------------------------------
# 1) Çevrimiçi takip
# ---------------------------------------------------------------------------
@dataclass
class _Track:
    kf: BallKalman
    missed: int = 0


class OnlineBallTracker:
    """
    Kare kare top takibi.

      - İz yokken: puanı yeterli olan ve bir önceki karedeki bir adayla
        tutarlı olan (2 kare onayı) aday ile iz başlatılır.
      - İz varken: Kalman tahmini etrafındaki kapı içindeki adaylardan
        (mesafe - puan) maliyeti en düşük olan seçilir. Kapı yarıçapı Kalman
        inovasyon belirsizliğinin 3 katıdır (3-sigma kapısı); top görünmedikçe
        belirsizlik ve dolayısıyla kapı büyür, en fazla GATE_BASE + GROWTH*kayıp.
      - BALL_MAX_PREDICT_FRAMES boyunca tespit yoksa iz silinir.
    """

    def __init__(self):
        self.track: Optional[_Track] = None
        self._prev_cands: list[BallCandidate] = []

    def update(self, cands: list[BallCandidate]) -> tuple[Optional[tuple[float, float]], str]:
        if self.track is None:
            self._try_init(cands)
            self._prev_cands = cands
            if self.track is None:
                return None, LOST
            return tuple(self.track.kf.position), DETECTED

        prev_cands = self._prev_cands
        pred = self.track.kf.predict()
        gate = min(max(15.0, 3.0 * self.track.kf.innovation_std()),
                   config.BALL_GATE_BASE_PX + config.BALL_GATE_GROWTH_PX * self.track.missed)
        best, best_cost = None, np.inf
        for c in cands:
            d = float(np.hypot(c.x - pred[0], c.y - pred[1]))
            if d > gate:
                continue
            cost = d / gate - c.score   # yakın ve yüksek puanlı aday tercih edilir
            if cost < best_cost:
                best, best_cost = c, cost
        self._prev_cands = cands

        # Geçiş kuralı: kapı içindeki aday, karedeki en güçlü adaydan belirgin
        # şekilde zayıfsa ve dedektör iki karedir aynı yeri en güçlü aday olarak
        # gösteriyorsa, iz muhtemelen bir oyuncu parçasına tutunmuştur -> geç.
        top = cands[0] if cands else None
        prev_top = prev_cands[0] if prev_cands else None
        if (top is not None and prev_top is not None and top is not best
                and top.score >= config.BALL_INIT_MIN_SCORE
                and top.score - (best.score if best else 0.0) >= config.BALL_SWITCH_MARGIN
                and np.hypot(top.x - prev_top.x, top.y - prev_top.y) <= config.BALL_MAX_SPEED_PX):
            self.track = _Track(BallKalman(top.x, top.y))
            return (top.x, top.y), DETECTED

        if best is not None:
            self.track.kf.correct(best.x, best.y)
            self.track.missed = 0
            return tuple(self.track.kf.position), DETECTED

        self.track.missed += 1
        # Yeniden başlatma: iz bir süredir tahminle ilerliyorsa ve kapı dışında
        # güçlü + iki karedir tutarlı bir aday varsa, iz muhtemelen topu kaybetmiş
        # (ya da yanlış nesneye tutunmuştu) -> yeni adaydan yeniden başla.
        if self.track.missed >= config.BALL_REINIT_AFTER_MISSES:
            old = self.track
            self.track = None
            self._try_init(cands, prev=prev_cands)
            if self.track is not None:
                return tuple(self.track.kf.position), DETECTED
            self.track = old
        if self.track.missed > config.BALL_ONLINE_MAX_PREDICT_FRAMES:
            self.track = None
            return None, LOST
        return (float(pred[0]), float(pred[1])), PREDICTED

    def _try_init(self, cands: list[BallCandidate], prev: Optional[list[BallCandidate]] = None) -> None:
        prev = self._prev_cands if prev is None else prev
        for c in cands:   # puana göre sıralı
            if c.score < config.BALL_INIT_MIN_SCORE:
                break
            if any(np.hypot(c.x - p.x, c.y - p.y) <= config.BALL_MAX_SPEED_PX for p in prev):
                self.track = _Track(BallKalman(c.x, c.y))
                return


def _net_exempt(cs: list[BallCandidate], field_model) -> list[bool]:
    """Adaylar kale ağının içinde mi (ağdaki top golün kanıtı; elemelerden muaf)."""
    if field_model is None or not cs:
        return [False] * len(cs)
    from src.events.goal_detector import in_goal_net
    F = field_model.to_field(np.array([[c.x, c.y] for c in cs]))
    return list(in_goal_net(F[:, 0], F[:, 1]))


def suppress_static_offfield(candidates: dict[int, list[BallCandidate]],
                             field_model=None,
                             window: int | None = None,
                             radius_px: float | None = None,
                             min_presence: float | None = None) -> dict[int, list[BallCandidate]]:
    """
    Saha DIŞINDA uzun süre aynı yerde duran adayları siler (yedek toplar).

    Drone videosunda yan çizginin 2-4 m dışında top toplayıcının yanında
    duran yedek toplar gerçek birer toptur; dedektör onları doğru olarak
    "top" görür ve maç topu kaybolduğunda iz oraya atlıyordu. Maç topu saha
    dışına çıktığında (taç/aut) birkaç saniyede oyuna döner; yedek toplar ise
    dakikalarca yerinde durur. Saha İÇİNDEKİ adaylara dokunulmaz (duran maç
    topu: serbest vuruş, santra).

    Bir saha dışı aday, ±window karelik pencerenin en az `min_presence`
    oranında aynı yerde (radius_px içinde) başka bir saha dışı adayla
    birlikte görülüyorsa silinir.
    """
    import bisect
    from collections import defaultdict

    # ayarlar çağrı anında okunur (tanımda bağlanırsa ölçüm sırasında değiştirilemiyordu)
    window = config.BALL_STATIC_WINDOW_FRAMES if window is None else window
    radius_px = config.BALL_STATIC_RADIUS_PX if radius_px is None else radius_px
    min_presence = config.BALL_STATIC_MIN_PRESENCE if min_presence is None else min_presence
    R = radius_px
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    for f, cs in candidates.items():
        for c in cs:
            if not c.on_field:
                cells[(int(c.x // R), int(c.y // R))].append(f)
    for v in cells.values():
        v.sort()

    def presence(c: BallCandidate, f: int) -> float:
        cx, cy = int(c.x // R), int(c.y // R)
        frames = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                lst = cells.get((cx + dx, cy + dy))
                if lst:
                    lo = bisect.bisect_left(lst, f - window)
                    hi = bisect.bisect_right(lst, f + window)
                    frames.update(lst[lo:hi])
        return len(frames) / (2 * window + 1)

    out = {}
    for f, cs in candidates.items():
        net = _net_exempt([c for c in cs if not c.on_field], field_model)
        net_of = {id(c): n for c, n in zip([c for c in cs if not c.on_field], net)}
        # Ağdaki top dakikalarca durmaz ama gol sonrası birkaç saniye durur: muaf
        out[f] = [c for c in cs if c.on_field or net_of.get(id(c)) or presence(c, f) < min_presence]
    return out


def drop_static_in_net(candidates: dict[int, list[BallCandidate]], field_model, window: int,
                       min_presence: float, radius_px: float | None = None,
                       everywhere: bool = False) -> dict[int, list[BallCandidate]]:
    """
    Kale AĞININ İÇİNDE uzun süre aynı yerde duran adayları siler: ağda bırakılmış yedek top.
    suppress_static_offfield ağdaki adayları bilerek muaf tutar (gol topu ağda birkaç saniye durur; golün en
    güçlü kanıtı). Halı saha kamera 2'de yakın kalenin içinde BÜTÜN VİDEO boyunca yedek bir top duruyordu;
    "ağda top" kanıtı videonun son saniyesinde sahte GOL üretti. Gol topu ağda birkaç (en çok ~15) saniye
    kalıp alınır: ±window karelik (GENEL ±30 sn) pencerenin en az min_presence oranında aynı yerdeki ağ
    adayı yedek top sayılır.
    everywhere=True: ağ dışındaki BÜTÜN adaylara (saha içi dahil) uygulanır. Kamera 2'de yakın kalenin üst köşesindeki
    beyaz birleşim noktası karelerin %95'inde 0.80 puanlı "top" adayıydı (zemine izdüşümü saha içinde; saha içi
    sabit adaylar duran maç topu diye silinmiyordu) ve takip ona takılıyordu. Maç topu en çok ~30 sn durur.
    """
    import bisect
    from collections import defaultdict

    R = radius_px or config.BALL_STATIC_RADIUS_PX
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    in_net: set[int] = set()
    for f, cs in candidates.items():
        offs = [c for c in cs if not c.on_field]
        net_ids = {id(c) for c, n in zip(offs, _net_exempt(offs, field_model)) if n}
        for c in cs:
            if (id(c) in net_ids) != everywhere:
                in_net.add(id(c))
                cells[(int(c.x // R), int(c.y // R))].append(f)
    for v in cells.values():
        v.sort()
    f_lo, f_hi = (min(candidates), max(candidates)) if candidates else (0, 0)

    def presence(c: BallCandidate, f: int) -> float:
        cx, cy = int(c.x // R), int(c.y // R)
        frames = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                lst = cells.get((cx + dx, cy + dy))
                if lst:
                    frames.update(lst[bisect.bisect_left(lst, f - window):bisect.bisect_right(lst, f + window)])
        # pencerenin videonun içinde kalan kısmına göre (±60 sn pencere 3 dk'lık videonun başında / sonunda taşar;
        # tam genişliğe bölünce oran yapay düşük çıkıp direk köşesi süzgeçten kaçıyordu)
        return len(frames) / (min(f + window, f_hi) - max(f - window, f_lo) + 1)

    return {f: [c for c in cs if id(c) not in in_net or presence(c, f) < min_presence]
            for f, cs in candidates.items()}


def drop_hot_spots(candidates: dict[int, list[BallCandidate]], cell_px: float, max_frac: float):
    """
    Kalıcı gürültü bölgeleri ("sıcak nokta"): görüntü cell_px'lik hücrelere bölünür; videonun max_frac'ından
    fazla karesinde aday çıkan hücredeki adaylar silinir. Maç topu bir hücreden birkaç karede geçer; 30 sn
    dursa bile 3 dk'lık videonun %17'si. Halı saha kamera 2: yakın kalenin üst köşesi ve ağı çevresindeki
    40 x 40 px bölge HER karede ~3 gürültü lekesi üretiyordu (konumlar 10 px dağınık: "aynı yerde duran aday"
    kuralı yakalamıyordu) ve takip oraya takılıyordu.
    """
    from collections import defaultdict

    hits: dict[tuple[int, int], set] = defaultdict(set)
    for f, cs in candidates.items():
        for c in cs:
            hits[(int(c.x // cell_px), int(c.y // cell_px))].add(f)
    n = max(1, len(candidates))
    f_lo, f_hi = (min(candidates), max(candidates)) if candidates else (0, 0)
    span_all = max(1, f_hi - f_lo)
    # (a) çok sık aday çıkan hücre; (b) videonun BAŞINDAN SONUNA görülen kalıcı nesne (ağda bırakılmış yedek top:
    # kaleci önüne geçtiği için karelerin yalnız ~%28'inde, ama 0. saniyeden son saniyeye). Gol topu ağda
    # ancak golden sonra ve kısa süre görünür.
    hot = {k for k, v in hits.items()
           if len(v) / n > max_frac or (len(v) / n >= 0.1 and (max(v) - min(v)) / span_all >= 0.8)}
    return {f: [c for c in cs if (int(c.x // cell_px), int(c.y // cell_px)) not in hot] for f, cs in candidates.items()}


def drop_on_static_markings(candidates: dict[int, list[BallCandidate]], source) -> dict[int, list[BallCandidate]]:
    """
    Sabit saha işaretleri (çizgiler, penaltı ve orta noktaları) üzerindeki adayları siler.
    Drone'da sabitleme 1-2 px kayınca ince beyaz işaretler "hareketli" görünür; penaltı
    noktası beyaz, yuvarlak ve top boyutunda olduğundan top kaybolunca iz oraya
    atlıyordu. İşaretler arka plan görüntüsünde top-hat ile bulunur (oyuncu
    tespitindeki çizgi maskesiyle aynı yöntem).
    """
    import cv2

    from src.preprocessing.field_detection import line_mask

    s = source.scale
    bg = source.background()
    fm = source.field_model()
    roi = cv2.resize(fm.field_mask(margin_m=2.0), (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_NEAREST)
    marks = cv2.dilate(line_mask(bg, roi), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    h, w = marks.shape
    out = {}
    for f, cs in candidates.items():
        keep = []
        for c, net in zip(cs, _net_exempt(cs, fm)):
            x, y = int(c.x * s), int(c.y * s)
            # Kale ağı da beyaz ve sabit (işaret maskesinde); ağdaki top muaf
            if net or not (0 <= x < w and 0 <= y < h and marks[y, x]):
                keep.append(c)
        out[f] = keep
    return out


def drop_far_outside(candidates: dict[int, list[BallCandidate]], field_model,
                     margin_m: float = config.BALL_TRACK_OUTSIDE_MARGIN_M,
                     keep_net: bool = False) -> dict[int, list[BallCandidate]]:
    """
    Zemine izdüşümü sahanın `margin_m` metreden fazla dışında kalan adayları atar.
    Yan açıda uzak yan çizginin üstündeki gökyüzü/ağaç şeridindeki adaylar
    (havadaki top için eklenmişti) sallanan dallar, bulut ve kuşlar yüzünden çok
    sahte aday üretiyor; top bir oyuncunun elindeyken (kaleci, taç) iz bu
    adaylar arasında geziniyordu. Gerçek havadaki top çok nadiren yakalanıyordu.
    """
    out = {}
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    for f, cs in candidates.items():
        if not cs:
            out[f] = cs
            continue
        F = field_model.to_field(np.array([[c.x, c.y] for c in cs]))
        ok = (F[:, 0] > -margin_m) & (F[:, 0] < L + margin_m) & (F[:, 1] > -margin_m) & (F[:, 1] < W + margin_m)
        if keep_net:          # kale ağının içi (gol topu) pay dışında kalsa da korunur
            from src.events.goal_detector import in_goal_net
            ok |= in_goal_net(F[:, 0], F[:, 1])
        out[f] = [c for c, k in zip(cs, ok) if k]
    return out


def drop_goal_mouths(candidates: dict[int, list[BallCandidate]], field_model, front_m: float,
                     side_m: float) -> dict[int, list[BallCandidate]]:
    """
    Kale ağzı (kale çizgisinin front_m önünden gerisine, direklerin side_m dışına kadar) adayları silinir. Halı saha
    kamera 1'de takibin "top" dediği anların ~%40'ı yakın kalenin çerçevesi / ağı / arkasındaki tel örgüydü
    (kameraya en yakın, en bükülmüş bölge; ağ kayıt gürültüsüyle titriyor, arkasından insanlar geçiyor).
    Bedeli: top kale ağzından geçerken birkaç kare kaybolur (gol doğrulanmadığı için zaten gösterilmiyor).
    """
    L, W, g = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M, config.GOAL_WIDTH_M
    out = {}
    for f, cs in candidates.items():
        if not cs:
            out[f] = cs
            continue
        F = field_model.to_field(np.array([[c.x, c.y] for c in cs]))
        mouth = ((F[:, 0] < front_m) | (F[:, 0] > L - front_m)) & (np.abs(F[:, 1] - W / 2) < g / 2 + side_m)
        out[f] = [c for c, k in zip(cs, mouth) if not k]
    return out


def drop_small_near(candidates: dict[int, list[BallCandidate]], field_model, min_exp_px: float,
                    min_ratio: float) -> dict[int, list[BallCandidate]]:
    """
    Topun BÜYÜK görünmesi gereken yerde (beklenen çap >= min_exp_px, tam çöz.) beklenenin min_ratio'sundan küçük leke
    top olamaz. Halı saha kamera 2'de takibin "top" dediği anların yarısından fazlası kameraya yakın çim dokusuydu:
    çap 8-12 px, beklenen 18-27 px (boyut uyumu 0.18-0.26; gerçek toplar 0.58-0.96), ama boyut uyumunun puandaki
    ağırlığı küçük olduğundan yüksek puan alıyordu. Uzakta (top birkaç px) kural uygulanmaz.
    """
    out = {}
    for f, cs in candidates.items():
        if not cs:
            out[f] = cs
            continue
        E = field_model.image_px_per_m(np.array([[c.x, c.y] for c in cs])) * 0.22
        d = np.array([c.diameter for c in cs])
        bad = np.isfinite(E) & (E >= min_exp_px) & (d < min_ratio * E)
        out[f] = [c for c, b in zip(cs, bad) if not b]
    return out


def motion_support(candidates: dict[int, list[BallCandidate]], field_model, vmax_m: float = 1.4,
                   vmin_m: float = 0.04, tol_frac: float = 0.35, tol_min_px: float = 2.5) -> dict[int, np.ndarray]:
    """
    Yörünge doğrulaması (literatürdeki "trajectory-based" yaklaşım; Ren vd., aday bağlama): art arda üç karede
    a (t-1), b (t), c (t+1) adayları SABİT HIZLI düz bir çizgi oluşturuyorsa (c, 2b - a tahminine tol içinde) ve
    hareket ediyorsa (adım >= vmin_m, <= vmax_m metre / kare; piksel karşılığı görüntü-yatay ölçekten) üçü de
    bir "üçlüye" katılır. Aday başına destek = katıldığı üçlü sayısı / 3 (en çok 1): uzun düzgün bir yolun
    ortasındaki aday 3 üçlüye katılır. Duvar dibi, kale çerçevesi, ağ, çim parıltısı ya sabit ya rastgele
    zıplar: desteği 0. Halı saha kamera 1'de takibin "top" dediği 30 anın yalnız 1-3'ü gerçek toptu.
    """
    frames = sorted(candidates)
    pos = {f: np.array([[c.x, c.y] for c in candidates[f]], float).reshape(-1, 2) for f in frames}
    ppm = {}
    for f in frames:
        if len(pos[f]):
            v = field_model.image_px_per_m(pos[f])
            ppm[f] = np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 30.0)
    count = {f: np.zeros(len(pos[f])) for f in frames}
    fset = set(frames)
    for t in frames:
        a_f, c_f = t - 1, t + 1
        if a_f not in fset or c_f not in fset:
            continue
        A, B, C = pos[a_f], pos[t], pos[c_f]
        if not (len(A) and len(B) and len(C)):
            continue
        sB = ppm[t]
        d_ab = np.linalg.norm(B[None, :, :] - A[:, None, :], axis=2)          # (na, nb)
        ok = (d_ab >= vmin_m * sB[None, :]) & (d_ab <= vmax_m * sB[None, :])
        ia, ib = np.nonzero(ok)
        if not len(ia):
            continue
        P = 2 * B[ib] - A[ia]                                               # c tahmini
        d_pc = np.linalg.norm(C[None, :, :] - P[:, None, :], axis=2)         # (k, nc)
        tol = np.maximum(tol_min_px, tol_frac * d_ab[ia, ib])
        hit = d_pc <= tol[:, None]
        for j in np.nonzero(hit.any(axis=1))[0]:
            count[a_f][ia[j]] += 1
            count[t][ib[j]] += 1
            count[c_f][np.nonzero(hit[j])[0]] += 1
    return {f: np.minimum(1.0, count[f] / 3.0) for f in frames}


def apply_motion_support(candidates: dict[int, list[BallCandidate]], field_model, weight: float) -> dict:
    """Aday puanı = (1 - weight) x puan + weight x hareket desteği (yeni bir aday nesnesi; önbellek bozulmaz)."""
    from dataclasses import replace

    sup = motion_support(candidates, field_model)
    out = {}
    for f, cs in candidates.items():
        out[f] = [replace(c, score=float((1 - weight) * c.score + weight * s), features={**c.features, "motion": float(s)})
                  for c, s in zip(cs, sup[f])]
    return out


def suppress_on_players(candidates: dict[int, list[BallCandidate]], players: pd.DataFrame,
                        region: tuple[float, float] = config.BALL_PLAYER_SUPPRESS_REGION,
                        shrink: float = config.BALL_PLAYER_SUPPRESS_SHRINK) -> dict[int, list[BallCandidate]]:
    """
    Tespit edilen oyuncuların GÖVDESİ üzerindeki top adaylarını siler (Adım 6 -> 5).

    Beyaz formalı takımın forma/çorap/kafa parçaları topa çok benzer; en büyük
    hata kaynağı buydu (yan açıda yanlış karelerin çoğu). Oyuncu kutusunun
    üst `region` kısmı (ayaklar hariç — top sürülürken ayaktadır) ve yatayda
    kenarlardan `shrink` oranında daraltılmış bölge içindeki adaylar atılır.
    players: detect_video_players çıktısı (frame, left, top, w, h).
    """
    t0, t1 = region
    by_frame = {f: g[["left", "top", "w", "h"]].to_numpy() for f, g in players.groupby("frame")}
    out = {}
    for f, cs in candidates.items():
        boxes = by_frame.get(f)
        if boxes is None or not len(cs):
            out[f] = cs
            continue
        l, t, w, h = boxes.T
        x0, x1 = l + shrink * w, l + (1 - shrink) * w
        y0, y1 = t + t0 * h, t + t1 * h
        out[f] = [c for c in cs if not ((c.x >= x0) & (c.x <= x1) & (c.y >= y0) & (c.y <= y1)).any()]
    return out


def track_ball_online(candidates: dict[int, list[BallCandidate]]) -> pd.DataFrame:
    candidates = suppress_static_offfield(candidates)
    tr = OnlineBallTracker()
    rows = []
    for f in sorted(candidates):
        pos, status = tr.update(candidates[f])
        rows.append((f, *(pos if pos else (np.nan, np.nan)), status))
    return pd.DataFrame(rows, columns=["frame", "x", "y", "status"])


# ---------------------------------------------------------------------------
# 2) Çevrimdışı takip: dinamik programlama + Kalman/RTS yumuşatma
# ---------------------------------------------------------------------------
def select_ball_path(candidates: dict[int, list[BallCandidate]], field_model=None,
                     fps: Optional[float] = None, metric: bool = False,
                     camera=None) -> dict[int, tuple[float, float, int]]:
    """
    Tüm adaylar üzerinde en yüksek toplam puanlı top yolunu bulur.

    Düğüm = (kare, aday). Her düğümün ödülü  r = puan - BIAS.
    Kenar (i -> j), 1 <= k = kare_j - kare_i <= MAX_GAP ve hareket fiziksel
    olarak mümkünse (mesafe <= MAX_SPEED * k):
        maliyet = DIST_WEIGHT * (mesafe / k) + GAP_PENALTY * (k - 1)
    Zincir kırılıp başka bir yerden devam edilebilir (top uzun süre görünmez
    olabilir) ama bu JUMP_PENALTY ile cezalandırılır.

        best[j] = r_j + max( best[i] - maliyet(i, j)    (uyumlu i'ler),
                             en_iyi_toplam(kare_j - 1) - JUMP_PENALTY,
                             0 )                          (yeni başlangıç)

    Bu, bir DAG üzerinde en uzun yol problemidir; kareler sırayla işlendiği
    için O(kare * MAX_GAP * aday^2) sürede çözülür (Viterbi benzeri).

    Hız sınırı (top saniyede en fazla BALL_MAX_SPEED_MPS metre gidebilir):
      - metric=True  : mesafeler SAHA METRESİ ile ölçülür (drone: perspektif yok).
      - metric=False, field_model verilmiş: piksel mesafesi, ama sınır her
        noktanın YATAY ölçeğine (1 m kaç piksel) göre: uzak kenarda ~35 px/kare,
        yakın kenarda ~85 px/kare. Tam metre dönüşümü yan açıda derinlik yönünde
        çok gürültülü (uzak kenarda 1 px ~ 1 m); yatay ölçek ise kararlıdır.
      - field_model yok: sabit BALL_MAX_SPEED_PX.
    Sabit piksel sınırı perspektif yüzünden adil değildir: yan açıda uzak kenarda
    70 px ~6 m/kare (150 m/s); top görünmezken iz uzak nesnelere kayabiliyordu.

    Dönüş: {kare: (x, y, segment_no)} — aynı segment_no'lu tespitler arasında
    boşluklar Kalman ile doldurulabilir; farklı segmentler arası sıçramadır.
    """
    # DP ayarları kamera profilinden (yoksa config.py): kameraya özel eşik / cezalar gerçekten uygulansın
    # (önceden doğrudan config okunuyordu; cameras.py'deki BALL_DP_SCORE_BIAS hiç devreye girmiyordu)
    get = camera.get if camera is not None else (lambda k: getattr(config, k))
    frames = sorted(candidates)
    G = get("BALL_DP_MAX_GAP")
    pos = {f: np.array([[c.x, c.y] for c in candidates[f]], float).reshape(-1, 2) for f in frames}
    step_of = None     # düğüm başına izin verilen kare başı adım (kullanılan birimde)
    if metric and field_model is not None and fps:
        # Hareket kısıtı saha metresinde; ekrana yine piksel konumu döner
        mpos = {f: field_model.to_field(p) if len(p) else p for f, p in pos.items()}
        max_step, dist_w = config.BALL_MAX_SPEED_MPS / fps, get("BALL_DP_DIST_WEIGHT_M")
    else:
        mpos, max_step, dist_w = pos, config.BALL_MAX_SPEED_PX, get("BALL_DP_DIST_WEIGHT")
        if field_model is not None and fps and config.BALL_DP_PPM_GATING:
            v = config.BALL_MAX_SPEED_MPS * config.BALL_GATE_PPM_SLACK / fps
            step_of = {f: v * _horizontal_ppm(field_model, p) if len(p) else np.zeros(0) for f, p in pos.items()}
    # Model adaylarının puanı = model güveni (ölçeği klasik puandan farklı) -> kendi eşiği
    bias = get("BALL_YOLO_DP_SCORE_BIAS") if get("BALL_DETECTOR") == "yolo" else get("BALL_DP_SCORE_BIAS")
    reward = {f: np.array([c.score for c in candidates[f]], float) - bias for f in frames}
    # Kale AĞININ içindeki aday golün en güçlü kanıtıdır ama ağ örgüsü arkasında soluk / yarım görünür (puanı
    # düşük). Eşik yükseltilince DP ağdaki topu bırakıp sahadaki başka bir noktaya geçiyor, gol 2.3 sn geç
    # bulunuyordu (drone gol klibi, eşik .72-.76) -> ağdaki adayın ödülüne ek.
    bonus = config.BALL_DP_NET_BONUS
    if bonus and field_model is not None:
        from src.events.goal_detector import in_goal_net
        for f in frames:
            if len(pos[f]):
                F = mpos[f] if mpos is not pos else field_model.to_field(pos[f])
                reward[f] = reward[f] + bonus * in_goal_net(F[:, 0], F[:, 1])
    best: dict[int, np.ndarray] = {}
    back: dict[int, list[Optional[tuple[int, int, bool]]]] = {}   # (önceki kare, aday, sıçrama mı)
    best_upto = {-1: (0.0, None)}   # kare -> (en iyi toplam, (kare, aday)) bu kareye kadar
    prev_f = -1

    for f in frames:
        n = len(pos[f])
        b = np.full(n, -np.inf)
        bp: list[Optional[tuple[int, int, bool]]] = [None] * n
        # Yeni başlangıç veya sıçrama
        up_val, up_node = best_upto[prev_f]
        start_val = max(0.0, up_val - get("BALL_DP_JUMP_PENALTY"))
        start_bp = (up_node[0], up_node[1], True) if (up_node and up_val - get("BALL_DP_JUMP_PENALTY") > 0) else None
        b[:] = start_val
        bp = [start_bp] * n
        # Uyumlu önceki düğümlerden geçiş
        for k in range(1, G + 1):
            g = f - k
            if g not in best or len(best[g]) == 0 or n == 0:
                continue
            d = np.linalg.norm(mpos[f][:, None, :] - mpos[g][None, :, :], axis=2)  # (n, m)
            ok = d <= (max_step if step_of is None else step_of[g][None, :]) * k
            cost = dist_w * d / k + get("BALL_DP_GAP_PENALTY") * (k - 1)
            val = np.where(ok, best[g][None, :] - cost, -np.inf)
            arg = val.argmax(axis=1)
            v = val[np.arange(n), arg]
            better = v > b
            for j in np.where(better)[0]:
                b[j] = v[j]
                bp[j] = (g, int(arg[j]), False)
        b = b + reward[f]
        best[f], back[f] = b, bp

        # Bu kareye kadar en iyi toplam
        cur = best_upto[prev_f]
        if n and b.max() > cur[0]:
            cur = (float(b.max()), (f, int(b.argmax())))
        best_upto[f] = cur
        prev_f = f

    # Geri izleme
    path: list[tuple[int, int, bool]] = []
    node = best_upto[prev_f][1]
    while node is not None:
        f, j = node
        prev = back[f][j]
        path.append((f, j, prev[2] if prev else True))
        node = (prev[0], prev[1]) if prev else None
    path.reverse()

    out, seg = {}, -1
    for f, j, is_jump in path:
        if is_jump:
            seg += 1
        out[f] = (float(pos[f][j, 0]), float(pos[f][j, 1]), seg)
    return out


def _horizontal_ppm(field_model, pts_px: np.ndarray) -> np.ndarray:
    """Her görüntü noktasında zemin üzerinde 1 m'nin YATAY piksel karşılığı."""
    f = field_model.to_field(pts_px)
    m = 5.0
    f[:, 0] = np.clip(f[:, 0], -m, config.FIELD_LENGTH_M + m)
    f[:, 1] = np.clip(f[:, 1], -m, config.FIELD_WIDTH_M + m)
    a, b = field_model.to_image(f - [0.5, 0]), field_model.to_image(f + [0.5, 0])
    return np.linalg.norm(a - b, axis=1)


def _kalman_smooth(frames: np.ndarray, meas: dict[int, tuple[float, float]]) -> np.ndarray:
    """
    Bir segment için Kalman ileri filtre + Rauch-Tung-Striebel geri yumuşatma.
    frames: segmentin tüm kareleri (ardışık); meas: ölçüm olan kareler.
    Ölçüm olmayan karelerde konum, iki komşu ölçüm arasında fiziksel olarak
    tutarlı biçimde (sabit hız varsayımıyla) kestirilir.
    """
    f0 = int(frames[0])
    kf = BallKalman(*meas[f0])
    F = kf.kf.transitionMatrix.astype(float)
    xs_f, Ps_f, xs_p, Ps_p = [], [], [], []
    for i, f in enumerate(frames):
        if i > 0:
            kf.kf.predict()
        xs_p.append(kf.kf.statePre.astype(float).copy() if i > 0 else kf.kf.statePost.astype(float).copy())
        Ps_p.append(kf.kf.errorCovPre.astype(float).copy() if i > 0 else kf.kf.errorCovPost.astype(float).copy())
        if int(f) in meas and i > 0:
            kf.correct(*meas[int(f)])
        xs_f.append(kf.kf.statePost.astype(float).copy())
        Ps_f.append(kf.kf.errorCovPost.astype(float).copy())

    n = len(frames)
    xs = [None] * n
    xs[-1] = xs_f[-1]
    P_s = Ps_f[-1]
    for t in range(n - 2, -1, -1):
        C = Ps_f[t] @ F.T @ np.linalg.inv(Ps_p[t + 1])
        xs[t] = xs_f[t] + C @ (xs[t + 1] - xs_p[t + 1])
        P_s = Ps_f[t] + C @ (P_s - Ps_p[t + 1]) @ C.T
    return np.array([x[:2, 0] for x in xs])


def track_ball_offline(candidates: dict[int, list[BallCandidate]], field_model=None,
                       fps: Optional[float] = None, metric_gating: bool = False, camera=None) -> pd.DataFrame:
    """
    Dinamik programlama ile yol seçimi + segment içi Kalman/RTS doldurma.
    field_model + fps verilirse fiziksel olarak imkânsız segment sıçramaları
    ("ışınlanma") reddedilir ve segmentler arası kısa boşluklar doldurulur (önerilen).
    metric_gating: DP hız sınırı saha metresinde (drone: perspektif yok, işe yarıyor;
    yan açı: uzak kenardaki perspektif gürültüsü yüzünden piksel sınırı daha iyi).
    """
    candidates = suppress_static_offfield(candidates, field_model)
    frames_all = sorted(candidates)
    chosen = select_ball_path(candidates, field_model, fps, metric=metric_gating, camera=camera)
    out = pd.DataFrame({"frame": frames_all, "x": np.nan, "y": np.nan, "status": LOST})
    out = out.set_index("frame")

    by_seg: dict[int, dict[int, tuple[float, float]]] = {}
    for f, (x, y, seg) in chosen.items():
        by_seg.setdefault(seg, {})[f] = (x, y)
    segments = [by_seg[k] for k in sorted(by_seg)]
    if field_model is not None and fps:
        if config.BALL_SPLIT_GAP_FRAMES:
            segments = _split_at_gaps(segments, config.BALL_SPLIT_GAP_FRAMES)
        segments = _reject_teleports(segments, field_model, fps)

    prev_end = None
    for meas in segments:
        fs = sorted(meas)
        seg_frames = np.arange(fs[0], fs[-1] + 1)
        xy = _kalman_smooth(seg_frames, meas) if len(fs) > 1 else np.array([meas[fs[0]]])
        out.loc[seg_frames, ["x", "y"]] = xy
        out.loc[seg_frames, "status"] = PREDICTED
        out.loc[fs, "status"] = DETECTED
        out.loc[fs, ["x", "y"]] = np.array([meas[f] for f in fs])   # tespit karelerinde ölçümü koru
        # Segmentler arası kısa boşluk: top görünmüyor (oyuncunun elinde/ayağında)
        # ama fiziksel olarak iki uç arasında -> doğrusal ara değer (tahmin)
        if prev_end is not None and fps and fs[0] - prev_end[0] - 1 <= config.BALL_HOLD_MAX_SEC * fps:
            gap = np.arange(prev_end[0] + 1, fs[0])
            if len(gap):
                a, b = np.array(prev_end[1]), np.array(meas[fs[0]])
                t = ((gap - prev_end[0]) / (fs[0] - prev_end[0]))[:, None]
                out.loc[gap, ["x", "y"]] = a + t * (b - a)
                out.loc[gap, "status"] = PREDICTED
        prev_end = (fs[-1], meas[fs[-1]])
    return out.reset_index()


def _split_at_gaps(segments: list[dict[int, tuple[float, float]]], gap: int):
    """
    DP zincirini, `gap` kareden uzun tespitsiz boşluklardan alt parçalara böler.
    Böylece ışınlanma kontrolü zincir içindeki sıçramalara da uygulanır: top bir
    oyuncunun elindeyken (kaleci, taç) zincir birkaç kare "tahmin" ile ilerleyip
    sahanın öbür ucundaki bir lekeden devam edebiliyordu.
    """
    out = []
    for meas in segments:
        fs = sorted(meas)
        cur = {fs[0]: meas[fs[0]]}
        for a, b in zip(fs, fs[1:]):
            if b - a > gap:
                out.append(cur)
                cur = {}
            cur[b] = meas[b]
        out.append(cur)
    return out


def _reject_teleports(segments: list[dict[int, tuple[float, float]]], field_model, fps: float):
    """
    "Işınlanma" kontrolü: top bir yerde kaybolup kısa süre sonra fiziksel olarak
    ulaşamayacağı uzaklıkta yeniden "görülüyorsa" bu yeni segment büyük olasılıkla
    başka bir nesnedir (oyuncu forması, yedek top) -> reddedilir.
      ulaşılabilir:  mesafe(m) <= JUMP_SPEED * süre + SLACK
    Uzun (>= BALL_TRUST_SEGMENT_SEC) segmentler her durumda kabul edilir; aksi
    halde bir yanlış segment sonraki tüm doğru segmentleri engelleyebilirdi.
    Saha koordinatı kırpılır: havadaki topun zemine izdüşümü uçmasın.
    """
    def to_m(xy):
        p = field_model.to_field(np.array([xy]))[0]
        return np.clip(p, [-5, -5], [config.FIELD_LENGTH_M + 5, config.FIELD_WIDTH_M + 5])

    kept, last = [], None     # last: (son kare, saha konumu)
    trust = config.BALL_TRUST_SEGMENT_SEC * fps
    for meas in segments:
        fs = sorted(meas)
        start = to_m(meas[fs[0]])
        if last is not None and len(fs) < trust:
            dt = (fs[0] - last[0]) / fps
            if np.linalg.norm(start - last[1]) > config.BALL_JUMP_SPEED_MPS * dt + config.BALL_JUMP_SLACK_M:
                continue
        kept.append(meas)
        last = (fs[-1], to_m(meas[fs[-1]]))
    return kept


def ball_candidates_for(source) -> dict[int, list[BallCandidate]]:
    """
    Videonun top adayları; kamera ayarı açıksa (yan açı) oyuncu gövdesi
    üzerindekiler Adım 6 oyuncu tespitiyle elenmiş olarak.
    """
    from src.detection.ball_detector import detect_video_candidates
    from src.detection.player_detector import detect_video_players

    from src.detection.ball_detector import cap_candidates

    cands = None
    if source.camera.get("BALL_DETECTOR") == "yolo":
        # derin öğrenme adayları (ince ayarlı YOLO); aşağıdaki süzgeçler ve DP aynen uygulanır
        from src.detection.yolo_detector import ball_candidates, available
        why = available(source)
        if why is None:
            cands = ball_candidates(source)
        else:
            print(f"  [uyarı] YOLO top modeli kullanılamıyor ({why}); klasik top adaylarına dönülüyor")
            import dataclasses
            source.camera = dataclasses.replace(source.camera, overrides={**source.camera.overrides, "BALL_DETECTOR": "klasik"})
    if cands is None:
        cands = detect_video_candidates(source)
    cands = cap_candidates(cands, source.camera.get("BALL_MAX_CANDIDATES"), source.field_model())
    if source.camera.get("BALL_DROP_ON_MARKINGS"):
        cands = drop_on_static_markings(cands, source)
    if source.camera.get("BALL_DROP_FAR_OUTSIDE"):
        # ağın içi korunmaz: halı saha kalesi sığ (gol topu çizginin <= 1-1.5 m gerisinde, pay içinde); yakın
        # kalenin ağı ve arkasındaki tel örgüdeki insanlar "ağdaki aday" istisnasıyla takibi kirletiyordu
        cands = drop_far_outside(cands, source.field_model(), source.camera.get("BALL_TRACK_OUTSIDE_MARGIN_M"))
    if source.camera.get("BALL_SUPPRESS_ON_PLAYERS"):
        cands = suppress_on_players(cands, detect_video_players(source))
    if source.camera.get("BALL_NET_STATIC_WINDOW_FRAMES"):
        w = source.camera.get("BALL_NET_STATIC_WINDOW_FRAMES")
        cands = drop_static_in_net(cands, source.field_model(), w, source.camera.get("BALL_NET_STATIC_MIN_PRESENCE"))
        # ağ dışı (saha içi dahil) çok uzun süre aynı yerde duran aday: kale direği köşesi, sabit parlama
        cands = drop_static_in_net(cands, source.field_model(), w, source.camera.get("BALL_LONG_STATIC_MIN_PRESENCE"),
                                   everywhere=True)
    if source.camera.get("BALL_HOTSPOT_MAX_FRAC"):
        cands = drop_hot_spots(cands, source.camera.get("BALL_HOTSPOT_CELL_PX"), source.camera.get("BALL_HOTSPOT_MAX_FRAC"))
    if source.camera.get("BALL_NEAR_MIN_SIZE"):
        cands = drop_small_near(cands, source.field_model(), *source.camera.get("BALL_NEAR_MIN_SIZE"))
    if source.camera.get("BALL_DROP_GOAL_MOUTH_M"):
        cands = drop_goal_mouths(cands, source.field_model(), *source.camera.get("BALL_DROP_GOAL_MOUTH_M"))
    if source.camera.get("BALL_MOTION_WEIGHT"):
        cands = apply_motion_support(cands, source.field_model(), source.camera.get("BALL_MOTION_WEIGHT"))
    return cands


def track_ball(source, player_tracks: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Tam top takibi (önerilen yol): adaylar -> oyuncu elemesi -> çevrimdışı DP +
    Kalman -> "top bu oyuncuda" (oyuncu takibi verilirse) -> tutarsız
    sıçramaların "belirsiz" işaretlenmesi.
    """
    fm, fps = source.field_model(), source.fps
    cands = ball_candidates_for(source)
    track = track_ball_offline(cands, fm, fps, source.camera.get("BALL_DP_METRIC_GATING"), source.camera)
    for _ in range(config.BALL_OFFFIELD_ITERS):
        bad = long_offfield_runs(track, fm, fps, source.camera.get("BALL_OFFFIELD_M"), source.camera.get("BALL_AIR_MAX_SEC"))
        if not bad:
            break
        cands = drop_near_track(cands, track, bad)
        track = track_ball_offline(cands, fm, fps, source.camera.get("BALL_DP_METRIC_GATING"), source.camera)
    if config.BALL_DESPIKE_WINDOW_SEC:
        track = despike(track, fm, fps)
    if player_tracks is not None and len(player_tracks):
        track = apply_possession(track, player_tracks)
    return mark_uncertain(track, fm, fps)


def despike(track: pd.DataFrame, field_model, fps: float,
            window_sec: float = None, min_m: float = None, k_mad: float = None) -> pd.DataFrame:
    """
    Sivri uç temizleme (Hampel filtresi): top oyuncunun ayağına karışıp görünmez olunca
    DP birkaç kareliğine sahte bir adaya (başka oyuncunun çorabı / forması) atlayıp geri
    dönüyordu (dev: yanlış "görüldü" koşularının ortancası 2 kare). Gerçek top birkaç karede
    metrelerce gidip aynı yere dönemez. Her görülen karenin konumu, ±window içindeki görülen
    karelerin ORTANCASIYLA karşılaştırılır (doğrusal harekette ortanca ~ kendisi; kısa sıçramayı
    ortanca görmez). Sapma > max(min_m, k_mad * MAD) ise kare atılır; iki yanındaki güvenilir
    tespitler arasında doğrusal doldurulur (tahmin) — top bir oyuncudaysa apply_possession
    sonra oyuncuyla taşır. Mesafeler noktanın yatay ölçeğiyle metreye çevrilir.
    """
    window_sec = config.BALL_DESPIKE_WINDOW_SEC if window_sec is None else window_sec
    min_m = config.BALL_DESPIKE_MIN_M if min_m is None else min_m
    k_mad = config.BALL_DESPIKE_K_MAD if k_mad is None else k_mad
    t = track.copy()
    det = t.index[t.status == DETECTED].to_numpy()
    if len(det) < 5:
        return t
    xy = t.loc[det, ["x", "y"]].to_numpy(float)
    fr = t.loc[det, "frame"].to_numpy()
    ppm = np.maximum(_horizontal_ppm(field_model, xy), 1e-3)
    w = max(2, int(window_sec * fps))
    bad = np.zeros(len(det), bool)
    lo = hi = 0
    for i in range(len(det)):
        while fr[lo] < fr[i] - w:
            lo += 1
        while hi < len(det) and fr[hi] <= fr[i] + w:
            hi += 1
        nb = np.r_[lo:i, i + 1:hi]
        if len(nb) < 4:
            continue
        med = np.median(xy[nb], axis=0)
        dev = np.hypot(*(xy[nb] - med).T)
        mad = np.median(dev)
        d = np.hypot(*(xy[i] - med))
        if d / ppm[i] > min_m and d > k_mad * max(mad, 1e-6):
            bad[i] = True
    if not bad.any():
        return t
    t.loc[det[bad], "status"] = PREDICTED
    good = t.status == DETECTED
    gx = t.loc[good, "x"]
    gy = t.loc[good, "y"]
    gf = t.loc[good, "frame"].to_numpy()
    for idx in det[bad]:
        f = t.at[idx, "frame"]
        j = np.searchsorted(gf, f)
        if 0 < j < len(gf) and gf[j] - gf[j - 1] <= config.BALL_HOLD_MAX_SEC * fps:
            a, b = j - 1, j
            u = (f - gf[a]) / (gf[b] - gf[a])
            t.at[idx, "x"] = gx.iloc[a] + u * (gx.iloc[b] - gx.iloc[a])
            t.at[idx, "y"] = gy.iloc[a] + u * (gy.iloc[b] - gy.iloc[a])
        else:
            t.at[idx, "x"] = t.at[idx, "y"] = np.nan
            t.at[idx, "status"] = LOST
    return t


def long_offfield_runs(track: pd.DataFrame, field_model, fps: float,
                       out_m: float = config.BALL_OFFFIELD_M,
                       max_sec: float = config.BALL_AIR_MAX_SEC) -> list[int]:
    """
    İz, sahanın `out_m` metreden fazla DIŞINDA `max_sec` saniyeden uzun kalıyorsa o
    kareler (tespit edilenler). Havaya dikilen top da zemine izdüşümünde saha dışında
    görünür ama en fazla 2-3 sn havada kalır; saniyelerce dışarıda kalan iz, sahanın
    arkasındaki yürüyen biri / nesnedir. (Yan açı gol klibinde gol anında iz, kalenin
    arkasındaki ağaçlarda yürüyen birine kilitlenmişti; top ağda görünür durumdaydı.)
    Ara verilen kısa boşluklar (<= 0.5 sn) aynı koşu sayılır.
    """
    t = track[track.status == DETECTED]
    if t.empty:
        return []
    F = field_model.to_field(t[["x", "y"]].to_numpy())
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    dx = np.maximum.reduce([-F[:, 0], F[:, 0] - L, np.zeros(len(F))])
    dy = np.maximum.reduce([-F[:, 1], F[:, 1] - W, np.zeros(len(F))])
    far = t.frame.to_numpy()[np.hypot(dx, dy) > out_m]
    bad, run = [], []
    for f in far:
        if run and f - run[-1] > 0.5 * fps:
            if run[-1] - run[0] > max_sec * fps:
                bad += run
            run = []
        run.append(int(f))
    if run and run[-1] - run[0] > max_sec * fps:
        bad += run
    return bad


def drop_near_track(candidates: dict[int, list[BallCandidate]], track: pd.DataFrame, frames: list[int],
                    radius_px: float = 30.0) -> dict[int, list[BallCandidate]]:
    """Verilen karelerde izin seçtiği konumun yakınındaki adayları çıkarır (yol yeniden seçilsin)."""
    pos = track.set_index("frame")[["x", "y"]]
    out = dict(candidates)
    for f in frames:
        if f not in out or f not in pos.index:
            continue
        x, y = pos.loc[f]
        out[f] = [c for c in out[f] if np.hypot(c.x - x, c.y - y) > radius_px]
    return out


def apply_possession(track: pd.DataFrame, player_tracks: pd.DataFrame,
                     attach: float = config.BALL_POSSESSION_ATTACH,
                     keep: float = config.BALL_POSSESSION_KEEP) -> pd.DataFrame:
    """
    "Top bu oyuncuda" mantığı (Adım 7 oyuncu takibiyle).

    İki güvenilir tespit arasındaki boşlukta (top görünmüyor): boşluğun
    başında topa en yakın takip edilen oyuncu (<= attach oyuncu boyu) topu
    almış sayılır. Boşluğun sonunda top yine o oyuncunun yanında
    (<= keep boy) görünüyorsa top boşluk boyunca o oyuncuyla birlikte
    hareket ettirilir (oyuncu-top arası fark iki uç arasında ara değerlenir).
    Top başka bir yerde çıkıyorsa (pas) dokunulmaz.
    Ölçüldü: bu karelerde doğru tahmin yan açıda %57 -> %64, drone'da %67 -> %79.
    """
    t = track.set_index("frame").copy()
    by_frame = {f: g for f, g in player_tracks.groupby("frame")}
    by_id = {pid: g.set_index("frame") for pid, g in player_tracks.groupby("player_id")}
    good = t.index[t.status == DETECTED].to_numpy()
    for fa, fb in zip(good[:-1], good[1:]):
        if fb - fa < 2 or fa not in by_frame:
            continue
        g = by_frame[fa]
        pa = t.loc[fa, ["x", "y"]].to_numpy(float)
        d = (np.hypot(g.x - pa[0], g.y - pa[1]) / g.h).to_numpy()
        i = int(np.argmin(d))
        if d[i] > attach:
            continue
        P = by_id[int(g.player_id.iloc[i])]
        if fa not in P.index or fb not in P.index:
            continue
        pb = t.loc[fb, ["x", "y"]].to_numpy(float)
        if np.hypot(*(P.loc[fb, ["x", "y"]].to_numpy(float) - pb)) / P.loc[fb, "h"] > keep:
            continue
        off_a = pa - P.loc[fa, ["x", "y"]].to_numpy(float)
        off_b = pb - P.loc[fb, ["x", "y"]].to_numpy(float)
        for f in range(fa + 1, fb):
            if f in P.index:
                w = (f - fa) / (fb - fa)
                t.loc[f, ["x", "y"]] = P.loc[f, ["x", "y"]].to_numpy(float) + (1 - w) * off_a + w * off_b
                t.loc[f, "status"] = HELD
    return t.reset_index()


def mark_uncertain(track: pd.DataFrame, field_model, fps: float,
                   window: int = config.BALL_UNCERTAIN_WINDOW_FRAMES,
                   max_speed_mps: float = config.BALL_UNCERTAIN_SPEED_MPS) -> pd.DataFrame:
    """
    Güven kontrolü: izin ±window kare içinde topun fiziksel olarak yapamayacağı
    bir sıçrama (kare başına yer değiştirme / o noktadaki yatay ölçek > hız
    sınırı) yaptığı kareleri UNCERTAIN yapar. Gerçek top düzgün bir yol çizer;
    iz top yokken sahte adaylar (dal, bulut, forma) arasında gezinirken ise
    zıplar. Ölçüldü (±3 kare, 35 m/s): yan açıda yanlış konumların %45'i,
    doğruların %9'u; drone'da yanlışların %13'ü, doğruların %1.6'sı işaretlenir.
    """
    t = track.copy()
    have = t.x.notna().to_numpy()
    ppm = np.full(len(t), np.nan)
    if have.any():
        ppm[have] = _horizontal_ppm(field_model, t.loc[have, ["x", "y"]].to_numpy())
    speed = np.hypot(t.x.diff(), t.y.diff()) / ppm * fps
    worst = speed.rolling(2 * window + 1, center=True, min_periods=1).max()
    bad = (worst > max_speed_mps) & (t.status != LOST)
    t.loc[bad, "status"] = UNCERTAIN
    return t


def add_field_coordinates(track: pd.DataFrame, field_model) -> pd.DataFrame:
    """
    Saha koordinatı (metre) sütunları ekler. Top havadayken bu değerler
    geçersizdir (homografi zemin düzlemi içindir) — `on_field` bunu kabaca
    işaretler.
    """
    track = track.copy()
    ok = track.x.notna()
    f = field_model.to_field(track.loc[ok, ["x", "y"]].to_numpy())
    track.loc[ok, "field_x"] = f[:, 0]
    track.loc[ok, "field_y"] = f[:, 1]
    m = 5.0
    track["on_field"] = (ok & track.field_x.between(-m, config.FIELD_LENGTH_M + m)
                         & track.field_y.between(-m, config.FIELD_WIDTH_M + m))
    return track
