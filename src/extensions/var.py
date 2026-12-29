"""
VAR modülü: çizgi kararı ve ofsayt çizgisi (seçilen bir anda).

    python -m src.extensions.var --camera drone --gol --t 82.2          # tek an, resim açılır
    python -m src.extensions.var --camera wide --t 71.0 --takim 1       # ofsayt: hücum eden takım 1
    python -m src.extensions.var --degerlendir                           # GT ile doğruluk
Demo içinde: v tuşu o anki kare için VAR penceresi açar.

1) ÇİZGİ KARARI (top oyun dışına tamamen çıktı mı?)
   Kural: top, çizginin DIŞ kenarını TAMAMEN geçtiyse dışarıdadır; çizgi sahaya aittir.
     pay = (topun zemine değdiği noktanın dış kenara uzaklığı) - top yarıçapı (11 cm)
     pay > 0 -> dışarıda
   Homografi hatası (yan açı ~47 cm, drone ~5 cm) top yarıçapından büyük olabildiği
   için ölçüm görüntünün KENDİSİNDE yapılır:
     a. Top: yakın kesitte beyaz (düşük doygunluk, çimden parlak) leke -> ağırlık merkezi
        ve eşdeğer yarıçap (alan = pi r^2). Zemine değme noktası: yan açıda merkezin bir
        yarıçap altı, tepeden bakışta merkezin kendisi.
     b. Çizgi: homografinin gösterdiği yerin çevresinde, çizgiye dik profillerde beyaz
        piksellerin parlaklık ağırlıklı merkezi -> noktalara sağlam (Huber) doğru uydurma
        (cv2.fitLine). Topun üstündeki noktalar hariç (top çizgiyi örtebilir).
     c. Piksel -> metre: homografiden o noktadaki "çizgiye dik 1 m kaç piksel".
   Hata payı (1 sigma, karelerin toplamının karekökü): top merkezi (0.5 px + yarıçapın
   %25'i), hareket bulanıklığı (kare başına yer değiştirmenin yarısı), çizgi uydurma
   artığı, ölçek hatası (%3), çizgi genişliği belirsizliği (2 cm).
   Karar: pay > 2 sigma DIŞARIDA, pay < -2 sigma İÇERİDE, arası KARAR VERİLEMEZ.

2) OFSAYT ÇİZGİSİ
   Savunan takımın kendi kale çizgisine göre sondan İKİNCİ oyuncusu (kaleci dahil) ve
   top: hücumcu ikisinden de kale çizgisine yakınsa (ve rakip yarı sahadaysa) ofsayt
   pozisyonunda. Oyuncu konum belirsizliği kameraya göre (VAR_PLAYER_SIGMA_M); iki
   oyuncunun farkı için sigma * sqrt(2). Aynı üçlü karar.
   Sınır: pas anını sistem bilmez; kullanıcı pas anını seçer (gerçek VAR'da da öyle).
   Oyuncunun konumu ayağının zemin noktasıdır; kural vücudun en öndeki (kol hariç)
   parçasını esas alır -> sonuç "ayak hizası" kararıdır.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config
from src.detection.player_detector import TEAM_OTHER
from src.events.goal_detector import in_goal_net

BALL_R_M = 0.11
LINE_W_M = 0.12
LINE_SEG_M = 4.0              # çizgi bu kadar uzunlukta bir parçadan (topun iki yanı) uydurulur
SCALE_ERR = 0.03
LINE_W_ERR_M = 0.02
Z_DECIDE = 2.0
NEAR_AFTER_SEC, NEAR_BEFORE_SEC = 3.0, 1.0   # basılan anda top görülmüyorsa aranacak aralık
RELEVANT_M = 5.0              # ofsayt çizgisine bundan uzak (gerideki) hücumcular gösterilmez
VERDICTS = ("İÇERİDE", "KARAR VERİLEMEZ", "DIŞARIDA")


def _boundaries():
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    return {"y0": (np.array([0.0, 0.0]), np.array([L, 0.0]), np.array([0.0, -1.0])),
            "yW": (np.array([0.0, W]), np.array([L, W]), np.array([0.0, 1.0])),
            "x0": (np.array([0.0, 0.0]), np.array([0.0, W]), np.array([-1.0, 0.0])),
            "xL": (np.array([L, 0.0]), np.array([L, W]), np.array([1.0, 0.0]))}


LINE_NAMES = {"y0": "yan çizgi", "yW": "yan çizgi", "x0": "kale çizgisi", "xL": "kale çizgisi"}


@dataclass
class LineCheck:
    line: str
    margin_m: float               # > 0 dışarıda
    sigma_m: float
    verdict: str
    ball_px: np.ndarray
    ball_r_px: float
    contact_px: np.ndarray
    line_p: np.ndarray            # görüntüde çizgi merkezi: nokta + yön
    line_d: np.ndarray
    out_n: np.ndarray             # görüntüde dışarı yönü (birim)
    ppm: float
    line_measured: bool
    notes: list = field(default_factory=list)
    size_ratio: float = float("nan")      # görünen yarıçap / o noktada yerdeki topun beklenen yarıçapı
    contact_field: np.ndarray | None = None   # topun zemine değdiği nokta, saha (m)


def _verdict(margin: float, sigma: float) -> str:
    if margin > Z_DECIDE * sigma:
        return VERDICTS[2]
    if margin < -Z_DECIDE * sigma:
        return VERDICTS[0]
    return VERDICTS[1]


def _white(img: np.ndarray) -> np.ndarray:
    """Beyaz: düşük doygunluk ve yerel çimden belirgin parlak."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    local = cv2.medianBlur(hsv[:, :, 2], 31).astype(np.float32)
    return (hsv[:, :, 1] < 90) & (v > local + 20), v


def refine_ball(img: np.ndarray, approx: np.ndarray, r_exp: float,
                line: tuple | None = None) -> tuple[np.ndarray, float, bool]:
    """
    Yakın kesitte topun ağırlık merkezi ve eşdeğer yarıçapı (tam çözünürlük piksel).
    line = (nokta, yön, yarı genişlik px): boyalı çizgi şeridindeki beyaz pikseller top
    aranırken dışlanır (top çizginin üstündeyken çizgi parçası "top" sanılıyordu).
    """
    R = int(max(12, 4 * r_exp))
    x0, y0 = int(approx[0]) - R, int(approx[1]) - R
    H, W = img.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + 2 * R), min(H, y0 + 2 * R)
    if xb - xa < 5 or yb - ya < 5:
        return approx, r_exp, False
    white, _ = _white(img[ya:yb, xa:xb])
    if line is not None:
        lp, ld, hw = line
        yy, xx = np.mgrid[ya:yb, xa:xb]
        dist = np.abs((xx - lp[0]) * (-ld[1]) + (yy - lp[1]) * ld[0])
        white &= dist > hw
    n, lab, st, cen = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    best, bd = None, 1e9
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 3 or st[k, cv2.CC_STAT_AREA] > 12 * np.pi * r_exp ** 2:
            continue
        c = cen[k] + [xa, ya]
        d = np.linalg.norm(c - approx)
        if d < bd and d <= 2.5 * max(r_exp, 3):
            best, bd = k, d
    if best is None:
        return approx, r_exp, False
    return cen[best] + [xa, ya], float(np.sqrt(st[best, cv2.CC_STAT_AREA] / np.pi)), True


def _ppm_along(model, p: np.ndarray, n: np.ndarray, step: float = 0.25) -> float:
    a, b = model.to_image(np.array([p, p + step * n]))
    return float(np.linalg.norm(b - a) / step)


def refine_line(img: np.ndarray, model, line: str, foot: np.ndarray, ppm: float,
                avoid_px: np.ndarray, avoid_r: float) -> tuple[np.ndarray, np.ndarray, float, int, bool]:
    """
    Görüntüde boyalı çizginin merkez doğrusu. Dönüş: (nokta, yön, artık_px, nokta_sayısı, ölçüldü_mü).
    Ölçülemezse homografinin izdüşümü döner.
    """
    p0, p1, nrm = _boundaries()[line]
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    ss = np.linspace(-LINE_SEG_M / 2, LINE_SEG_M / 2, 40)
    field_pts = foot + ss[:, None] * t
    proj = model.to_image(field_pts)
    a, b = proj[0], proj[-1]
    d_img = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    n_img = np.array([-d_img[1], d_img[0]])
    band = max(6.0, 0.6 * ppm)
    H, W = img.shape[:2]
    x_lo, x_hi = int(max(0, min(a[0], b[0]) - band - 5)), int(min(W, max(a[0], b[0]) + band + 5))
    y_lo, y_hi = int(max(0, min(a[1], b[1]) - band - 5)), int(min(H, max(a[1], b[1]) + band + 5))
    if x_hi - x_lo < 5 or y_hi - y_lo < 5:
        return a, d_img, np.nan, 0, False
    white, v = _white(img[y_lo:y_hi, x_lo:x_hi])
    pts = []
    offs = np.arange(-band, band + 0.5, 0.5)
    for q in proj:
        if np.linalg.norm(q - avoid_px) < 2.5 * avoid_r + 3:
            continue
        s = q[None] + offs[:, None] * n_img[None] - [x_lo, y_lo]
        xi, yi = np.round(s[:, 0]).astype(int), np.round(s[:, 1]).astype(int)
        ok = (xi >= 0) & (yi >= 0) & (xi < white.shape[1]) & (yi < white.shape[0])
        if ok.sum() < 5:
            continue
        w = np.zeros(len(offs))
        w[ok] = white[yi[ok], xi[ok]] * v[yi[ok], xi[ok]]
        if w.sum() <= 0:
            continue
        pts.append(q + (w @ offs / w.sum()) * n_img)
    if len(pts) < 10:
        return a, d_img, np.nan, len(pts), False
    P = np.array(pts, np.float32)
    vx, vy, x0, y0 = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    d = np.array([vx, vy])
    p = np.array([x0, y0])
    res = np.abs((P - p) @ np.array([-d[1], d[0]]))
    return p, d, float(np.std(res)), len(pts), True


def line_check(img: np.ndarray, model, ball_px: np.ndarray, top_view: bool,
               ball_step_px: float = 0.0, line: str | None = None, decisive: bool = True) -> LineCheck:
    """img: TAM çözünürlük kare (drone'da sabitlenmiş). ball_px: takipteki top konumu."""
    # beklenen yarıçap: homografiden 11 cm
    f0 = model.to_field(ball_px[None])[0]
    a, b = model.to_image(np.array([f0 - [BALL_R_M, 0], f0 + [BALL_R_M, 0]]))
    r_exp = max(1.5, 0.5 * float(np.linalg.norm(a - b)))
    # 1) kaba top konumuyla çizgi (topun üstü hariç), 2) çizgi şeridi dışlanarak top
    c0 = np.asarray(ball_px, float)
    contact0 = c0 if top_view else c0 + [0.0, r_exp]
    fc = model.to_field(contact0[None])[0]
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    dist = {"y0": abs(fc[1]), "yW": abs(fc[1] - W), "x0": abs(fc[0]), "xL": abs(fc[0] - L)}
    line = line or min(dist, key=dist.get)
    p0, p1, nrm = _boundaries()[line]
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    foot = p0 + np.clip((fc - p0) @ t, 0, np.linalg.norm(p1 - p0)) * t
    ppm = _ppm_along(model, foot, nrm)
    lp, ld, resid, npts, measured = refine_line(img, model, line, foot, ppm, c0, r_exp)
    c, r, ok_ball = refine_ball(img, c0, r_exp, (lp, ld, 0.6 * LINE_W_M * ppm + 1) if measured else None)
    contact = c if top_view else c + [0.0, r]
    # dışarı yönü görüntüde
    q0, q1 = model.to_image(np.array([foot, foot + 0.5 * nrm]))
    n_img = np.array([-ld[1], ld[0]])
    if (q1 - q0) @ n_img < 0:
        n_img = -n_img
    # Piksel -> metre: sahadaki dik 1 m'nin görüntüde ÇİZGİYE DİK bileşeni. Yatık bakışta (yan
    # kameradan uzak kale çizgisi) sahadaki dik yön görüntüde neredeyse çizgi boyunca uzanır:
    # 1 m çizgiye dik yönde çok az piksel tutar. İlk sürüm dik yönün tüm uzunluğunu (19 px/m)
    # kullanıyordu; ağın 2 m içindeki topu "içeride" buluyordu.
    ppm_raw = ppm
    ppm = max(abs(float((q1 - q0) @ n_img)) / 0.5, 1e-3)
    s_px = float((contact - lp) @ n_img)                     # çizgi MERKEZİNE işaretli uzaklık
    d_center = s_px / ppm
    margin = d_center - LINE_W_M / 2 - BALL_R_M
    # hareket bulanıklığı: deklanşör karenin tamamı boyunca açık değil (~1/4) -> yer değiştirmenin çeyreği
    sig_ball = (0.5 + 0.25 * r + 0.25 * ball_step_px) / ppm
    if ppm < 0.5 * ppm_raw:
        notes_geo = f"yatik bakis: sahada 1 m cizgiye dik yonde sadece {ppm:.1f} px"
    else:
        notes_geo = None
    sig_line = ((resid / np.sqrt(max(npts, 1)) + 0.5) / ppm) if measured else model.reprojection_error_m
    sigma = float(np.sqrt(sig_ball ** 2 + sig_line ** 2 + (SCALE_ERR * abs(d_center)) ** 2 + LINE_W_ERR_M ** 2))
    notes = [notes_geo] if notes_geo else []
    # Görünen boyut / zemindeki beklenen boyut (tanı amaçlı; değerlendirme tablosuna yazılır)
    fcon = model.to_field(contact[None])[0]
    a2, b2 = model.to_image(np.array([fcon - [BALL_R_M, 0], fcon + [BALL_R_M, 0]]))
    r_ground = max(0.5, 0.5 * float(np.linalg.norm(a2 - b2)))
    size_ratio = r / r_ground if ok_ball else float("nan")
    verdict = _verdict(margin, sigma)
    if not decisive:
        # Tek YAN kamera: çizgi yakınındaki top çoğu zaman havada / elde (taç) ve yüksekliği tek
        # görüntüden bilinemez; zemin izdüşümü metrelerce kayar. GT değerlendirmesi: top doğru
        # verilse bile kesin kararların %35'i doğru, pay hatası medyan 5 m. Görünen boyutla
        # "yerde mi" ayrımı denendi (yakın kesit yarıçapı, aday kutusu): ayırmadı.
        verdict = VERDICTS[1]
        notes.insert(0, "tek yan kamera: topun yuksekligi bilinmiyor, kesin karar verilmez")
    if not ok_ball:
        notes.append("top yakın kesitte ayrı bir leke olarak bulunamadı: takip konumu kullanıldı")
    if not measured:
        notes.append("boyalı çizgi görüntüde ölçülemedi: homografi çizgisi kullanıldı (hata payı büyük)")
    return LineCheck(line, float(margin), sigma, verdict, c, float(r), contact,
                     lp, ld, n_img, ppm, measured, notes, float(size_ratio), fcon)


# ---------------------------------------------------------------------------
# Ofsayt
# ---------------------------------------------------------------------------
@dataclass
class OffsideCheck:
    attack_team: int
    defend_goal_x: float
    line_depth_m: float           # savunanın kale çizgisine uzaklık (ofsayt çizgisi)
    line_from: str                # "savunmacı" | "top"
    rows: pd.DataFrame            # hücumcular: player_id, derinlik, pay, sigma, karar
    sigma_player_m: float


from src.analytics.possession import defending_goals    # kaleciden (yoksa ortalama konumdan)


def offside_check(players_f: pd.DataFrame, ball_field: np.ndarray | None, attack_team: int,
                  goals: dict[int, float], sigma_player: float) -> OffsideCheck | None:
    defend = [t for t in goals if t != attack_team]
    if not defend:
        return None
    gx = goals[defend[0]]
    depth = lambda x: np.abs(np.asarray(x, float) - gx)
    d = players_f[players_f.team == defend[0]]
    a = players_f[players_f.team == attack_team]
    if len(d) < 2 or a.empty:
        return None
    dd = np.sort(depth(d.field_x))
    line_depth, src = float(dd[1]), "savunmacı"
    if ball_field is not None and np.isfinite(ball_field[0]) and depth(ball_field[0]) < line_depth:
        line_depth, src = float(depth(ball_field[0])), "top"
    sig = sigma_player * np.sqrt(2)
    rows = []
    for r in a.itertuples():
        ad = float(depth(r.field_x))
        margin = line_depth - ad                              # > 0: kale çizgisine daha yakın -> ofsayt
        own_half = ad > config.FIELD_LENGTH_M / 2
        verdict = "kendi yarı sahasında" if own_half else \
            ("OFSAYT" if margin > Z_DECIDE * sig else "ofsayt değil" if margin < -Z_DECIDE * sig else "KARAR VERİLEMEZ")
        rows.append((int(r.player_id), ad, margin, sig, verdict, float(r.x), float(r.y)))
    df = pd.DataFrame(rows, columns=["player_id", "derinlik_m", "pay_m", "sigma_m", "karar", "x", "y"])
    # sadece rakip yarı sahada ve çizgiye yakın (±RELEVANT_M) ya da ofsayt olanlar: gerisi kalabalık
    df = df[(df.karar != "kendi yarı sahasında") & ((df.pay_m > -RELEVANT_M) | (df.karar == "OFSAYT"))]
    return OffsideCheck(attack_team, gx, line_depth, src, df.sort_values("pay_m", ascending=False), sigma_player)


# ---------------------------------------------------------------------------
# Çizim
# ---------------------------------------------------------------------------
VERDICT_COLORS = {"İÇERİDE": (0, 200, 0), "DIŞARIDA": (0, 0, 255), "KARAR VERİLEMEZ": (0, 200, 255),
                  "OFSAYT": (0, 0, 255), "ofsayt değil": (0, 200, 0)}
_ASCII = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC")


def _txt(img, s, org, scale=0.8, color=(255, 255, 255), th=2):
    s = s.translate(_ASCII)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _overlay_offside(full: np.ndarray, model, oc: OffsideCheck | None) -> np.ndarray:
    """Tam kareye ofsayt çizgisi (mavi) ve çizgiye yakın hücumcular (karar renginde)."""
    full = full.copy()
    if oc is None:
        return full
    W = config.FIELD_WIDTH_M
    sgn = 1 if oc.defend_goal_x == 0 else -1
    th = max(2, full.shape[0] // 300)
    seg = model.to_image(np.array([[oc.defend_goal_x + sgn * oc.line_depth_m, 0.0],
                                   [oc.defend_goal_x + sgn * oc.line_depth_m, W]]))
    cv2.line(full, tuple(seg[0].astype(int)), tuple(seg[1].astype(int)), (255, 80, 0), th, cv2.LINE_AA)
    for r in oc.rows.itertuples():
        col = VERDICT_COLORS.get(r.karar, (200, 200, 200))
        if r.karar in ("OFSAYT", "KARAR VERİLEMEZ"):
            s2 = model.to_image(np.array([[oc.defend_goal_x + sgn * r.derinlik_m, 0.0],
                                          [oc.defend_goal_x + sgn * r.derinlik_m, W]]))
            cv2.line(full, tuple(s2[0].astype(int)), tuple(s2[1].astype(int)), col, max(1, th // 2), cv2.LINE_AA)
        cv2.circle(full, (int(r.x), int(r.y)), 3 * th, col, th)
    return full


def _crop(img: np.ndarray, center: np.ndarray, R: int, size: int):
    cx, cy = int(center[0]), int(center[1])
    pad = cv2.copyMakeBorder(img, R, R, R, R, cv2.BORDER_REFLECT)
    crop = cv2.resize(pad[cy:cy + 2 * R, cx:cx + 2 * R], (size, size), interpolation=cv2.INTER_CUBIC)
    return crop, np.array([cx - R, cy - R], float), size / (2 * R)


def _line_zoom(img: np.ndarray, lc: LineCheck, size: int) -> np.ndarray:
    """Topun ve çizginin büyütülmüş hâli: çizgi ortası sarı, dış kenarı kırmızı, top mor."""
    R = int(max(25, 10 * lc.ball_r_px, 1.2 * lc.ppm))
    crop, o, k = _crop(img, lc.ball_px, R, size)
    P = lambda q: tuple(((np.asarray(q) - o) * k).astype(int))
    for off, col in ((0.0, (0, 255, 255)), (LINE_W_M / 2 * lc.ppm, (0, 0, 255))):
        cv2.line(crop, P(lc.line_p + off * lc.out_n - 3 * R * lc.line_d),
                 P(lc.line_p + off * lc.out_n + 3 * R * lc.line_d), col, 2, cv2.LINE_AA)
    cv2.circle(crop, P(lc.ball_px), max(2, int(lc.ball_r_px * k)), (255, 0, 255), 2, cv2.LINE_AA)
    cv2.circle(crop, P(lc.contact_px), 4, (255, 255, 0), -1, cv2.LINE_AA)
    return crop


def _offside_zoom(img: np.ndarray, model, oc: OffsideCheck, size: int) -> np.ndarray:
    """En kritik hücumcu çevresi: ofsayt çizgisi (mavi) ve hücumcunun hizası (karar renginde)."""
    r0 = oc.rows.iloc[0]
    W = config.FIELD_WIDTH_M
    sgn = 1 if oc.defend_goal_x == 0 else -1
    p_att = np.array([r0.x, r0.y])
    fa = model.to_field(p_att[None])[0]
    a, b = model.to_image(np.array([fa - [0.5, 0], fa + [0.5, 0]]))
    R = int(max(40, 4 * float(np.linalg.norm(b - a))))
    crop, o, k = _crop(img, p_att, R, size)
    for depth, col in ((oc.line_depth_m, (255, 80, 0)), (r0.derinlik_m, VERDICT_COLORS.get(r0.karar, (0, 200, 255)))):
        xl = oc.defend_goal_x + sgn * depth
        seg = model.to_image(np.array([[xl, max(0.0, fa[1] - 8)], [xl, min(W, fa[1] + 8)]]))
        q = ((seg - o) * k).astype(int)
        cv2.line(crop, tuple(q[0]), tuple(q[1]), col, 3, cv2.LINE_AA)
    return crop


def _verdict_lines(lc: LineCheck | None, oc: OffsideCheck | None) -> tuple[str, tuple, list[str]]:
    """Asıl karar (büyük yazı), rengi ve açıklama satırları."""
    if lc is not None:
        between_posts = lc.contact_field is not None and             abs(lc.contact_field[1] - config.FIELD_WIDTH_M / 2) <= config.GOAL_WIDTH_M / 2
        if lc.line in ("x0", "xL") and lc.verdict == VERDICTS[2] and between_posts:
            return "GOL", (0, 215, 255), [
                f"cizgiyi tamamen gecti: {100 * lc.margin_m:+.0f} cm (+/- {100 * lc.sigma_m:.0f})",
                "top iki direk arasindan kale cizgisini gecti"] + lc.notes[:1]
        return lc.verdict, VERDICT_COLORS.get(lc.verdict, (255, 255, 255)), [
            f"{LINE_NAMES[lc.line]}: {100 * lc.margin_m:+.0f} cm (+/- {100 * lc.sigma_m:.0f})",
            "pay > 0 ise top cizgiyi TAMAMEN gecmis demektir"] + lc.notes[:1]
    if oc is not None and len(oc.rows):
        r0 = oc.rows.iloc[0]
        return str(r0.karar), VERDICT_COLORS.get(r0.karar, (255, 255, 255)), [
            f"#{r0.player_id}: ofsayt cizgisine {100 * r0.pay_m:+.0f} cm  (+/- {100 * r0.sigma_m:.0f} cm)",
            "pay > 0 ise hucumcu sondan ikinci savunmacidan ileride",
            "ayak hizasi (kural: vucudun en one cikan parcasi)"]
    return "INCELENECEK DURUM YOK", (200, 200, 200), ["top cizgiye yakin degil,", "ofsayt cizgisine yakin hucumcu yok"]


def render(img: np.ndarray, model, t_sec: float, lc: LineCheck | None, oc: OffsideCheck | None,
           title: str = "") -> np.ndarray:
    """Dosyaya kaydedilen VAR resmi. Solda sahne (ofsayt çizgileri), sağda yakın çekim ve karar."""
    full = _overlay_offside(img, model, oc)
    Hc = 900
    left = cv2.resize(full, (int(full.shape[1] * Hc / full.shape[0]), Hc))
    if left.shape[1] > 1600:                                  # yan açı panoraması: üstte tümü, altta yakın
        left = _pano_with_zoom(full, lc, oc, 1600, Hc)
    right = np.zeros((Hc, 700, 3), np.uint8)
    zoom = _line_zoom(img, lc, 640) if lc is not None else (
        _offside_zoom(img, model, oc, 640) if oc is not None and len(oc.rows) else None)
    if zoom is not None:
        right[10:650, 30:670] = zoom
    big, col, info = _verdict_lines(lc, oc)
    _txt(right, big, (30, 710), 1.4, col, 3)
    for i, t in enumerate(info):
        _txt(right, t[:62], (30, 755 + 30 * i), 0.6 if i == 0 else 0.5, (255, 255, 255) if i == 0 else (200, 200, 200),
             2 if i == 0 else 1)
    canvas = np.hstack([left, right])
    _txt(canvas, f"VAR  {title}  t={t_sec:.1f} sn", (15, 40), 1.0, (0, 215, 255), 2)
    return canvas


def _pano_with_zoom(full: np.ndarray, lc, oc, Wc: int, Hc: int) -> np.ndarray:
    """Çok geniş panorama: üstte tamamı, altta ilgili bölgenin (top / kritik hücumcu) yakın hâli."""
    pano = cv2.resize(full, (Wc, int(full.shape[0] * Wc / full.shape[1])))
    zh = Hc - pano.shape[0]
    focus = lc.ball_px if lc is not None else (
        np.array([oc.rows.iloc[0].x, oc.rows.iloc[0].y]) if oc is not None and len(oc.rows) else
        np.array([full.shape[1] / 2, full.shape[0] / 2]))
    zw_full = 1400
    zh_full = int(zw_full * zh / Wc)
    x0 = int(np.clip(focus[0] - zw_full / 2, 0, full.shape[1] - zw_full))
    y0 = int(np.clip(focus[1] - zh_full / 2, 0, max(0, full.shape[0] - zh_full)))
    zoom = cv2.resize(full[y0:y0 + zh_full, x0:x0 + zw_full], (Wc, zh))
    k = Wc / full.shape[1]
    cv2.rectangle(pano, (int(x0 * k), int(y0 * k)), (int((x0 + zw_full) * k), int((y0 + zh_full) * k)),
                  (255, 255, 255), 1)
    return np.vstack([pano, zoom])


def _ptxt(img, s, org, scale=0.8, color=(255, 255, 255), th=2):
    """Koyu kart üstünde gölgesiz yazı (gölge koyu zeminde harf izi bırakıyordu)."""
    cv2.putText(img, s.translate(_ASCII), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def var_card(res: "VarResult", width: int, height: int, note: str = "") -> tuple[np.ndarray, tuple]:
    """
    Demonun İÇİNDE gösterilen sade VAR ekranı (ayrı pencere değil): solda sahne ve ofsayt
    çizgisi, sağda yakın çekim ve büyük karar. Dönüş: (resim, kapat düğmesinin dikdörtgeni).
    """
    card = np.full((height, width, 3), 22, np.uint8)
    # üst şerit
    cv2.rectangle(card, (0, 0), (width, 58), (40, 40, 40), -1)
    _ptxt(card, "VAR INCELEMESI", (20, 39), 0.9, (0, 200, 255), 2)
    _ptxt(card, f"{res.t_sec:.1f}. sn   -   {res.title}" + (f"   -   {note}" if note else ""), (300, 38), 0.6,
         (220, 220, 220), 1)
    close = (width - 170, 12, width - 16, 46)
    cv2.rectangle(card, close[:2], close[2:], (0, 200, 255), 1, cv2.LINE_AA)
    _ptxt(card, "X  Kapat (v)", (close[0] + 16, close[1] + 25), 0.6, (0, 200, 255), 1)
    # sol: sahne (yakın çekimin alındığı yer halkayla işaretli)
    full = _overlay_offside(res.img, res.model, res.oc)
    if res.lc is not None:
        th = max(2, full.shape[0] // 250)
        cv2.circle(full, tuple(int(v) for v in res.lc.ball_px), 12 * th, (0, 200, 255), th, cv2.LINE_AA)
    lw, lh = int(width * 0.63), height - 58 - 32
    if full.shape[1] / full.shape[0] > 3:
        left = _pano_with_zoom(full, res.lc, res.oc, lw, lh)
    else:
        s = min(lw / full.shape[1], lh / full.shape[0])
        left = cv2.resize(full, (int(full.shape[1] * s), int(full.shape[0] * s)))
    card[74:74 + left.shape[0], 16:16 + left.shape[1]] = left
    # sağ: yakın çekim + karar
    rx = 16 + lw + 20
    zs = min(width - rx - 16, height - 58 - 250)
    zoom = _line_zoom(res.img, res.lc, zs) if res.lc is not None else (
        _offside_zoom(res.img, res.model, res.oc, zs) if res.oc is not None and len(res.oc.rows) else None)
    if zoom is not None:
        card[74:74 + zs, rx:rx + zs] = zoom
        cv2.rectangle(card, (rx, 74), (rx + zs, 74 + zs), (80, 80, 80), 1)
    big, col, info = _verdict_lines(res.lc, res.oc)
    y = 74 + zs + 56
    _ptxt(card, big, (rx, y), 1.3, col, 3)
    for i, t in enumerate(info):
        _ptxt(card, t[:48], (rx, y + 40 + 28 * i), 0.6 if i == 0 else 0.5,
             (255, 255, 255) if i == 0 else (180, 180, 180), 2 if i == 0 else 1)
    return card, close


# ---------------------------------------------------------------------------
# Çalıştırma
# ---------------------------------------------------------------------------
@dataclass
class VarResult:
    img: np.ndarray               # tam çözünürlük kare
    model: object
    lc: LineCheck | None
    oc: OffsideCheck | None
    t_sec: float
    title: str


def inspect(source, idx: int, ball: pd.DataFrame, tracks: pd.DataFrame, attack_team: int | None = None,
            near_line_m: float = 3.0) -> VarResult:
    """Bir kare için çizgi ve ofsayt kontrolü."""
    model = source.field_model()
    img = source.read(idx, scale=1.0)
    top_view = source.camera.get("PLAYER_ANCHOR") == "center"
    b = ball.set_index("frame")
    lc, bf = None, None
    if idx in b.index and b.at[idx, "status"] in ("detected", "predicted", "held") and np.isfinite(b.at[idx, "x"]):
        bp = np.array([b.at[idx, "x"], b.at[idx, "y"]], float)
        bf = model.to_field(bp[None])[0]
        L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
        dmin = min(abs(bf[1]), abs(bf[1] - W), abs(bf[0]), abs(bf[0] - L))
        prev = b.loc[idx - 1] if idx - 1 in b.index else None
        step = float(np.hypot(prev.x - bp[0], prev.y - bp[1])) if prev is not None and np.isfinite(prev.x) else 0.0
        if dmin <= near_line_m or not (0 <= bf[0] <= L and 0 <= bf[1] <= W):
            lc = line_check(img, model, bp, top_view, step, decisive=source.camera.get("VAR_LINE_DECISIVE"))
    oc = None
    ball_dead = bf is not None and (in_goal_net([bf[0]], [bf[1]])[0] or (lc is not None and lc.verdict == VERDICTS[2]))
    pf = tracks[tracks.frame == idx]
    # Top oyun dışındaysa (dışarıda ya da ağda) ofsayt anlamsız: gösterilmez
    if len(pf) and "field_x" in pf and not ball_dead:
        goals = defending_goals(tracks)
        if attack_team is None and bf is not None and len(goals) == 2:
            # Hücum eden takım: topun bulunduğu yarıdaki kaleye hücum eden takım (= o kaleyi
            # SAVUNMAYAN). İlk sürüm "topa en yakın oyuncunun takımı"ydı: gol anında topa en yakın
            # oyuncu savunmacıydı ve ofsayt ters hesaplandı.
            near_goal = 0.0 if bf[0] < config.FIELD_LENGTH_M / 2 else config.FIELD_LENGTH_M
            attack_team = [t for t, gx in goals.items() if gx != near_goal][0]
        if attack_team is not None:
            oc = offside_check(pf, bf, attack_team, goals, source.camera.get("VAR_PLAYER_SIGMA_M"))
    return VarResult(img, model, lc, oc, idx / source.fps, source.camera.title)


def analyze_frame(source, idx: int, ball: pd.DataFrame, tracks: pd.DataFrame, attack_team: int | None = None):
    """Dönüş: (kaydedilecek resim, LineCheck | None, OffsideCheck | None)."""
    r = inspect(source, idx, ball, tracks, attack_team)
    return render(r.img, r.model, r.t_sec, r.lc, r.oc, r.title), r.lc, r.oc


def decide(source, idx: int, ball: pd.DataFrame, tracks: pd.DataFrame, attack_team: int | None = None):
    """
    Nihai kararı verecek kamera: bu kamera çizgi kararı verebiliyorsa kendisi; veremiyorsa (tek yan
    kamera) aynı anı çeken karar verebilen kamera (varsa). Dönüş: (bu kamera, karar veren, not).
    """
    mine = inspect(source, idx, ball, tracks, attack_team)
    if source.camera.get("VAR_LINE_DECISIVE"):
        dec, note = _inspect_near(source, idx, ball, tracks, attack_team, mine)
        return mine, dec, note
    partner = get_partner(source)
    if partner is None:
        return mine, mine, "tek yan kamera: cizgi icin kesin karar verilemez"
    psrc, shift, pball, ptracks = partner
    dec, note = _inspect_near(psrc, idx + shift, pball, ptracks, attack_team, t_shift=-shift / psrc.fps)
    dec.t_sec -= shift / psrc.fps                     # ekranda izlenen kameranın saatiyle
    return mine, dec, "karar: ust kamera (drone)" + (f", {note}" if note else ", ayni an")


def _line_frame_near(source, ball: pd.DataFrame, idx: int, after_s: float = NEAR_AFTER_SEC,
                     before_s: float = NEAR_BEFORE_SEC, near_m: float = 3.0) -> int | None:
    """
    Basılan karede top net görülmüyorsa (gol anında top ağa girerken takip "belirsiz" olabiliyor),
    topun bir sınır çizgisine yakın ve GÖRÜLDÜĞÜ en yakın kare (önce sonrası: olay genelde
    basıştan sonra netleşir). Gerçek VAR da tek kareye değil anın çevresine bakar.
    """
    b = ball[ball.status == "detected"].set_index("frame")
    if b.empty:
        return None
    lo, hi = idx - int(before_s * source.fps), idx + int(after_s * source.fps)
    w = b[(b.index >= lo) & (b.index <= hi)]
    if w.empty:
        return None
    F = source.field_model().to_field(w[["x", "y"]].to_numpy(float))
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    d = np.min(np.abs(np.c_[F[:, 1], F[:, 1] - W, F[:, 0], F[:, 0] - L]), axis=1)
    out = (F[:, 0] < 0) | (F[:, 0] > L) | (F[:, 1] < 0) | (F[:, 1] > W)
    cand = w.index.to_numpy()[(d <= near_m) | out]
    if not len(cand):
        return None
    return int(cand[np.argmin(np.abs(cand - idx) + (cand < idx) * 0.5)])     # eşitlikte sonrası


def _inspect_near(source, idx, ball, tracks, attack_team, first=None, t_shift: float = 0.0):
    """Bu karede incelenecek çizgi durumu yoksa yakındaki (görülen, çizgiye yakın) kareyi incele."""
    r = first if first is not None else inspect(source, idx, ball, tracks, attack_team)
    if r.lc is not None:
        return r, ""
    j = _line_frame_near(source, ball, idx)
    if j is None or j == idx:
        return r, ""
    r2 = inspect(source, j, ball, tracks, attack_team)
    if r2.lc is None:
        return r, ""
    return r2, f"incelenen an {r2.t_sec + t_shift:.1f}. sn (top o an net goruldu)"


# ---------------------------------------------------------------------------
# Çift kamera: tek kamera karar veremiyorsa aynı anı çeken diğer kameraya bakılır (gerçek VAR gibi)
# ---------------------------------------------------------------------------
def get_partner(source, log=print):
    """
    Aynı anı çeken ve çizgi kararı verebilen diğer kamera (varsa):
    (kaynak, kare kayması, top izi, oyuncu izleri); diğer_kare = kare + kayma. Yoksa None.
    """
    from src.tracking.multicam import find_partner, single_camera

    partner = find_partner(source)
    if partner is None:
        return None
    psrc, shift = partner
    if not psrc.camera.get("VAR_LINE_DECISIVE"):
        return None
    from src.tracking import multicam
    if str(Path(psrc.video).resolve()) not in multicam._CACHE:
        log(f"VAR: diğer kamera ({psrc.camera.name}) hazırlanıyor (ilk seferde biraz sürer)...")
    ref = single_camera(psrc, log)
    return psrc, shift, ref["ball"], ref["tracks"]


def _banner(width: int, lines: list[tuple[str, tuple]]) -> np.ndarray:
    h = 20 + 40 * len(lines)
    img = np.full((h, width, 3), 25, np.uint8)
    for k, (t, c) in enumerate(lines):
        _txt(img, t, (20, 45 + 40 * k), 0.95, c, 2)
    return img


def analyze_multi(source, idx: int, ball: pd.DataFrame, tracks: pd.DataFrame, attack_team: int | None = None):
    """
    Dosyaya kaydedilecek resim. Karar başka kameradan geliyorsa: üstte bu kamera, altta karar veren.
    Dönüş: (resim, LineCheck, OffsideCheck) — nihai karar veren kameradan.
    """
    mine, dec, note = decide(source, idx, ball, tracks, attack_team)
    img = render(mine.img, mine.model, mine.t_sec, mine.lc, mine.oc, mine.title)
    if dec is mine:
        return (np.vstack([_banner(img.shape[1], [(note, (0, 200, 255))]), img]) if note else img), mine.lc, mine.oc
    pimg = render(dec.img, dec.model, dec.t_sec, dec.lc, dec.oc, dec.title)
    big, col, info = _verdict_lines(dec.lc, dec.oc)
    head = _banner(img.shape[1], [("NIHAI KARAR (ust kamera / drone, ayni an)", (0, 215, 255)),
                                  (f"{big}   {info[0]}", col)])
    return np.vstack([head, img, pimg]), dec.lc, dec.oc


def _pipeline(source):
    """Demodakiyle AYNI top izi (olaylar + gol anında ağdaki topa yapıştırma): (oyuncular, top)."""
    from src.tracking.multicam import single_camera

    r = single_camera(source)
    return r["tracks"], r["ball"]


def evaluate(max_per_clip: int = 60, cams=("drone", "wide")) -> None:
    """
    GT: drone'un elle işaretlenmiş top konumları (tepeden, konum ~5 cm). Top bir sınır
    çizgisine 1.5 m'den yakınken örneklenen karelerde GT payı hesaplanır; |GT pay| > 30 cm
    olan (açık) durumlarda üç ölçüm:
      sistem   : VAR'a sistemin kendi top izi verilir (takip hatası dahil)
      top_dogru: sadece izin GÖRÜLDÜĞÜ ve kameranın GT topuna 10 px'ten yakın olduğu kareler
                 (VAR ölçümünün kendi doğruluğu)
      top_gt   : VAR'a kameranın GT top konumu verilir (operatör topu gösterir; takipten bağımsız)
    """
    from src.evaluation.soccertrack import load_ball_gt
    from src.preprocessing.video_source import VideoSource

    rows = []
    for vids in (config.TEST_VIDEOS, config.GOAL_VIDEOS):
        dsrc = VideoSource(vids["drone"])
        gt = load_ball_gt(dsrc.video, dsrc)
        gt = gt[gt.x.notna()]
        F = dsrc.field_model().to_field(gt[["x", "y"]].to_numpy())
        L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
        dline = np.min(np.abs(np.c_[F[:, 1], F[:, 1] - W, F[:, 0], F[:, 0] - L]), axis=1)
        near = gt.index[dline <= 1.5].to_numpy()
        if not len(near):
            continue
        pick = near[np.linspace(0, len(near) - 1, min(max_per_clip, len(near))).astype(int)]
        gpos = dict(zip(gt.index, F))
        for cam in cams:
            src = VideoSource(vids[cam])
            _, ball = _pipeline(src)
            b = ball.set_index("frame")
            cgt = load_ball_gt(src.video, src)
            model, top = src.field_model(), src.camera.get("PLAYER_ANCHOR") == "center"
            for f in pick:
                g = gpos[f]
                dist = {"y0": -g[1], "yW": g[1] - W, "x0": -g[0], "xL": g[0] - L}
                line = max(dist, key=dist.get)                      # en yakın sınır (dışarı pozitif)
                gt_margin = dist[line] - LINE_W_M / 2 - BALL_R_M
                if abs(gt_margin) < 0.3 or f not in cgt.index or not np.isfinite(cgt.at[f, "x"]):
                    continue
                img = src.read(int(f), scale=1.0)
                gpx = np.array([cgt.at[f, "x"], cgt.at[f, "y"]], float)
                lc = line_check(img, model, gpx, top, line=line)
                rows.append((cam, "top_gt", int(f), gt_margin, lc.margin_m, lc.sigma_m, lc.verdict, lc.size_ratio))
                if f in b.index and b.at[f, "status"] in ("detected", "predicted", "held"):
                    bp = np.array([b.at[f, "x"], b.at[f, "y"]], float)
                    lc = line_check(img, model, bp, top, line=line)
                    rows.append((cam, "sistem", int(f), gt_margin, lc.margin_m, lc.sigma_m, lc.verdict, lc.size_ratio))
                    if b.at[f, "status"] == "detected" and np.linalg.norm(bp - gpx) <= 10:
                        rows.append((cam, "top_dogru", int(f), gt_margin, lc.margin_m, lc.sigma_m, lc.verdict,
                                     lc.size_ratio))
    df = pd.DataFrame(rows, columns=["kamera", "girdi", "kare", "gt_pay", "pay", "sigma", "karar", "boyut_orani"])
    for (cam, mode), d in df.groupby(["kamera", "girdi"]):
        truth = np.where(d.gt_pay > 0, "DIŞARIDA", "İÇERİDE")
        decided = (d.karar != "KARAR VERİLEMEZ").to_numpy()
        acc = (d.karar.to_numpy()[decided] == truth[decided]).mean() if decided.any() else float("nan")
        print(f"{cam:5s} {mode:9s}: {len(d):3d} açık durum | kesin karar %{100 * decided.mean():3.0f} | "
              f"kesin kararların doğruluğu %{100 * acc:3.0f} | pay hatası medyan "
              f"{100 * np.median(np.abs(d.pay - d.gt_pay)):4.0f} cm | ortalama sigma {100 * d.sigma.mean():3.0f} cm")
    out = config.OUTPUT_DIR / "var"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "var_degerlendirme.csv", index=False)


def main() -> None:
    from src.analytics.distance_speed import show
    from src.preprocessing.video_source import VideoSource

    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="drone")
    ap.add_argument("--gol", action="store_true")
    ap.add_argument("--t", type=float, help="saniye (gerçek zaman)")
    ap.add_argument("--takim", type=int, default=None, help="ofsayt için hücum eden takım (0/1)")
    ap.add_argument("--degerlendir", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()
    if args.degerlendir:
        evaluate()
        return
    source = VideoSource((config.GOAL_VIDEOS if args.gol else config.TEST_VIDEOS)[args.camera])
    tracks, ball = _pipeline(source)
    idx = int(round(args.t * source.fps))
    img, lc, oc = analyze_multi(source, idx, ball, tracks, args.takim)
    if lc is not None:
        print(f"Çizgi kararı: {lc.verdict}  pay {100 * lc.margin_m:+.0f} cm  (+/- {100 * lc.sigma_m:.0f} cm, 1 sigma)")
    if oc is not None:
        print(oc.rows[["player_id", "pay_m", "karar"]].head(5).round(2).to_string(index=False))
    out = config.OUTPUT_DIR / "var"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"var_{source.video.stem}_{args.t:.1f}.png"
    cv2.imwrite(str(path), img)
    print("Kaydedildi:", path)
    if not args.no_window:
        show(path)


if __name__ == "__main__":
    main()
