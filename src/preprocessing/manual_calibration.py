"""
Yeni bir saha / kamera için elle kalibrasyon (ör. halı saha).

Yeni bir sahada saha noktalarının görüntüdeki yeri bilinmez; homografi (görüntü -> saha dönüşümü)
için en az 4 nokta eşleşmesi gerekir. Kullanıcı:
  1. solda videonun bir karesinde belirgin bir noktaya tıklar (köşe, orta çizgi ucu, direk dibi ...),
  2. sağdaki kuşbakışı saha şemasında aynı noktaya tıklar (en yakın belirgin noktaya YAPIŞIR),
  3. en az 4 (tercihen 6+) eşleşmeden sonra Enter'a basar.
Geniş açılı (balıkgözü) kamerada saha çizgileri görüntüde eğridir: şemada bir ÇİZGİYE tıklanırsa o çizgi
seçilir ve görüntüde o çizginin üstüne istenen kadar nokta tıklanır ("bu noktalar düz bir çizgi üstünde").
Lens modeli (OpenCV balıkgözü: odak + 2 bükülme katsayısı) ve homografi birlikte en küçük kareler ile
bulunur; lens hatayı belirgin azaltmıyorsa düz homografi kullanılır. Saha çizgileri görüntüye çizilip
gösterilir; sonuç saha ölçüleriyle birlikte O VİDEOYA ÖZEL kaydedilir
(data/calibration/homography_<kamera>_<video>.json).

    python -m src.preprocessing.manual_calibration --video data/yeni_veri/HS_sahaadi_1.mp4 --uzunluk 40 --genislik 25
    python -m src.preprocessing.manual_calibration --video ... --uzunluk 40 --genislik 25 --kale 3 --kare 500

Tuşlar: sol tık = nokta, n = çizgi modunu bitir, u = geri al, Enter = bitir, Esc = iptal.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import config
from src.preprocessing.field_detection import FieldModel, compute_homography


def pitch_dims(length: float, width: float, goal_w: float | None = None, pa_depth: float | None = None,
               pa_width: float | None = None, spot: float | None = None, circle_r: float | None = None) -> dict:
    """
    Saha ölçüleri (config anahtarlarıyla). Verilmeyenler büyük sahanın oranından tahmin edilir
    (halı sahalarda çizgiler sahadan sahaya değişir; ölçülebilenler verilmeli).
    """
    k = length / config.PITCH_DEFAULTS["FIELD_LENGTH_M"]
    return {
        "FIELD_LENGTH_M": float(length), "FIELD_WIDTH_M": float(width),
        "GOAL_WIDTH_M": float(goal_w if goal_w is not None else round(max(3.0, 7.32 * k), 2)),
        "PENALTY_AREA_DEPTH_M": float(pa_depth if pa_depth is not None else round(16.5 * k, 2)),
        "PENALTY_AREA_WIDTH_M": float(pa_width if pa_width is not None else round(min(width * 0.6, 40.32 * k), 2)),
        # kale alanı (küçük dikdörtgen): halı sahada genelde yok; büyük sahada standart
        "GOAL_AREA_DEPTH_M": round(5.5 * k, 2) if length >= 90 else 0.0,
        "GOAL_AREA_WIDTH_M": round(18.32 * k, 2) if length >= 90 else 0.0,
        "CENTER_CIRCLE_R_M": float(circle_r if circle_r is not None else round(max(2.0, 9.15 * k), 2)),
        "PENALTY_SPOT_M": float(spot if spot is not None else round(11.0 * k, 2)),
    }


def landmarks(p: dict) -> dict[str, tuple[float, float]]:
    """Şemada yapışılacak belirgin saha noktaları (saha metresi)."""
    L, W, g = p["FIELD_LENGTH_M"], p["FIELD_WIDTH_M"], p["GOAL_WIDTH_M"]
    pa_d, pa_w, s = p["PENALTY_AREA_DEPTH_M"], p["PENALTY_AREA_WIDTH_M"], p["PENALTY_SPOT_M"]
    cy = W / 2
    pts = {"sol üst köşe": (0, 0), "sağ üst köşe": (L, 0), "sağ alt köşe": (L, W), "sol alt köşe": (0, W),
           "orta çizgi üst": (L / 2, 0), "orta çizgi alt": (L / 2, W), "orta nokta": (L / 2, cy),
           "sol kale üst direk": (0, cy - g / 2), "sol kale alt direk": (0, cy + g / 2),
           "sağ kale üst direk": (L, cy - g / 2), "sağ kale alt direk": (L, cy + g / 2)}
    if s > 0:
        pts.update({"sol penaltı noktası": (s, cy), "sağ penaltı noktası": (L - s, cy)})
    if pa_d > 0 and pa_w > 0:
        for side, x0, sg in (("sol", 0.0, 1), ("sağ", L, -1)):
            pts[f"{side} ceza sahası üst iç köşe"] = (x0 + sg * pa_d, cy - pa_w / 2)
            pts[f"{side} ceza sahası alt iç köşe"] = (x0 + sg * pa_d, cy + pa_w / 2)
            pts[f"{side} ceza sahası üst çizgi ucu"] = (x0, cy - pa_w / 2)
            pts[f"{side} ceza sahası alt çizgi ucu"] = (x0, cy + pa_w / 2)
    return {k: (float(x), float(y)) for k, (x, y) in pts.items()}


def field_lines(p: dict) -> dict[str, tuple[int, float]]:
    """Düz saha çizgileri: ad -> (eksen, değer); eksen 0: x = değer, 1: y = değer (saha metresi)."""
    L, W = p["FIELD_LENGTH_M"], p["FIELD_WIDTH_M"]
    pa_d, pa_w, cy = p["PENALTY_AREA_DEPTH_M"], p["PENALTY_AREA_WIDTH_M"], W / 2
    lines = {"üst kenar çizgisi": (1, 0.0), "alt kenar çizgisi": (1, W), "sol kale çizgisi": (0, 0.0),
             "sağ kale çizgisi": (0, L), "orta çizgi": (0, L / 2)}
    if pa_d > 0 and pa_w > 0:
        lines.update({"sol ceza sahası ön çizgisi": (0, pa_d), "sağ ceza sahası ön çizgisi": (0, L - pa_d),
                      "ceza sahası üst yan çizgileri": (1, cy - pa_w / 2),
                      "ceza sahası alt yan çizgileri": (1, cy + pa_w / 2)})
    return {k: (a, float(v)) for k, (a, v) in lines.items()}


def fit_lens(img_pts, field_pts, line_pts: list[tuple[int, float, np.ndarray]], image_size: tuple[int, int]):
    """
    Balıkgözü lens (odak f, k1, k2; merkez görüntü ortası) + homografi birlikte, en küçük kareler:
      - eşleşen noktalar sahada doğru yere düşmeli (metre),
      - çizgi noktaları sahada kendi çizgilerine düşmeli (çizgiye uzaklık, metre).
    Başlangıç: neredeyse düz (f büyük), k = 0. Dönüş: (lens dict, H, nokta hataları m).
    """
    from scipy.optimize import least_squares

    w, h = image_size
    cx, cy = w / 2.0, h / 2.0
    P = np.asarray(img_pts, float)
    F = np.asarray(field_pts, float)
    LP = [(a, v, np.asarray(q, float)) for a, v, q in line_pts if len(q)]

    def kd(x):
        f = np.exp(x[0])
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
        return K, np.array([x[1], x[2], 0.0, 0.0]).reshape(4, 1)

    def und(x, pts):
        K, D = kd(x)
        return cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)

    def to_f(Hm, u):
        return cv2.perspectiveTransform(u.reshape(-1, 1, 2), Hm).reshape(-1, 2)

    def H_of(x):
        return np.append(x[3:], 1.0).reshape(3, 3)

    def resid(x):
        Hm = H_of(x)
        r = [(to_f(Hm, und(x, P)) - F).ravel()]
        for a, v, q in LP:
            r.append(to_f(Hm, und(x, q))[:, a] - v)
        return np.concatenate(r)

    x0 = np.r_[np.log(2.0 * w), 0.0, 0.0, np.zeros(8)]
    H0 = cv2.findHomography(und(x0, P), F, 0)[0]
    x0[3:] = (H0 / H0[2, 2]).ravel()[:8]
    lo = np.r_[np.log(0.15 * w), -0.6, -0.6, np.full(8, -np.inf)]
    hi = np.r_[np.log(20.0 * w), 0.6, 0.6, np.full(8, np.inf)]
    sol = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.5, x_scale="jac", max_nfev=5000)
    x = sol.x
    lens = {"f": float(np.exp(x[0])), "cx": cx, "cy": cy, "k": [float(x[1]), float(x[2]), 0.0, 0.0]}
    err = np.hypot(*(to_f(H_of(x), und(x, P)) - F).T)
    return lens, H_of(x), err


def fit(img_pts, field_pts, image_size: tuple[int, int], pitch: dict, video: str = "",
        line_pts: list[tuple[int, float, np.ndarray]] | None = None, lens: bool | None = None) -> FieldModel:
    """Eşleşmelerden homografi; saha ölçüleri ve noktalar meta'ya yazılır (video açılınca ölçüler devreye girer)."""
    """
    Eşleşmelerden saha modeli. lens=None: düz homografi ile lensli model karşılaştırılır; lensli model eşleşme
    hatasını en az yarıya indiriyorsa (ve >= 6 eşleşme ya da çizgi noktası varsa) o kullanılır.
    """
    P, F = np.asarray(img_pts, float), np.asarray(field_pts, float)
    line_pts = line_pts or []
    model = compute_homography(P, F, image_size)
    n_line = sum(len(q) for *_, q in line_pts)
    if lens is not False and (len(P) >= 6 or n_line >= 6):
        L, H, err = fit_lens(P, F, line_pts, image_size)
        if lens or np.mean(err) < 0.5 * model.reprojection_error_m:
            flat_err = model.reprojection_error_m
            model = FieldModel(H, image_size, float(np.mean(err)), len(P),
                               {"method": "balıkgözü lens + homografi (en küçük kareler)", "num_points": len(P),
                                "lens": L, "duz_homografi_hata_m": flat_err})
    model.meta.update(video=video, pitch=pitch, method_detail="elle kalibrasyon (manual_calibration)",
                      pairs=[{"px": list(map(float, a)), "m": list(map(float, b))} for a, b in zip(P, F)],
                      lines=[{"eksen": int(a), "deger": float(v), "px": np.asarray(q, float).tolist()}
                             for a, v, q in line_pts])
    return model


def _polylines(pitch: dict) -> list[np.ndarray]:
    """Bu sahanın ölçüleriyle saha çizgileri (config geçici olarak değiştirilip geri alınır)."""
    from src.preprocessing.field_detection import pitch_polylines

    old = {k: getattr(config, k) for k in config.PITCH_KEYS}
    try:
        for k, v in pitch.items():
            setattr(config, k, v)
        return pitch_polylines()
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def draw_overlay(frame: np.ndarray, model: FieldModel, pitch: dict) -> np.ndarray:
    """Saha çizgilerini (bu sahanın ölçüleriyle) görüntüye çizer — kalibrasyonu gözle kontrol."""
    out = frame.copy()
    for pl in _polylines(pitch):
        dense = np.concatenate([np.linspace(a, b, 20) for a, b in zip(pl[:-1], pl[1:])])
        P = model.to_image(dense).astype(np.int32)
        cv2.polylines(out, [P.reshape(-1, 1, 2)], False, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def _schematic(pitch: dict, width_px: int) -> tuple[np.ndarray, float, float]:
    """Kuşbakışı saha şeması: (görüntü, 1 m kaç px, kenar payı px)."""
    L, W = pitch["FIELD_LENGTH_M"], pitch["FIELD_WIDTH_M"]
    pad = 30
    s = (width_px - 2 * pad) / L
    img = np.full((int(W * s + 2 * pad), width_px, 3), (60, 120, 60), np.uint8)
    for pl in _polylines(pitch):
        P = (pad + pl * s).astype(np.int32)
        cv2.polylines(img, [P.reshape(-1, 1, 2)], False, (255, 255, 255), 1, cv2.LINE_AA)
    g = pitch["GOAL_WIDTH_M"]
    for x0, sg in ((0.0, -1), (L, 1)):                     # kaleler (çizginin dışında küçük dikdörtgen)
        cv2.rectangle(img, (int(pad + x0 * s), int(pad + (W - g) / 2 * s)),
                      (int(pad + x0 * s + sg * 12), int(pad + (W + g) / 2 * s)), (200, 200, 255), 2)
    for x, y in landmarks(pitch).values():
        cv2.circle(img, (int(pad + x * s), int(pad + y * s)), 4, (0, 255, 255), -1)
    return img, s, pad


def interactive(frame: np.ndarray, pitch: dict, next_frame=None) -> tuple[np.ndarray, np.ndarray]:
    """
    İki pencere: görüntü + saha şeması. Dönüş: (görüntü noktaları px, saha noktaları m, çizgi noktaları).
    next_frame: verilirse f tuşu başka bir kare gösterir (kamera sabit: noktalar geçerli kalır; köşeyi oyuncu
    kapatıyorsa işe yarar).
    """
    lm = landmarks(pitch)
    names, P = list(lm), np.array(list(lm.values()))
    lines = field_lines(pitch)
    line_names = list(lines)
    line_pts: dict[str, list[tuple[float, float]]] = {k: [] for k in line_names}
    ds = min(1.0, 1300 / frame.shape[1])
    disp = cv2.resize(frame, None, fx=ds, fy=ds)
    sch, s, pad = _schematic(pitch, 700)
    img_pts: list[tuple[float, float]] = []
    fld_pts: list[tuple[float, float]] = []
    # bekleyen: görüntüde tıklanmış, şemada eşi bekleyen nokta; cizgi: seçili çizgi (çizgi modu)
    state = {"bekleyen": None, "cizgi": None, "sira": []}     # sira: geri alma için ("nokta"/çizgi adı)

    def on_img(ev, x, y, *_):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        if state["cizgi"] is not None:
            line_pts[state["cizgi"]].append((x / ds, y / ds))
            state["sira"].append(state["cizgi"])
        else:
            state["bekleyen"] = (x / ds, y / ds)

    def on_sch(ev, x, y, *_):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        m = np.array([(x - pad) / s, (y - pad) / s])
        d_pt = np.hypot(*(P - m).T)
        k = int(np.argmin(d_pt))
        if state["bekleyen"] is not None and d_pt[k] * s <= 15:
            img_pts.append(state["bekleyen"])
            fld_pts.append(tuple(P[k]))
            state["bekleyen"] = None
            state["sira"].append("nokta")
            print(f"  eşleşme {len(img_pts)}: {names[k]} {tuple(P[k])} m")
            return
        # noktaya yakın değil: en yakın düz çizgiyi seç (çizgi modu)
        dl = [abs(m[a] - v) for a, v in lines.values()]
        j = int(np.argmin(dl))
        if dl[j] * s <= 12:
            state["cizgi"], state["bekleyen"] = line_names[j], None
            print(f"  çizgi seçildi: {line_names[j]} (görüntüde bu çizginin üstüne tıkla; n: bitir)")

    cv2.namedWindow("Goruntu", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Saha semasi", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Goruntu", on_img)
    cv2.setMouseCallback("Saha semasi", on_sch)
    while True:
        a, b = disp.copy(), sch.copy()
        for i, ((px, py), (fx, fy)) in enumerate(zip(img_pts, fld_pts), 1):
            cv2.circle(a, (int(px * ds), int(py * ds)), 6, (0, 255, 255), -1)
            cv2.putText(a, str(i), (int(px * ds) + 7, int(py * ds) - 7), 0, 0.6, (0, 255, 255), 2)
            cv2.circle(b, (int(pad + fx * s), int(pad + fy * s)), 7, (0, 255, 255), 2)
            cv2.putText(b, str(i), (int(pad + fx * s) + 8, int(pad + fy * s) - 8), 0, 0.5, (0, 255, 255), 1)
        for nm, pts in line_pts.items():
            for (qx, qy) in pts:
                cv2.circle(a, (int(qx * ds), int(qy * ds)), 3, (255, 0, 255), -1)
        if state["cizgi"] is not None:
            ax, v = lines[state["cizgi"]]
            Lm, Wm = pitch["FIELD_LENGTH_M"], pitch["FIELD_WIDTH_M"]
            p0, p1 = ((v, 0), (v, Wm)) if ax == 0 else ((0, v), (Lm, v))
            cv2.line(b, (int(pad + p0[0] * s), int(pad + p0[1] * s)), (int(pad + p1[0] * s), int(pad + p1[1] * s)),
                     (255, 0, 255), 3)
        if state["bekleyen"] is not None:
            cv2.circle(a, (int(state["bekleyen"][0] * ds), int(state["bekleyen"][1] * ds)), 6, (0, 0, 255), -1)
        n_line = sum(len(v) for v in line_pts.values())
        msg = ("Simdi SEMADA ayni noktaya tikla" if state["bekleyen"] is not None else
               "CIZGI MODU: goruntude secili cizginin ustune tikla (n: bitir)" if state["cizgi"] is not None else
               f"Nokta: goruntu + semada eslesi | Cizgi: semada cizgiye tikla ({len(img_pts)} eslesme, "
               f"{n_line} cizgi noktasi; f: baska kare, u: geri al, Enter: bitir)")
        cv2.putText(a, msg, (10, 28), 0, 0.7, (255, 255, 255), 2)
        cv2.imshow("Goruntu", a)
        cv2.imshow("Saha semasi", b)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("Kalibrasyon iptal edildi")
        if key == ord("n"):
            state["cizgi"] = None
        if key == ord("f") and next_frame is not None:
            frame = next_frame()
            disp = cv2.resize(frame, None, fx=ds, fy=ds)
        if key == ord("u"):
            if state["bekleyen"] is not None:
                state["bekleyen"] = None
            elif state["sira"]:
                last = state["sira"].pop()
                if last == "nokta":
                    img_pts.pop()
                    fld_pts.pop()
                else:
                    line_pts[last].pop()
        if key in (10, 13) and len(img_pts) >= 4:
            break
    cv2.destroyAllWindows()
    lp = [(lines[k][0], lines[k][1], np.array(v, float)) for k, v in line_pts.items() if v]
    return np.array(img_pts, float), np.array(fld_pts, float), lp


def calibrate_video(video: Path, pitch: dict, frame_idx: int = 0) -> Path:
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    frame = src.read(frame_idx, scale=1.0)
    h, w = frame.shape[:2]
    n = max(1, src.info.frame_count)
    shown = {"i": frame_idx}

    def next_frame():                       # f: videonun %10'u kadar ileri (sona gelince başa döner)
        shown["i"] = (shown["i"] + max(1, n // 10)) % n
        print(f"  kare {shown['i']} ({shown['i'] / src.fps:.0f}. sn)")
        return src.read(shown["i"], scale=1.0)

    print("Görüntüde bir noktaya, sonra şemada aynı noktaya tıkla (köşe, orta çizgi ucu, direk dibi, penaltı noktası).")
    print("Lens bükülmesi için: şemada bir ÇİZGİYE tıkla, görüntüde o çizginin üstüne 5-10 nokta tıkla, n ile bitir.")
    print("Tuşlar: f başka kare (köşeyi oyuncu kapatıyorsa), u geri al, Enter bitir (en az 4 eşleşme), Esc vazgeç.")
    img_pts, fld_pts, line_pts = interactive(frame, pitch, next_frame)
    model = fit(img_pts, fld_pts, (w, h), pitch, Path(video).name, line_pts)
    lens = model.meta.get("lens")
    print(f"Eşleşme {len(img_pts)}, çizgi noktası {sum(len(q) for *_, q in line_pts)}, "
          f"ortalama hata {model.reprojection_error_m:.2f} m" +
          (f" (lens düzeltmeli; düz homografi {model.meta['duz_homografi_hata_m']:.2f} m)" if lens else " (düz homografi)"))
    over = draw_overlay(frame, model, pitch)
    cv2.namedWindow("Kontrol: cizgiler oturuyor mu? (s: kaydet, Esc: vazgec)", cv2.WINDOW_NORMAL)
    while True:
        cv2.imshow("Kontrol: cizgiler oturuyor mu? (s: kaydet, Esc: vazgec)", over)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("Kaydedilmedi")
        if key == ord("s"):
            break
    cv2.destroyAllWindows()
    path = model.save(src.homography_file)
    cv2.imwrite(str(config.OUTPUT_DIR / f"kalibrasyon_{Path(video).stem}.jpg"), over)
    print(f"Kaydedildi: {path}")
    return path


def needs_calibration(video) -> bool:
    """Bu video elle kalibrasyon istiyor ve henüz kalibre edilmemiş mi (SoccerTrack videoları otomatik)."""
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    return bool(src.camera.get("PER_VIDEO_CALIBRATION")) and not src.homography_file.exists()


def _ask_float(prompt: str, default: float | None, ask=input) -> float | None:
    while True:
        txt = ask(f"{prompt}" + (f" [Enter: {default:g}]" if default is not None else " [Enter: tahmin et]") + ": ").strip()
        if not txt:
            return default
        try:
            return float(txt.replace(",", "."))
        except ValueError:
            print("  Sayı gir (ör. 40 ya da 40.5).")


def ensure_calibration(video, length: float | None = None, width: float | None = None, goal: float | None = None,
                       force: bool = False, ask=input) -> bool:
    """
    Yeni bir video ilk kez açılıyorsa (main.py / demo.py) saha ölçülerini sorar ve kalibrasyon aracını açar.
    Kalibrasyon zaten varsa (ve force değilse) hiçbir şey yapmaz. Dönüş: kalibrasyon yapıldı mı.
    """
    from src.preprocessing.video_source import VideoSource

    if not force and not needs_calibration(video):
        return False
    print(f"\n{Path(video).name}: bu video ilk kez açılıyor, sahayı sisteme bir kez tanıtmak gerekiyor (kalibrasyon).")
    print("Saha ölçüleri (bilmiyorsan Enter: halı saha için 40 x 25 m, kale 3 m varsayılır; büyük saha 105 x 68).")
    L = length or _ask_float("  Saha uzunluğu, kaleden kaleye (m)", 40.0, ask)
    W = width or _ask_float("  Saha genişliği (m)", 25.0, ask)
    G = goal or _ask_float("  Kale genişliği (m)", 7.32 if L >= 90 else 3.0, ask)
    # Ceza sahası halı sahada sahadan sahaya değişir ve kalibrasyonda en net görünen çizgidir: biliniyorsa sorulur
    # (Enter: büyük sahanın oranından tahmin; tahmin yanlışsa kalibrasyonda ceza sahası köşelerine tıklama)
    print("  Ceza sahası ölçüsünü biliyorsan gir (kalibrasyonda köşelerine tıklayabilirsin); bilmiyorsan Enter.")
    PD = _ask_float("  Ceza sahası derinliği, kale çizgisinden ön çizgisine (m)", None, ask)
    PW = _ask_float("  Ceza sahası genişliği, iki yan çizgisi arası (m)", None, ask)
    src = VideoSource(video)
    frame = int(0.1 * src.info.frame_count)                 # baştaki logo / boş kareler yerine maçın içinden
    calibrate_video(video, pitch_dims(L, W, G, pa_depth=PD, pa_width=PW), frame)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Yeni saha için elle kalibrasyon (halı saha vb.)")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--uzunluk", type=float, required=True, help="Saha uzunluğu (m, kaleden kaleye)")
    ap.add_argument("--genislik", type=float, required=True, help="Saha genişliği (m)")
    ap.add_argument("--kale", type=float, default=None, help="Kale genişliği (m); verilmezse tahmin")
    ap.add_argument("--ceza-derinlik", type=float, default=None)
    ap.add_argument("--ceza-genislik", type=float, default=None)
    ap.add_argument("--penalti", type=float, default=None, help="Penaltı noktasının kaleye uzaklığı (m)")
    ap.add_argument("--kare", type=int, default=0, help="Kalibrasyon için kullanılacak kare (oyuncusuz an iyi)")
    a = ap.parse_args()
    pitch = pitch_dims(a.uzunluk, a.genislik, a.kale, a.ceza_derinlik, a.ceza_genislik, a.penalti)
    calibrate_video(a.video, pitch, a.kare)


if __name__ == "__main__":
    main()
