"""
Highlight (öne çıkan an) tespiti (Adım 11).

    python -m src.highlights.highlight_detector                 # yan açı
    python -m src.highlights.highlight_detector --camera drone
    python -m src.highlights.highlight_detector --gol           # gol içeren klip

Sinyaller (kare başına, sonra 1 sn yumuşatılır):
  1. HAREKET ENERJİSİ (dokümandaki yöntem): Farneback yoğun optik akışı. İki kare
     arasında her pikselin nereye kaydığını, görüntüyü polinomla yerel olarak
     yaklaşıklayıp hesaplar. Saha içindeki hareket büyüklüklerinin ortalaması =
     "ne kadar hareket var". Kamera titremesi / sabitleme artığı, akışın medyan
     vektörü çıkarılarak temizlenir (tüm görüntü aynı yöne kayıyorsa o kameradır).
  2. TOP HIZI (m/s): Adım 5 top takibinin saha koordinatından; şut ve uzun paslar.
  3. KALEYE YAKINLIK: top kale ağzına ne kadar yakın (exp(-mesafe / 12 m)).
  4. OLAYLAR (Adım 8): gol çok yüksek, korner / aut orta ağırlık.

Sinyaller birbirleriyle karşılaştırılabilsin diye SAĞLAM z-skora çevrilir:
  z = (x - medyan) / (1.4826 * MAD)   (ortalama / std yerine: aykırı anlar
  ölçeği bozmasın diye; MAD = mutlak sapmaların medyanı)
Puan eşiği (HIGHLIGHT_Z_THRESHOLD) aşan aralıklar birleştirilir, önüne / arkasına
pay eklenir, en yüksek puanlılar seçilir.

Değerlendirme: GT'den "önemli anlar" (gol, korner, GT top hızından şut) çıkarılır;
her yöntem için bunların kaçının bir highlight aralığına düştüğü ve videonun
ne kadarının işaretlendiği raporlanır.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import savgol_filter

import config
from src.preprocessing.video_source import VideoSource

FLOW_WIDTH = 960               # optik akış bu genişlikte hesaplanır
FLOW_STEP = 2                  # her 2 karede bir


def goal_mouths() -> list[tuple[float, float]]:
    """İki kale ağzının ortası (saha ölçüleri çağrı anında: farklı ölçülü sahalarda da doğru)."""
    return [(0.0, config.FIELD_WIDTH_M / 2), (config.FIELD_LENGTH_M, config.FIELD_WIDTH_M / 2)]


PROX_SCALE_M = 12.0
BALL_SPEED_CAP = 45.0          # m/s, üstü takip sıçraması
WEIGHTS = {"hareket": 0.5, "tehlike": 0.5, "kaleye_yakin": 1.0}
DANGER_SCALE_M = 20.0
DANGER_REF = 5.0
EVENT_BONUS = {"GOL": 6.0, "KORNER": 2.0, "AUT": 1.0, "KORNER/AUT": 1.5, "TAÇ": 0.0}
EVENT_SPAN_SEC = 3.0           # olay bonusu olaydan önce / sonra bu kadar
MERGE_GAP_SEC = 3.0
MIN_LEN_SEC = 1.0
PAD_BEFORE_SEC, PAD_AFTER_SEC = 3.0, 2.0
TOP_FRAC = 0.08                # videonun en yüksek puanlı %8'i aday
SEC_PER_HIGHLIGHT = 30.0       # her 30 sn'ye en fazla bir highlight


# ---------------------------------------------------------------------------
# Sinyaller
# ---------------------------------------------------------------------------
def motion_energy(source: VideoSource) -> pd.Series:
    """Kare -> saha içindeki (kamera hareketi çıkarılmış) ortalama optik akış büyüklüğü."""
    cache = config.OUTPUT_DIR / "cache" / f"motion_{source.video.stem}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0).iloc[:, 0]
    s = FLOW_WIDTH / source.info.width
    field = None
    prev, vals = None, {}
    for idx, frame in source.frames(step=FLOW_STEP, scale=s):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if field is None:
            field = _field_mask_from_model(source, g.shape, s)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            v = flow[field > 0]
            v = v - np.median(v, axis=0)                     # kamera titremesi
            vals[idx] = float(np.linalg.norm(v, axis=1).mean())
        prev = g
    out = pd.Series(vals, name="hareket")
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache)
    return out


def _field_mask_from_model(source: VideoSource, shape: tuple[int, int], s: float) -> np.ndarray:
    """Saha dikdörtgeninin (biraz payla) görüntüdeki çokgeni."""
    m = source.field_model()
    L, W, pad = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M, 3.0
    corners = np.array([[-pad, -pad], [L + pad, -pad], [L + pad, W + pad], [-pad, W + pad]], float)
    poly = (m.to_image(corners) * s).astype(np.int32)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    return (x - med) / (mad if mad > 1e-9 else 1.0)


def ball_signals(ball_field: pd.DataFrame, fps: float, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ball_field: frame, fx, fy (bilinen kareler).
    Dönüş: top hızı (m/s), kaleye yakınlık (0-1), TEHLİKE.
    Tehlike = hız x max(0, cos(hareket yönü, kaleye yön)) x exp(-kaleye uzaklık / 20 m):
    hızlı ama kaleye doğru olmayan paslar ve kaleden uzak vuruşlar düşük kalır; şut yüksek.
    """
    speed, prox, danger = np.full(n, np.nan), np.zeros(n), np.zeros(n)
    b = ball_field.dropna().sort_values("frame")
    if len(b) < 5:
        return np.zeros(n), prox, danger
    f = b.frame.to_numpy()
    seg = np.concatenate([[0], np.cumsum(np.diff(f) != 1)])
    win = int(0.4 * fps) | 1
    for sg in np.unique(seg):
        m = seg == sg
        x, y = b.fx.to_numpy()[m], b.fy.to_numpy()[m]
        if len(x) > win:
            x, y = savgol_filter(x, win, 2), savgol_filter(y, win, 2)
        v = np.concatenate([[0.0], np.hypot(np.diff(x), np.diff(y)) * fps])
        # Fiziksel olarak imkânsız hız = takip sıçraması: sınıra kırpmak yan açıda karelerin
        # %10'unu "45 m/s" yapıp sahte highlight üretiyordu -> geçersiz (0) say
        speed[f[m]] = np.where(v <= BALL_SPEED_CAP, v, 0.0)
        dists = np.array([np.hypot(x - gx, y - gy) for gx, gy in goal_mouths()])       # (2, k)
        d = dists.min(0)
        prox[f[m]] = np.exp(-d / PROX_SCALE_M)
        g = np.array(goal_mouths())[dists.argmin(0)]                                    # en yakın kale
        if len(x) < 2:                                                                # tek karelik parça
            continue
        vx, vy = np.gradient(x), np.gradient(y)
        gx_, gy_ = g[:, 0] - x, g[:, 1] - y
        cos = (vx * gx_ + vy * gy_) / (np.hypot(vx, vy) * np.hypot(gx_, gy_) + 1e-9)
        danger[f[m]] = speed[f[m]] * np.clip(cos, 0, 1) * np.exp(-d / DANGER_SCALE_M)
    return np.nan_to_num(speed, nan=0.0), prox, danger


def score_timeline(n: int, fps: float, motion: pd.Series, ball_field: pd.DataFrame | None,
                   events: pd.DataFrame | None, method: str = "birlesik") -> pd.DataFrame:
    """Kare başına sinyaller ve puan. method: 'hareket' (doküman) veya 'birlesik'."""
    t = pd.DataFrame(index=np.arange(n))
    t["hareket"] = motion.reindex(t.index).interpolate(limit_direction="both").to_numpy()
    sm = lambda x: uniform_filter1d(np.nan_to_num(x), max(1, int(fps)))     # 1 sn yumuşatma
    t["z_hareket"] = robust_z(sm(t.hareket.to_numpy()))
    if method == "hareket" or ball_field is None:
        t["puan"] = t.z_hareket
        return t
    spd, prox, danger = ball_signals(ball_field, fps, n)
    t["top_hizi"], t["kaleye_yakin"], t["tehlike"] = spd, prox, danger
    # Şut ~0.3 sn sürer: 1 sn ORTALAMA onu eritir; 1 sn içindeki EN BÜYÜK değer kullanılır
    # Tehlike çoğu karede ~0: medyan/MAD sıfıra yakın, sağlam z-skor patlıyor (puanlar 30'a
    # çıktı). Fiziksel referansla ölçeklenir: 10 m'den kaleye 16 m/s şut ~ 10 -> 1 birim.
    t["z_tehlike"] = maximum_filter1d(danger, max(1, int(fps))) / DANGER_REF
    t["puan"] = (WEIGHTS["hareket"] * t.z_hareket + WEIGHTS["tehlike"] * t.z_tehlike
                 + WEIGHTS["kaleye_yakin"] * sm(prox))
    t["olay"] = ""
    if events is not None and len(events):
        span = int(EVENT_SPAN_SEC * fps)
        for e in events.itertuples():
            a, b_ = max(0, int(e.frame) - span), min(n, int(e.frame) + span)
            t.loc[a:b_ - 1, "puan"] += EVENT_BONUS.get(e.event, 0.0)
            if EVENT_BONUS.get(e.event, 0.0) > 0:
                t.loc[int(e.frame), "olay"] = e.event
    return t


def find_highlights(t: pd.DataFrame, fps: float, thresh: float = config.HIGHLIGHT_Z_THRESHOLD,
                    max_n: int | None = None) -> pd.DataFrame:
    """
    Eşik üstü aralıklar: birleştir, kısa olanları at, pay ekle, en yüksek puanlıları seç.
    Eşik = min(sabit eşik, videonun en yüksek TOP_FRAC'lık puan dilimi): sakin bir maçta da
    en heyecanlı anlar seçilir; sabit eşiği aşan anlar her zaman aday. Sayı sınırı:
    her SEC_PER_HIGHLIGHT saniyeye en fazla bir highlight.
    """
    n = len(t)
    thresh = min(thresh, float(np.percentile(t.puan, 100 * (1 - TOP_FRAC))))
    if max_n is None:
        max_n = max(1, int(np.ceil(n / fps / SEC_PER_HIGHLIGHT)))
    above = t.puan.to_numpy() > thresh
    runs, i = [], 0
    while i < n:
        if above[i]:
            j = i
            while j < n and above[j]:
                j += 1
            runs.append([i, j - 1])
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= MERGE_GAP_SEC * fps:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    rows = []
    for a, b in merged:
        if b - a + 1 < MIN_LEN_SEC * fps:
            continue
        seg = t.iloc[a:b + 1]
        peak = int(seg.puan.idxmax())
        reason = _reason(t, a, b)
        s, e = max(0, a - int(PAD_BEFORE_SEC * fps)), min(n - 1, b + int(PAD_AFTER_SEC * fps))
        rows.append({"bas_kare": s, "bit_kare": e, "zirve_kare": peak, "bas_sn": round(s / fps, 1),
                     "bit_sn": round(e / fps, 1), "zirve_sn": round(peak / fps, 1),
                     "puan": round(float(seg.puan.max()), 2), "neden": reason})
    h = pd.DataFrame(rows, columns=["bas_kare", "bit_kare", "zirve_kare", "bas_sn", "bit_sn", "zirve_sn",
                                    "puan", "neden"])
    h = h.nlargest(max_n, "puan").sort_values("bas_kare").reset_index(drop=True)
    # Paylar eklenince örtüşen aralıklar tek highlight (aynı atak)
    out = []
    for r in h.to_dict("records"):
        if out and r["bas_kare"] <= out[-1]["bit_kare"]:
            o = out[-1]
            if r["puan"] > o["puan"]:
                o.update(zirve_kare=r["zirve_kare"], zirve_sn=r["zirve_sn"], puan=r["puan"])
            o["neden"] = " + ".join(dict.fromkeys((o["neden"] + " + " + r["neden"]).split(" + ")))
            o["bit_kare"], o["bit_sn"] = max(o["bit_kare"], r["bit_kare"]), max(o["bit_sn"], r["bit_sn"])
        else:
            out.append(r)
    return pd.DataFrame(out, columns=h.columns)


def _reason(t: pd.DataFrame, a: int, b: int) -> str:
    seg = t.iloc[a:b + 1]
    parts = []
    if "olay" in seg and (seg.olay != "").any():
        parts.append(", ".join(sorted(set(seg.olay[seg.olay != ""]))))
    if "kaleye_yakin" in seg and seg.kaleye_yakin.max() > 0.4:
        parts.append("kale önü")
    if "z_tehlike" in seg and seg.z_tehlike.max() > 1.0:
        parts.append(f"kaleye hızlı top ({seg.top_hizi.max():.0f} m/s)")
    if seg.z_hareket.max() > config.HIGHLIGHT_Z_THRESHOLD:
        parts.append("yoğun hareket")
    return " + ".join(parts) or "—"


# ---------------------------------------------------------------------------
# Doğrulama: GT'den önemli anlar
# ---------------------------------------------------------------------------
def gt_key_moments(video, cam: str, drone_video, fps: float, n: int) -> pd.DataFrame:
    """Gol / korner (GT olayları) + şut (GT top: >= 12 m/s, kaleye doğru, kaleye <= 30 m)."""
    from src.evaluation.eval_events import global_start, gt_events
    from src.evaluation.soccertrack import load_ball_gt

    dsrc = VideoSource(drone_video)
    shift = global_start(drone_video, "drone") - global_start(video, cam)
    ev = gt_events(drone_video, dsrc.fps)
    ev = ev[ev.event.isin(["GOL", "KORNER", "KORNER/AUT"])][["frame", "event"]].copy()
    ev["frame"] += shift

    ball = load_ball_gt(drone_video, dsrc)
    ok = ball.x.notna().to_numpy()
    F = dsrc.field_model().to_field(ball.loc[ok, ["x", "y"]].to_numpy())
    b = pd.DataFrame({"frame": ball.index[ok].to_numpy(), "fx": F[:, 0], "fy": F[:, 1]})
    spd, _, _ = ball_signals(b, dsrc.fps, int(b.frame.max()) + 1)
    shots = []
    bb = b.set_index("frame")
    last = -10 ** 9
    for f in np.nonzero(spd >= 12)[0]:
        if f not in bb.index or f - 3 not in bb.index or f - last < 3 * dsrc.fps:
            continue
        p, q = bb.loc[f, ["fx", "fy"]].to_numpy(), bb.loc[f - 3, ["fx", "fy"]].to_numpy()
        v = p - q
        for gx, gy in goal_mouths():
            g = np.array([gx, gy]) - p
            if np.linalg.norm(g) <= 30 and v @ g / (np.linalg.norm(v) * np.linalg.norm(g) + 1e-9) > 0.8:
                shots.append((f + shift, "ŞUT"))
                last = f
                break
    out = pd.concat([ev, pd.DataFrame(shots, columns=["frame", "event"])], ignore_index=True)
    return out[(out.frame >= 0) & (out.frame < n)].sort_values("frame").reset_index(drop=True)


def evaluate(h: pd.DataFrame, moments: pd.DataFrame, n: int, fps: float) -> dict:
    tol = int(2 * fps)
    hit = [((h.bas_kare - tol <= f) & (f <= h.bit_kare + tol)).any() for f in moments.frame]
    covered = int((h.bit_kare - h.bas_kare + 1).sum()) if len(h) else 0
    return {"önemli an": len(moments), "yakalanan": int(sum(hit)),
            "duyarlılık": round(float(np.mean(hit)), 2) if len(hit) else float("nan"),
            "highlight sayısı": len(h), "işaretlenen süre": f"%{100 * covered / n:.0f}"}


# ---------------------------------------------------------------------------
# Çıktılar: küçük resimler + özet video
# ---------------------------------------------------------------------------
def save_thumbnails(source: VideoSource, h: pd.DataFrame, path) -> None:
    cells = []
    for r in h.itertuples():
        img = source.read(int(r.zirve_kare), scale=640 / source.info.width if source.info.width > 1600 else None)
        img = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
        cv2.rectangle(img, (0, 0), (640, 44), (0, 0, 0), -1)
        txt = f"{r.zirve_sn:.1f}s  puan {r.puan:.1f}"
        cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, _ascii(r.neden)[:70], (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1,
                    cv2.LINE_AA)
        cells.append(img)
    if not cells:
        return
    h0 = max(c.shape[0] for c in cells)
    cells = [cv2.copyMakeBorder(c, 0, h0 - c.shape[0], 0, 0, cv2.BORDER_CONSTANT) for c in cells]
    while len(cells) % 2:
        cells.append(np.zeros_like(cells[0]))
    grid = np.vstack([np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)])
    cv2.imwrite(str(path), grid)


def save_reel(source: VideoSource, h: pd.DataFrame, path) -> None:
    """Highlight aralıklarını orijinal videodan kesip uç uca ekler (ffmpeg).
    Dosya zamanı = kare / dosyanın BİLDİRDİĞİ fps (drone dosyası 29.97 der, gerçek 25)."""
    from src.preprocessing.frame_utils import _run_ffmpeg

    parts = []
    tmp_dir = path.parent / "tmp_reel"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ffps = source.info.fps
    for k, r in enumerate(h.itertuples()):
        p = tmp_dir / f"p{k:02d}.mp4"
        _run_ffmpeg(["-ss", f"{r.bas_kare / ffps:.3f}", "-i", str(source.video), "-t",
                     f"{(r.bit_kare - r.bas_kare) / ffps:.3f}", "-vf", "scale=1600:-2",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-an", str(p)])
        parts.append(p)
    if parts:
        lst = tmp_dir / "list.txt"
        lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
        _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(path)])
    for p in tmp_dir.iterdir():
        p.unlink()
    tmp_dir.rmdir()


def _ascii(t: str) -> str:
    return t.translate(str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC"))


# ---------------------------------------------------------------------------
def detect(source: VideoSource):
    """Tüm sinyaller + highlight listesi (birleşik yöntem). Dönüş: (zaman çizelgesi, highlight'lar, olaylar)."""
    from src.detection.player_detector import detect_video_players
    from src.events.boundary_detector import airborne_frames, events_from_track
    from src.tracking.ball_tracker import ball_candidates_for, track_ball
    from src.tracking.player_tracker import track_players

    fps, model = source.fps, source.field_model()
    n = source.info.frame_count
    motion = motion_energy(source)
    tracks = track_players(detect_video_players(source), model, fps, source.camera)
    ball = track_ball(source, tracks)
    known = ball[ball.status.isin(["detected", "predicted", "held"])]
    F = model.to_field(known[["x", "y"]].to_numpy())
    ball_field = pd.DataFrame({"frame": known.frame.to_numpy(), "fx": F[:, 0], "fy": F[:, 1]})
    air = None
    if source.camera.get("EVENT_USE_AIRBORNE"):
        air = airborne_frames(ball, ball_candidates_for(source), model, config.EVENT_AIRBORNE_RATIO)
    events = events_from_track(ball, model, fps, tracks, min_out_sec=source.camera.get("EVENT_MIN_OUT_SEC"),
                               airborne=air, candidates=ball_candidates_for(source),
                             statuses=source.camera.get("EVENT_TRACK_STATUSES"))
    from src.tracking.multicam import partner_ball_field, partner_events
    pe = partner_events(source, n, log=lambda *a: None)                 # çift kamera: drone kararları
    if pe is not None:
        events = pe
        ball_field = partner_ball_field(source, n)[["frame", "fx", "fy"]]
    t = score_timeline(n, fps, motion, ball_field, events)
    return t, find_highlights(t, fps), events, motion, ball_field


def main() -> None:
    from src.analytics.distance_speed import show

    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    ap.add_argument("--gol", action="store_true", help="gol içeren klip")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-video", action="store_true", help="özet video kesme")
    args = ap.parse_args()
    vids = config.GOAL_VIDEOS if args.gol else config.TEST_VIDEOS
    source = VideoSource(vids[args.camera])
    fps, n = source.fps, source.info.frame_count
    print("Sinyaller hesaplanıyor (ilk seferde optik akış birkaç dakika sürer)...")
    t, h, events, motion, ball_field = detect(source)

    out = config.OUTPUT_DIR / "highlights"
    out.mkdir(parents=True, exist_ok=True)
    stem = source.video.stem
    print("\nHighlight'lar (birleşik yöntem):")
    print(h[["bas_sn", "bit_sn", "zirve_sn", "puan", "neden"]].to_string(index=False) if len(h) else "  (yok)")
    h.to_csv(out / f"highlight_{stem}.csv", index=False)
    save_thumbnails(source, h, out / f"highlight_{stem}.jpg")

    # Doğrulama: dokümandaki yöntem (sadece hareket) ile birleşik yöntem
    try:
        moments = gt_key_moments(source.video, args.camera, vids["drone"], fps, n)
        print("\nGT önemli anlar:", ", ".join(f"{f / fps:.1f}s {e}" for f, e in zip(moments.frame, moments.event))
              or "(yok)")
        h_motion = find_highlights(score_timeline(n, fps, motion, None, None, "hareket"), fps)
        print("  sadece hareket (doküman):", evaluate(h_motion, moments, n, fps))
        print("  birleşik               :", evaluate(h, moments, n, fps))
    except (FileNotFoundError, ValueError, KeyError) as e:
        print("GT karşılaştırması yapılamadı:", e)

    if not args.no_video and len(h):
        print("Özet video kesiliyor...")
        save_reel(source, h, out / f"ozet_{stem}.mp4")
    print("Kaydedildi:", out)
    if not args.no_window:
        reel = out / f"ozet_{stem}.mp4"
        # Asıl çıktı özet video: highlight anları uç uca (varsa onu, yoksa küçük resimleri aç)
        show(reel if reel.exists() and not args.no_video else out / f"highlight_{stem}.jpg")


if __name__ == "__main__":
    main()
