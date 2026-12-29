"""
Elle etiketlenmiş videolarda ölçüm (halı saha gibi hazır "doğru cevabı" olmayan yeni veriler).

Etiketler src/ui/label_tool.py ile oluşturulur ve data/labels/ altında durur:
  <video>_top.csv     frame, x, y, durum      (durum: gorunur / gorunmuyor / kadraj_disi; x, y tam çöz. px)
  <video>_oyuncu.csv  frame, x, y, takim      (oyuncunun ayak noktası; takim: 0 / 1 / 2 = diğer: kaleci, hakem)
  <video>_olay.csv    frame, t_sec, event, detail   (event: GOL / TAÇ / KORNER / AUT)

Ölçüler SoccerTrack'tekilerle aynı mantıkta:
  top    : top görünürken sistemin konumu etiketin yakınında mı (tolerans: max(10 px, 2 x beklenen top çapı))
  oyuncu : tespit kesinlik / duyarlılık (ayak noktası, tolerans: beklenen oyuncu boyunun yarısı) + takım doğruluğu
  olay   : eval_events.match_events ile (aynı tür, zaman farkı <= MATCH_SEC)

    python -m src.evaluation.eval_labels --video data/yeni_veri/HS_saha_1.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import config

LABEL_DIR = config.DATA_DIR / "labels"
BALL_STATES = ("gorunur", "gorunmuyor", "kadraj_disi")


def label_path(video, kind: str) -> Path:
    """kind: top / oyuncu / olay."""
    return LABEL_DIR / f"{Path(video).stem}_{kind}.csv"


def load_labels(video, kind: str) -> pd.DataFrame | None:
    p = label_path(video, kind)
    return pd.read_csv(p) if p.exists() else None


def save_labels(df: pd.DataFrame, video, kind: str) -> Path:
    p = label_path(video, kind)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("frame").to_csv(p, index=False)
    return p


# ---------------------------------------------------------------------------
# Ölçüler (sistem çıktısı + etiket -> sayılar); videodan bağımsız, test edilebilir
# ---------------------------------------------------------------------------
def score_ball(ball_track: pd.DataFrame, labels: pd.DataFrame, tol_px: np.ndarray | float = 10.0,
               statuses=("detected", "predicted", "held")) -> dict:
    """
    ball_track: frame, x, y, status (sistem). labels: frame, x, y, durum. tol_px: etiket başına tolerans.
    görünür isabet: top görünürken sistemin konumu tolerans içinde; görünür kayıp: sistem konum vermemiş;
    yanlış konum: sistem konum vermiş ama top orada değil (görünmüyor / kadraj dışıyken konum vermek de yanlış).
    """
    t = ball_track.set_index("frame")
    lab = labels.reset_index(drop=True).copy()
    lab["tol"] = np.broadcast_to(np.asarray(tol_px, float), len(lab)) if len(lab) else []
    rows = []
    for r in lab.itertuples():
        given = r.frame in t.index and t.at[r.frame, "status"] in statuses and np.isfinite(t.at[r.frame, "x"])
        err = np.hypot(t.at[r.frame, "x"] - r.x, t.at[r.frame, "y"] - r.y) if given and r.durum == "gorunur" else np.nan
        rows.append((r.durum, given, err, r.tol))
    d = pd.DataFrame(rows, columns=["durum", "verildi", "hata", "tol"])
    vis = d[d.durum == "gorunur"]
    giv = d[d.verildi]
    wrong = (giv.durum != "gorunur") | (giv.hata > giv.tol)
    return {"etiketli kare": len(d), "görünür kare": len(vis),
            "görünür isabet": float((vis.hata <= vis.tol).mean()) if len(vis) else np.nan,
            "görünür kayıp": float((~vis.verildi).mean()) if len(vis) else np.nan,
            "yanlış konum": float(wrong.mean()) if len(giv) else 0.0,
            "ort. hata (px)": float(vis.hata[vis.hata <= vis.tol].mean()) if len(vis) else np.nan}


def score_players(dets: pd.DataFrame, labels: pd.DataFrame, tol_px: np.ndarray | float) -> dict:
    """
    dets: frame, x, y, team (sistem; ayak noktası). labels: frame, x, y, takim. Kare kare Macar eşleştirme
    (tolerans içinde). Takım doğruluğu: sistem takım numarası etiketle en çok örtüşecek şekilde eşlenir
    (sistemin "0" takımı etiketin "1"i olabilir); "diğer" (2) ayrı sınıf.
    """
    lab = labels.reset_index(drop=True).copy()
    lab["tol"] = np.broadcast_to(np.asarray(tol_px, float), len(lab)) if len(lab) else []
    tp, pairs = 0, []
    dg = {f: g for f, g in dets.groupby("frame")}
    for f, g in lab.groupby("frame"):
        d = dg.get(f)
        if d is None or not len(d):
            continue
        D = np.hypot(d.x.to_numpy()[:, None] - g.x.to_numpy()[None], d.y.to_numpy()[:, None] - g.y.to_numpy()[None])
        ok = D <= g.tol.to_numpy()[None]
        r, c = linear_sum_assignment(np.where(ok, D, 1e9))
        for i, j in zip(r, c):
            if ok[i, j]:
                tp += 1
                pairs.append((int(d.team.iloc[i]), int(g.takim.iloc[j])))
    p = pd.DataFrame(pairs, columns=["sistem", "etiket"])
    acc = np.nan
    if len(p):
        direct = (p.sistem == p.etiket).mean()
        swapped = (p.sistem.map({0: 1, 1: 0}).fillna(p.sistem) == p.etiket).mean()
        acc = float(max(direct, swapped))
    n_frames = lab.frame.nunique()
    n_det = sum(len(dg[f]) for f in lab.frame.unique() if f in dg)
    return {"etiketli kare": n_frames, "etiketli oyuncu": len(lab), "bulunan": n_det, "doğru": tp,
            "kesinlik": tp / max(1, n_det), "duyarlılık": tp / max(1, len(lab)), "takım doğruluğu": acc}


def expected_height_px(source, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ayak noktası (x, y; tam çöz. px) zeminde duran oyuncunun beklenen boyu (px): yatay ölçek x boy."""
    fm = source.field_model()
    F = fm.to_field(np.stack([x, y], axis=1))
    ppm = np.linalg.norm(fm.to_image(F + [0.5, 0]) - fm.to_image(F - [0.5, 0]), axis=1)
    return source.camera.get("PLAYER_HEIGHT_M") * ppm


def score_events(events: pd.DataFrame, labels: pd.DataFrame, fps: float) -> dict:
    from src.evaluation.eval_events import match_events
    return match_events(events.reset_index(drop=True), labels.reset_index(drop=True), fps)


# ---------------------------------------------------------------------------
# Videoda
# ---------------------------------------------------------------------------
def evaluate(video) -> dict:
    """Videoda bulunan bütün etiket türleri için ölçüm (pipeline.analyze ile aynı hesap)."""
    from src.pipeline import analyze

    R = analyze(video, log=lambda *a: None)
    src, model = R["source"], R["model"]
    out = {}
    lb = load_labels(video, "top")
    if lb is not None and len(lb):
        F = model.to_field(lb[["x", "y"]].to_numpy(float))
        diam = np.linalg.norm(model.to_image(F + [0.11, 0]) - model.to_image(F - [0.11, 0]), axis=1)
        out["top"] = score_ball(R["ball_track"], lb, np.maximum(10.0, 2 * np.nan_to_num(diam)))
    lp = load_labels(video, "oyuncu")
    if lp is not None and len(lp):
        from src.detection.player_detector import detect_video_players
        det = detect_video_players(src, progress=False)
        tol = 0.5 * expected_height_px(src, lp.x.to_numpy(float), lp.y.to_numpy(float))
        out["oyuncu"] = score_players(det, lp, tol)
    le = load_labels(video, "olay")
    if le is not None and len(le):
        out["olay"] = score_events(R["events"], le, src.fps)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Elle etiketli videoda ölçüm")
    ap.add_argument("--video", type=Path, required=True)
    a = ap.parse_args()
    res = evaluate(a.video)
    if not res:
        print(f"Etiket yok: {LABEL_DIR}/{a.video.stem}_(top|oyuncu|olay).csv")
    for kind, r in res.items():
        print(f"== {kind}")
        for k, v in r.items():
            print(f"  {k:22s}: {v:.3f}" if isinstance(v, float) else f"  {k:22s}: {v}")


if __name__ == "__main__":
    main()
