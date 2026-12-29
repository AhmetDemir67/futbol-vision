"""
Oyuncu tespiti değerlendirmesi (Adım 6, SoccerTrack ground-truth ile).

    python -m src.evaluation.eval_players --step 10                 # yan açı, hızlı örneklem
    python -m src.evaluation.eval_players --camera drone --step 10
    python -m src.evaluation.eval_players --full                    # tüm video (önbellekli)

Eşleştirme: her karede tespitler ile GT oyuncular arasında Macar algoritması
(scipy linear_sum_assignment); zemin konumları arası mesafe <= GT kutu
boyutunun yarısı ise eşleşme doğru sayılır.
  kesinlik (precision) : tespitlerin kaçı gerçek bir oyuncu
  duyarlılık (recall)  : gerçek oyuncuların kaçı bulundu
  takım doğruluğu      : eşleşen oyuncuların takımı doğru mu (küme -> GT takım
                         eşlemesi çoğunluk oyuyla yapılır)
Not: hakemler GT'de etiketli değil; hakem tespitleri yanlış pozitif sayılır.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import config
from src.detection.player_detector import TEAM_OTHER, PlayerDetector, assign_teams, detect_video_players
from src.evaluation.soccertrack import load_players_gt
from src.preprocessing.video_source import VideoSource


def gt_anchors(source: VideoSource) -> pd.DataFrame:
    gt = load_players_gt(source.video, source)
    if source.camera.get("PLAYER_ANCHOR") == "center":
        gt["ax"], gt["ay"], gt["tol"] = gt.left + gt.w / 2, gt.top + gt.h / 2, 0.5 * gt.w
    else:
        gt["ax"], gt["ay"], gt["tol"] = gt.x_foot, gt.y_foot, 0.5 * gt.h
    return gt


def match(det: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Kare kare eşleştirme. Dönüş: eşleşen (det satırı, GT satırı) çiftleri."""
    pairs = []
    dg = dict(tuple(det.groupby("frame")))
    for f, g in gt.groupby("frame"):
        d = dg.get(f)
        if d is None or not len(d):
            continue
        D = np.hypot(d.x.to_numpy()[:, None] - g.ax.to_numpy()[None, :],
                     d.y.to_numpy()[:, None] - g.ay.to_numpy()[None, :])
        ok = D <= g.tol.to_numpy()[None, :]
        r, c = linear_sum_assignment(np.where(ok, D, 1e6))
        for i, j in zip(r, c):
            if ok[i, j]:
                pairs.append((d.index[i], g.index[j]))
    return pd.DataFrame(pairs, columns=["det", "gt"])


def evaluate(video, step: int = 10, full: bool = False) -> dict:
    source = VideoSource(video)
    if full:
        det = detect_video_players(source)
    else:
        pdet = PlayerDetector.for_source(source)
        rows = []
        for idx, frame in source.frames(step=step):
            rows += [(idx, d.x, d.y, d.left, d.top, d.w, d.h, *d.color) for d in pdet.detect(frame)]
        det = pd.DataFrame(rows, columns=["frame", "x", "y", "left", "top", "w", "h", "L", "a", "b"])
        det["team"] = assign_teams(det, source.camera)
    gt = gt_anchors(source)
    gt = gt[gt.frame.isin(det.frame.unique())]
    m = match(det, gt)

    # Takım: tespit kümesi (0/1) -> GT takımı eşlemesi çoğunluk oyuyla
    mt = pd.DataFrame({"pred": det.loc[m["det"], "team"].to_numpy(), "true": gt.loc[m["gt"], "team"].to_numpy()})
    teams = mt[mt.pred != TEAM_OTHER]
    direct = (teams.pred == teams.true).mean() if len(teams) else np.nan
    team_acc = max(direct, 1 - direct) if len(teams) else np.nan

    n_frames = det.frame.nunique()
    return {
        "kare": n_frames,
        "GT oyuncu / kare": len(gt) / n_frames,
        "tespit / kare": len(det) / n_frames,
        "kesinlik": len(m) / max(1, len(det)),
        "duyarlılık": len(m) / max(1, len(gt)),
        "takım doğruluğu": team_acc,
        "'diğer' etiketli": float((mt.pred == TEAM_OTHER).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--full", action="store_true", help="Tüm video (önbelleğe alınır)")
    args = ap.parse_args()
    r = evaluate(config.TEST_VIDEOS[args.camera], args.step, args.full)
    for k, v in r.items():
        print(f"{k:18s}: {v:.3f}" if isinstance(v, float) else f"{k:18s}: {v}")


if __name__ == "__main__":
    main()
