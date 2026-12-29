"""
Top tespiti değerlendirmesi (SoccerTrack ground-truth ile).

    python -m src.evaluation.eval_ball --step 5                   # yan açı
    python -m src.evaluation.eval_ball --step 5 --camera drone    # drone
    python -m src.evaluation.eval_ball --step 5 --no-hough        # HoughCircles etkisini ölç

Metrikler:
  top-1 isabet : en yüksek puanlı aday GT'ye yakın mı
  top-k isabet : GT topu aday listesinde var mı (takip modülünün ulaşabileceği üst sınır)
  "görünür" kareler: GT top merkezi hiçbir oyuncu kutusunun içinde değil ve
  top kadraj içinde (GT alt kenara yapışık değil)
  (doküman kriteri: occlusion kareleri hariç >= %70)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.detection.ball_detector import BallDetector
from src.evaluation.soccertrack import load_ball_gt, load_players_gt
from src.preprocessing.video_source import VideoSource

OUT_OF_VIEW_MARGIN_PX = 25  # GT görüntü kenarına bu kadar yakınsa top kadraj dışı sayılır


def out_of_view(gt: pd.DataFrame, source: VideoSource) -> pd.Series:
    """
    GT top görüntü kenarına yapışık mı. Yan açıda taç sırasında top kameranın
    altında kalıyor ve anotasyon alt kenara sabitleniyor (görsel olarak doğrulandı).
    """
    m, w, h = OUT_OF_VIEW_MARGIN_PX, source.info.width, source.info.height
    return (gt.y >= h - m) | (gt.y < m) | (gt.x < m) | (gt.x >= w - m)


def occluded_frames(ball: pd.DataFrame, players: pd.DataFrame) -> set[int]:
    occ = set()
    for f, g in players.groupby("frame"):
        if f not in ball.index:
            continue
        b = ball.loc[f]
        inside = (b.x >= g.left) & (b.x <= g.left + g.w) & (b.y >= g.top) & (b.y <= g.top + g.h)
        if inside.any():
            occ.add(int(f))
    return occ


def evaluate(video=config.DEFAULT_VIDEO, step: int = 5, use_hough: bool = True) -> pd.DataFrame:
    source = VideoSource(video)
    det = BallDetector.for_source(source, use_hough=use_hough)
    gt = load_ball_gt(video, source)
    occ = occluded_frames(gt, load_players_gt(video, source))
    oov = out_of_view(gt, source)

    rows = []
    t0 = time.time()
    for idx, frame in source.frames(step=step):
        g = gt.loc[idx]
        if np.isnan(g.x):      # anotasyonu olmayan kare
            continue
        cands = det.detect_candidates(frame)
        tol = max(10.0, float(max(g.w, g.h)))   # tam çözünürlük piksel
        dists = [np.hypot(c.x - g.x, c.y - g.y) for c in cands]
        rows.append({
            "frame": idx,
            "n_cands": len(cands),
            "top1": bool(dists and dists[0] <= tol),
            "topk": bool(dists and min(dists) <= tol),
            "top1_err": dists[0] if dists else np.nan,
            "occluded": idx in occ,
            # GT alt kenara yapışık: top kameranın altında, kadraj dışında (görsel olarak doğrulandı)
            "out_of_view": bool(oov[idx]),
        })
    df = pd.DataFrame(rows)
    df.attrs["sec_per_frame"] = (time.time() - t0) / max(1, len(df))
    return df


def summarize(df: pd.DataFrame) -> str:
    vis = df[~df.occluded & ~df.out_of_view]
    lines = [
        f"Değerlendirilen kare     : {len(df)} (görünür: {len(vis)}, oyuncu arkasında: "
        f"{int(df.occluded.sum())}, kadraj dışı: {int((df.out_of_view & ~df.occluded).sum())})",
        f"Kare başına süre         : {df.attrs.get('sec_per_frame', float('nan')) * 1000:.0f} ms",
        f"Ort. aday sayısı         : {df.n_cands.mean():.1f}",
        f"Top-1 isabet (tümü)      : {df.top1.mean():.1%}",
        f"Top-1 isabet (görünür)   : {vis.top1.mean():.1%}",
        f"Top-k isabet (görünür)   : {vis.topk.mean():.1%}   <- takip ile ulaşılabilecek üst sınır",
        f"Hiç aday yok (görünür)   : {(vis.n_cands == 0).mean():.1%}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--no-hough", action="store_true")
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    ap.add_argument("--video", default=None, help="Varsayılan: kameranın test videosu")
    args = ap.parse_args()
    video = args.video or config.TEST_VIDEOS[args.camera]
    df = evaluate(video, step=args.step, use_hough=not args.no_hough)
    print(summarize(df))
    out = config.OUTPUT_DIR / "eval"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"ball_eval_{Path(video).stem}{'_nohough' if args.no_hough else ''}.csv", index=False)


if __name__ == "__main__":
    main()
