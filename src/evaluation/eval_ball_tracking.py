"""
Top takibi değerlendirmesi (Adım 5).

    python -m src.evaluation.eval_ball_tracking                  # yan açı
    python -m src.evaluation.eval_ball_tracking --camera drone   # drone

Önbellekteki top adayları (yoksa hesaplanır) üzerinde üç yöntem karşılaştırılır:
  - tek kare   : her karede en yüksek puanlı aday (takip yok, Adım 4)
  - çevrimiçi  : Kalman + kapı
  - çevrimdışı : dinamik programlama + Kalman/RTS

Metrikler (GT'ye mesafe <= max(10 px, top kutusu)):
  görünür isabet   : top görünürken verilen konum doğru mu (doküman kriteri >= %70)
  örtülü isabet    : top oyuncu arkasındayken tahmin doğru mu (tolerans x2)
  kayıp oranı      : sistemin "bilmiyorum" dediği görünür kareler
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.evaluation.eval_ball import occluded_frames, out_of_view
from src.evaluation.soccertrack import load_ball_gt, load_players_gt
from src.preprocessing.video_source import VideoSource
from src.tracking.ball_tracker import LOST, ball_candidates_for, track_ball_offline, track_ball_online


def single_frame(candidates) -> pd.DataFrame:
    rows = [(f, c[0].x, c[0].y, "detected") if c else (f, np.nan, np.nan, LOST)
            for f, c in sorted(candidates.items())]
    return pd.DataFrame(rows, columns=["frame", "x", "y", "status"])


def score_track(track: pd.DataFrame, gt: pd.DataFrame, occ: set[int]) -> dict:
    """gt: load_ball_gt çıktısı + 'oov' (kadraj dışı) sütunu."""
    t = track.set_index("frame").join(gt, rsuffix="_gt", how="inner")
    t = t[t.x_gt.notna()]   # anotasyonu olmayan kareler (drone'da ~%12) değerlendirilmez
    t["tol"] = np.maximum(10.0, t[["w", "h"]].max(axis=1))
    t["err"] = np.hypot(t.x - t.x_gt, t.y - t.y_gt)
    t["occ"] = t.index.isin(list(occ))
    vis = t[~t.occ & ~t.oov]
    oc = t[t.occ & ~t.oov]
    # Yanlış konum: sistem bir konum veriyor ama top orada değil (kadraj dışıyken
    # konum vermek de yanlıştır). Örtülü karelerde tahmine geniş tolerans tanınır.
    given = t[t.status != LOST]
    wrong = given.oov | (given.err > np.where(given.occ, 3, 1) * given.tol)
    return {
        "görünür isabet": float((vis.err <= vis.tol).mean()),
        "görünür kayıp": float((vis.status == LOST).mean()),
        "örtülü isabet": float((oc.err <= 2 * oc.tol).mean()),
        "yanlış konum": float(wrong.mean()) if len(given) else 0.0,
        "ort. hata (px)": float(vis.err[vis.err <= vis.tol].mean()),
    }


def load_gt(source: VideoSource):
    gt = load_ball_gt(source.video, source)
    gt["oov"] = out_of_view(gt, source)
    return gt, occluded_frames(gt, load_players_gt(source.video, source))


def evaluate(video=config.DEFAULT_VIDEO, frame_filter=None) -> pd.DataFrame:
    source = VideoSource(video)
    cands = ball_candidates_for(source)
    gt, occ = load_gt(source)
    if frame_filter is not None:
        gt = gt[frame_filter(gt.index)]
    methods = {
        "tek kare (Adım 4)": single_frame(cands),
        "çevrimiçi Kalman": track_ball_online(cands),
        "çevrimdışı DP + Kalman": track_ball_offline(cands, source.field_model(), source.fps,
                                                     source.camera.get("BALL_DP_METRIC_GATING"), source.camera),
    }
    return pd.DataFrame({k: score_track(v, gt, occ) for k, v in methods.items()}).T


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    video = args.video or config.TEST_VIDEOS[args.camera]
    res = evaluate(video)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(res)
    out = config.OUTPUT_DIR / "eval"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"ball_tracking_eval_{VideoSource(video).camera.name}.csv")


if __name__ == "__main__":
    main()
