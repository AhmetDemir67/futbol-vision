"""
Büyük ölçüm seti: arşivdeki TÜM etiketli 30 sn'lik klipler (yan açı 66 klip = 33 dk,
drone 60 klip = 30 dk). Bunun öncesinde ayarlar yalnızca 2 x 2 dk'lık test klipleriyle
(verinin ~%12'si) seçiliyordu; küçük farklar gürültüden ayırt edilemiyordu ve sistem
o dakikalara "ezber" yapabilirdi (ör. uzak kenara yakın oyuncuların hiç bulunamaması,
2 dk klipte o bölgede oyuncu olmadığından hiç görülmemişti).

Bölme (sabit kural, sonuçlara bakmadan konuldu):
  - dev  (ayar seti) : 4 dakikalık blokların çiftleri (dosya saniyesi // 240 çift) + önceden
                       geliştirmede kullanılan dakikalar (2 dk ve gol klipleri)
  - test (rapor seti): geri kalanlar. Parametreler YALNIZCA dev'de seçilir; test en sonda ölçülür.

    python -m src.evaluation.benchmark --camera wide --set dev --jobs 4
    python -m src.evaluation.benchmark --camera drone --set test
    python -m src.evaluation.benchmark --camera wide --what ball
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config
from cameras import CAMERAS

# Geliştirme sırasında kullanılan (görülmüş) dosya saniyesi aralıkları -> her zaman dev
# (yan 300-330: uzak kenar teşhisinde incelendi -> görülmüş sayılır)
SEEN_SEC = {"wide": [(0, 120), (300, 330), (1320, 1440)], "drone": [(0, 120), (1110, 1230)]}
BLOCK_SEC = 240


def _secs(video: Path) -> tuple[int, int]:
    m = re.search(r"_(\d{4})_(\d{4})$", Path(video).stem)
    return int(m.group(1)), int(m.group(2))


def split_of(video: Path, camera: str) -> str:
    a, b = _secs(video)
    if any(a < e and b > s for s, e in SEEN_SEC[camera]):
        return "dev"
    return "dev" if (a // BLOCK_SEC) % 2 == 0 else "test"


def _has_gt(video: Path) -> bool:
    from src.evaluation.soccertrack import clip_csvs_for_video
    try:
        clip_csvs_for_video(video)
        return True
    except (FileNotFoundError, ValueError):
        return False


def clips(camera: str, which: str = "all") -> list[Path]:
    """Etiketi (anotasyonu) olan arşiv klipleri; which: dev | test | all."""
    cam = CAMERAS[camera]
    vids = sorted((config.ROOT_DIR / "archive" / cam.archive_subdir / "videos").glob("*.mp4"))
    vids = [v for v in vids if _has_gt(v)]
    return [v for v in vids if which == "all" or split_of(v, camera) == which]


def eval_players_clip(video: Path) -> dict:
    """Bir klipte oyuncu tespiti (P/R) ve takibi (MOTA, IDF1, ID değişimi)."""
    from src.detection.player_detector import detect_video_players
    from src.evaluation.eval_player_tracking import evaluate_tracks
    from src.evaluation.eval_players import gt_anchors, match
    from src.preprocessing.video_source import VideoSource
    from src.tracking.player_tracker import track_players

    src = VideoSource(video)
    det = detect_video_players(src, progress=False)
    gt = gt_anchors(src)
    m = match(det, gt)
    tr = track_players(det, src.field_model(), src.fps, src.camera)
    r = evaluate_tracks(tr, gt)
    return {"klip": video.stem, "P": len(m) / max(1, len(det)), "R": len(m) / max(1, len(gt)),
            "MOTA": r["MOTA"], "IDF1": r["IDF1"], "IDsw": r["ID değişimi"],
            "iz": r["iz (ID) sayısı"], "takım": r["takım doğruluğu"]}


def eval_ball_clip(video: Path) -> dict:
    """
    Bir klipte top takibi: demodaki ile AYNI hat (oyuncu takibi + track_ball). Ölçüler
    eval_ball_tracking.score_track ile: görünür isabet / kayıp, örtülü isabet, yanlış konum.
    """
    from src.detection.player_detector import detect_video_players
    from src.evaluation.eval_ball_tracking import load_gt, score_track
    from src.preprocessing.video_source import VideoSource
    from src.tracking.ball_tracker import track_ball
    from src.tracking.player_tracker import track_players

    src = VideoSource(video)
    tracks = track_players(detect_video_players(src, progress=False), src.field_model(), src.fps, src.camera)
    ball = track_ball(src, tracks)
    gt, occ = load_gt(src)
    r = score_track(ball, gt, occ)
    vis = gt[gt.x.notna() & ~gt.oov]
    return {"klip": video.stem, "görünür kare": len(vis), **r}


WHAT = {"players": (eval_players_clip, "IDF1"), "ball": (eval_ball_clip, "görünür isabet")}


def _call(job):
    """İşçi süreçte: ayar değişikliklerini (config ve kamera profili) uygula, klibi ölç."""
    what, video, overrides = job
    from cameras import CAMERAS as cams
    for k, v in (overrides or {}).items():
        setattr(config, k, v)
        for cam in cams.values():                 # kamera profilindeki özel değeri de ez
            if k in cam.overrides:
                cam.overrides[k] = v
    return WHAT[what][0](video)


def run(camera: str, which: str = "dev", jobs: int = 1, what: str = "players", log=print,
        overrides: dict | None = None, save: bool = True) -> pd.DataFrame:
    """overrides: denenecek ayarlar, ör. {"PLAYER_TEAM_MISMATCH_COST": 1.0} (parametre taraması)."""
    key = WHAT[what][1]
    vids = clips(camera, which)
    log(f"{camera} / {which} / {what}: {len(vids)} klip" + (f"  ayar: {overrides}" if overrides else ""))
    rows = []
    jobs_ = [(what, v, overrides) for v in vids]
    results = ProcessPoolExecutor(jobs).map(_call, jobs_) if jobs > 1 else map(_call, jobs_)
    for r in results:
        rows.append(r)
        log(f"  {r['klip']}: {key} {r[key]:.3f}")
    df = pd.DataFrame(rows)
    if not save:
        return df
    out = config.OUTPUT_DIR / "eval" / f"benchmark_{what}_{camera}_{which}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def summary(df: pd.DataFrame, what: str = "players") -> pd.Series:
    """Klip ortalaması + en kötü klip (ortalama iyi görünürken çöken dakikalar gizlenmesin)."""
    if what == "ball":
        w = df["görünür kare"]          # top görünür kare sayısıyla ağırlıklı (topsuz klipler ağırlıksız)
        cols = ["görünür isabet", "görünür kayıp", "örtülü isabet", "yanlış konum"]
        s = pd.Series({c: float(np.nansum(df[c] * w) / w[df[c].notna()].sum()) for c in cols})
        key = "görünür isabet"
    else:
        s = df[["P", "R", "MOTA", "IDF1", "IDsw", "takım"]].mean()
        key = "MOTA"
    s[f"en kötü {key}"] = df[key].min()
    s["en kötü klip"] = df.loc[df[key].idxmin(), "klip"]
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(CAMERAS), default="wide")
    ap.add_argument("--set", dest="which", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--what", choices=list(WHAT), default="players")
    a = ap.parse_args()
    df = run(a.camera, a.which, a.jobs, a.what)
    print(summary(df, a.what).to_string())


if __name__ == "__main__":
    main()
