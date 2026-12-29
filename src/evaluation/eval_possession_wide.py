"""
Yan açı TEK BAŞINA (drone eşi olmadan) topa sahip olma / pas / şut değerlendirmesi.

Gerçek: DRONE etiketleri (tepeden: top yere düşen noktasıyla, oyuncular doğru yerde). Yan açının
kendi etiketlerinde havadaki top sahaya yanlış yansır (top 5 m havada iken zemin izdüşümü
metrelerce kayar). İki kamera aynı maçın aynı zaman çizelgesinde: yan açı parçası k -> global
kare 750k.., drone parçası j -> 900j.. (drone dosyası 29.97 fps yazsa da gerçek 25 fps).
Sistem: yalnız yan açının kendi oyuncu ve top takibi.
Şut etiketleri (data/labels/sut_etiketleri.csv, drone klipleri) aynı zaman çizelgesine çevrilir.

    python -m src.evaluation.eval_possession_wide --set dev
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.analytics.possession import defending_goals, ownership, passes, shots
from src.evaluation.eval_possession import (SHOT_LABELS, _side_team, gt_inputs, match_passes, score_shots,
                                            system_inputs)

DRONE_DIR = config.ROOT_DIR / "archive" / "top_view" / "videos"
WIDE_CLIP, DRONE_CLIP = 750, 900


def drone_truth(wide_video: Path, n_frames: int, align: bool = True):
    """
    Yan açı klibinin karelerine çevrilmiş drone etiketleri: (oyuncular, top, şut etiketleri).
    align: iki kameranın saat kayması (maç sonuna doğru ~1.8 sn) her klip için ETİKETLİ oyuncu konumlarından
    bulunur (yalnız ölçüm; sistemin kendisi kaymayı kendi izlerinden bulur: multicam.estimate_shift).
    """
    from src.evaluation.eval_events import global_start
    from src.preprocessing.video_source import VideoSource
    from src.tracking.multicam import estimate_shift

    gw = global_start(wide_video, "wide")
    pad = 100 if align else 0
    gw -= pad
    n_frames += 2 * pad
    tr, bl = [], []
    for j in range(gw // DRONE_CLIP, (gw + n_frames - 1) // DRONE_CLIP + 1):
        v = DRONE_DIR / f"D_20220220_1_{30 * j:04d}_{30 * j + 30:04d}.mp4"
        if not v.exists():
            continue
        t, b = gt_inputs(VideoSource(v))
        for d in (t, b):
            d["frame"] = d.frame + j * DRONE_CLIP - gw
        tr.append(t)
        bl.append(b)
    tracks, ball = pd.concat(tr), pd.concat(bl)
    d = 0
    if align:
        wt, _ = gt_inputs(VideoSource(wide_video))
        d = estimate_shift(wt, tracks.assign(frame=tracks.frame - pad), 0, search=60)
    for x in (tracks, ball):
        x["frame"] = x.frame - pad - d
    n_frames -= 2 * pad
    gw += pad
    keep = lambda x: x[(x.frame >= 0) & (x.frame < n_frames)].reset_index(drop=True)
    tracks, ball = keep(tracks), keep(ball)
    labels = pd.DataFrame(columns=["klip", "t_sec", "x", "y", "etiket"])
    if SHOT_LABELS.exists():
        lab = pd.read_csv(SHOT_LABELS)
        j = lab.klip.str.extract(r"_(\d{4})_\d{4}$")[0].astype(int) // 30
        wf = j * DRONE_CLIP + lab.frame - gw - d
        labels = lab[(wf >= 0) & (wf < n_frames)].assign(t_sec=wf / 25.0)
    return tracks, ball, labels


def eval_clip(video: Path) -> dict:
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    n = src.info.frame_count
    tg, bg, labels = drone_truth(video, n)
    ts, bs = system_inputs(src)
    res = {}
    for name, (tracks, ball) in (("gt", (tg, bg)), ("sys", (ts, bs))):
        own = ownership(tracks, ball, src.fps)
        side = _side_team(tracks)
        own["side"] = own.team.map(side).fillna(-1).astype(int)
        ps = passes(own, tracks, src.fps)
        ps["team"] = ps.team.map(side)
        sh = shots(own, src.fps, defending_goals(tracks))
        res[name] = (own, ps, sh)
    (og, pg, _), (os_, psys, shs) = res["gt"], res["sys"]
    live = og.loc[~og.dead, "frame"]
    og_, os_l = og[og.frame.isin(live)], os_[os_.frame.isin(live)]
    j = og_[["frame", "side"]].merge(os_l[["frame", "side"]], on="frame", suffixes=("_gt", "_sys"))
    both = j[(j.side_gt >= 0) & (j.side_sys >= 0)]
    sh = score_shots(shs, labels)
    return {"klip": video.stem,
            "gt T0 kare": int((og_.side == 0).sum()), "gt sahipli kare": int((og_.side >= 0).sum()),
            "sistem T0 kare": int((os_l.side == 0).sum()), "sistem sahipli kare": int((os_l.side >= 0).sum()),
            "uyum kare": int((both.side_gt == both.side_sys).sum()), "ortak kare": len(both),
            "gt pas": len(pg), "sistem pas": len(psys), "eşleşen pas": match_passes(pg, psys, src.fps),
            **{f"şut {k}": v for k, v in sh.items()}}


def summary(df: pd.DataFrame) -> pd.Series:
    tp, fp, fn, ign = (int(df[f"şut {k}"].sum()) for k in ("tp", "fp", "fn", "belirsiz"))
    return pd.Series({
        "maç düzeyi sahiplik T0: gerçek": 100 * df["gt T0 kare"].sum() / df["gt sahipli kare"].sum(),
        "maç düzeyi sahiplik T0: sistem": 100 * df["sistem T0 kare"].sum() / df["sistem sahipli kare"].sum(),
        "kare düzeyi takım uyumu": df["uyum kare"].sum() / max(1, df["ortak kare"].sum()),
        "sahibi bilinen kare (sistem / gerçek)": df["sistem sahipli kare"].sum() / max(1, df["gt sahipli kare"].sum()),
        "pas kesinliği": df["eşleşen pas"].sum() / max(1, df["sistem pas"].sum()),
        "pas duyarlılığı": df["eşleşen pas"].sum() / max(1, df["gt pas"].sum()),
        "şut: doğru / yanlış / kaçan / belirsiz": f"{tp} / {fp} / {fn} / {ign}",
    })


def run(which: str = "dev", jobs: int = 4) -> pd.DataFrame:
    from src.evaluation.benchmark import clips

    with ProcessPoolExecutor(jobs) as ex:
        return pd.DataFrame(list(ex.map(eval_clip, clips("wide", which))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="which", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    df = run(a.which, a.jobs)
    out = config.OUTPUT_DIR / "eval" / f"possession_wide_{a.which}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(summary(df).apply(lambda v: round(v, 3) if isinstance(v, float) else v).to_string())


if __name__ == "__main__":
    main()
