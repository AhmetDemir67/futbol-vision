"""
Topa sahip olma ve pas değerlendirmesi (drone, arşiv klipleri).

"Gerçek" değerler veri setinin etiketlerinden AYNI kuralla (possession.py) hesaplanır:
gerçek top konumu + gerçek oyuncu konumları ve kimlikleri. Sistem kendi top takibi ve
oyuncu takibiyle hesaplar. Karşılaştırma:
  - sahiplik yüzdesi farkı (takım 0 için, yüzde puanı)
  - kare düzeyinde "topa sahip takım" uyumu (ikisinin de bildiği karelerde)
  - pas: gerçek pas, sistemde ±PASS_DT_SEC içinde, başlangıcı ve bitişi PASS_POS_M içinde ve
    aynı sonuçlu (başarılı / kayıp) bir pasla eşleşirse bulunmuş sayılır -> kesinlik / duyarlılık

    python -m src.evaluation.eval_possession --set dev
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.analytics.possession import defending_goals, ownership, passes, possession_share, shots

SHOT_LABELS = config.DATA_DIR / "labels" / "sut_etiketleri.csv"   # elle doğrulanmış şut etiketleri (drone)
PASS_DT_SEC = 0.6
PASS_POS_M = 4.0
BALL_STATUSES = ("detected", "predicted", "held")   # sahiplik için kullanılan top konumları
FRAME_TEAMS = True                                    # sahiplikte kare düzeyi takım (possession.frame_teams)


def gt_inputs(src):
    """Etiketlerden: oyuncu izleri (frame, player_id, team, field_x, field_y) ve top (frame, fx, fy)."""
    from src.evaluation.soccertrack import load_ball_gt, load_players_gt

    m = src.field_model()
    pl = load_players_gt(src.video, src)
    if src.camera.get("PLAYER_ANCHOR") == "center":
        P = m.to_field(np.c_[pl.left + pl.w / 2, pl.top + pl.h / 2])
    else:
        P = m.to_field(np.c_[pl.x_foot, pl.y_foot])
    tracks = pd.DataFrame({"frame": pl.frame, "player_id": pl.team * 100 + pl.player_id, "team": pl.team,
                           "field_x": P[:, 0], "field_y": P[:, 1]})
    b = load_ball_gt(src.video, src)
    b = b[b.x.notna()]
    B = m.to_field(b[["x", "y"]].to_numpy(float))
    ball = pd.DataFrame({"frame": b.index.to_numpy(), "fx": B[:, 0], "fy": B[:, 1]})
    return tracks, ball


def system_inputs(src):
    from src.detection.player_detector import detect_video_players
    from src.tracking.ball_tracker import track_ball
    from src.tracking.player_tracker import track_players

    m = src.field_model()
    tracks = track_players(detect_video_players(src, progress=False), m, src.fps, src.camera)
    b = track_ball(src, tracks)
    if FRAME_TEAMS:
        from src.analytics.possession import frame_teams
        tracks = frame_teams(tracks, src.fps)
    b = b[b.status.isin(BALL_STATUSES) & b.x.notna()]
    B = m.to_field(b[["x", "y"]].to_numpy(float))
    ball = pd.DataFrame({"frame": b.frame.to_numpy(), "fx": B[:, 0], "fy": B[:, 1], "status": b.status.to_numpy()})
    return tracks, ball


def _side_team(tracks) -> dict[int, int]:
    """Takım -> 0 (sol kaleyi savunan) / 1 (sağ): sistem ve GT takım numaralarını hizalamak için."""
    from src.analytics.possession import defending_goals
    return {t: int(gx > 0) for t, gx in defending_goals(tracks).items()}


def match_passes(gt: pd.DataFrame, pr: pd.DataFrame, fps: float) -> int:
    used, hit = set(), 0
    for g in gt.itertuples():
        best = None
        for p in pr.itertuples():
            if p.Index in used or abs(p.t_sec - g.t_sec) > PASS_DT_SEC or p.basarili != g.basarili:
                continue
            d0 = np.hypot(p.x0 - g.x0, p.y0 - g.y0)
            d1 = np.hypot(p.x1 - g.x1, p.y1 - g.y1)
            if d0 <= PASS_POS_M and d1 <= PASS_POS_M:
                score = abs(p.t_sec - g.t_sec)
                if best is None or score < best[0]:
                    best = (score, p.Index)
        if best is not None:
            used.add(best[1])
            hit += 1
    return hit


def score_shots(det: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """
    Şut tespitlerini ELLE DOĞRULANMIŞ etiketlere karşı sayar (±1 sn, ±5 m).
    "belirsiz" etiketli anlara denk gelen tespitler sayılmaz (ne doğru ne yanlış).
    """
    lab = labels.reset_index(drop=True)
    used, tp, fp, ign = set(), 0, 0, 0
    for d in det.itertuples():
        m = [k for k, l in lab.iterrows() if k not in used and abs(l.t_sec - d.t_sec) <= 1.0
             and np.hypot(l.x - d.x, l.y - d.y) <= 5.0]
        if not m:
            fp += 1
            continue
        used.add(m[0])
        e = lab.etiket[m[0]]
        tp += e == "sut"
        fp += e == "degil"
        ign += e == "belirsiz"
    fn = int(((lab.etiket == "sut") & ~lab.index.isin(list(used))).sum())
    return {"tp": int(tp), "fp": int(fp), "fn": fn, "belirsiz": int(ign)}


def eval_clip(video: Path) -> dict:
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    out = {"klip": video.stem}
    res = {}
    for name, fn in (("gt", gt_inputs), ("sys", system_inputs)):
        tracks, ball = fn(src)
        own = ownership(tracks, ball, src.fps)
        side = _side_team(tracks)
        own["side"] = own.team.map(side).fillna(-1).astype(int)
        ps = passes(own, tracks, src.fps)
        ps["team"] = ps.team.map(side)
        sh = shots(own, src.fps, defending_goals(tracks))
        sh["team"] = sh.team.map(side)
        res[name] = (own, ps, sh)
    labels = pd.read_csv(SHOT_LABELS) if SHOT_LABELS.exists() else pd.DataFrame(columns=["klip", "t_sec", "x", "y", "etiket"])
    labels = labels[labels.klip == video.stem]
    shot_gt_rule = score_shots(res["gt"][2], labels)       # kural GERÇEK veride: kuralın kendisi doğru mu
    shot_sys = score_shots(res["sys"][2], labels)          # kural SİSTEM verisinde: uçtan uca
    (og, pg, shg), (os_, psys, shs) = res["gt"], res["sys"]
    used, sh_hit = set(), 0
    for g in shg.itertuples():
        for p in shs.itertuples():
            if p.Index not in used and abs(p.t_sec - g.t_sec) <= 1.0 and np.hypot(p.x - g.x, p.y - g.y) <= 5.0:
                used.add(p.Index); sh_hit += 1
                break
    # ölü top kareleri (gerçek topa göre) sahiplik ölçümüne katılmaz; tanım iki tarafta da aynı
    live = og.loc[~og.dead, "frame"]
    og_, os_l = og[og.frame.isin(live)], os_[os_.frame.isin(live)]
    sg = og_[og_.side >= 0].side.value_counts(normalize=True).get(0, np.nan)
    ss = os_l[os_l.side >= 0].side.value_counts(normalize=True).get(0, np.nan)
    j = og_[["frame", "side"]].merge(os_l[["frame", "side"]], on="frame", suffixes=("_gt", "_sys"))
    both = j[(j.side_gt >= 0) & (j.side_sys >= 0)]
    hit = match_passes(pg, psys, src.fps)
    out.update({"gt sahiplik T0": sg, "sistem sahiplik T0": ss,
                "gt T0 kare": int((og_.side == 0).sum()), "gt sahipli kare": int((og_.side >= 0).sum()),
                "sistem T0 kare": int((os_l.side == 0).sum()), "sistem sahipli kare": int((os_l.side >= 0).sum()),
                "kare uyumu": float((both.side_gt == both.side_sys).mean()) if len(both) else np.nan,
                "sahibi bilinen kare (sistem)": float((os_.side >= 0).mean()),
                "gt pas": len(pg), "sistem pas": len(psys), "eşleşen pas": hit,
                "gt başarılı pas": int(pg.basarili.sum()), "sistem başarılı pas": int(psys.basarili.sum()),
                "gt şut": len(shg), "sistem şut": len(shs), "eşleşen şut": sh_hit,
                **{f"kural/gerçek {k}": v for k, v in shot_gt_rule.items()},
                **{f"sistem {k}": v for k, v in shot_sys.items()}})
    return out


MIN_LIVE_FRAMES = 125      # klip düzeyi yüzde için en az ~5 sn canlı oyun (korner beklemesi gibi klipler)


def summary(df: pd.DataFrame) -> pd.Series:
    ok = df["gt sahipli kare"] >= MIN_LIVE_FRAMES
    d = (df["sistem sahiplik T0"] - df["gt sahiplik T0"])[ok].abs() * 100
    pooled_gt = df["gt T0 kare"].sum() / df["gt sahipli kare"].sum()
    pooled_sys = df["sistem T0 kare"].sum() / df["sistem sahipli kare"].sum()
    s = pd.Series({
        "maç düzeyi sahiplik T0: gerçek": 100 * pooled_gt,
        "maç düzeyi sahiplik T0: sistem": 100 * pooled_sys,
        "klip sayısı (>= 5 sn canlı oyun)": int(ok.sum()),
        "sahiplik farkı (yüzde puanı), ortanca": d.median(),
        "sahiplik farkı, ortalama": d.mean(),
        "sahiplik farkı, en kötü": d.max(),
        "kare düzeyi takım uyumu": df["kare uyumu"].mean(),
        "sahibi bilinen kare (sistem)": df["sahibi bilinen kare (sistem)"].mean(),
        "pas kesinliği": df["eşleşen pas"].sum() / max(1, df["sistem pas"].sum()),
        "pas duyarlılığı": df["eşleşen pas"].sum() / max(1, df["gt pas"].sum()),
        "gt pas / klip": df["gt pas"].mean(),
        "sistem pas / klip": df["sistem pas"].mean(),
    })
    for who in ("kural/gerçek", "sistem"):
        tp, fp, fn = (df[f"{who} {k}"].sum() for k in ("tp", "fp", "fn"))
        s[f"şut ({who}): doğru / yanlış / kaçan / belirsiz"] = f"{tp} / {fp} / {fn} / {df[f'{who} belirsiz'].sum()}"
    return s


def main() -> None:
    from src.evaluation.benchmark import clips

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="which", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    vids = clips("drone", a.which)
    with ProcessPoolExecutor(a.jobs) as ex:
        df = pd.DataFrame(list(ex.map(eval_clip, vids)))
    out = config.OUTPUT_DIR / "eval" / f"possession_drone_{a.which}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(summary(df).apply(lambda v: round(v, 3) if isinstance(v, (int, float)) else v).to_string())


if __name__ == "__main__":
    main()
