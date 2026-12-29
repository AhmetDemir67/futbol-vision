"""
İnce ayarlı top modelinin değerlendirmesi (tam kare, imgsz 1920).

  1. Yakalama: gözle doğrulanmış top karelerinin kaçında model topu buluyor (merkez <= max(10 px, çap) uzakta).
     Etiketler hazır modelin tespitlerinden doğduğu için hazır model bu ölçüde kayırılır; adil karşılaştırma
     "ara değer" kareleridir (hazır modelin KAÇIRDIĞI, izin iki ucundan doldurulan kareler).
  2. Kesinlik: modelin tespitlerinden rastgele 48 kesit -> ızgara, gözle sayılır.
  3. Kapsama: karelerin kaçında en az bir tespit var.

    python -m src.training.yolo_eval --videolar halisaha_veri3,halisaha_gol4 --model models/top_v1.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
from src.detection.yolo_detector import BALL, run_video
from src.training.ball_tracks import GRID_DIR, LABEL_DIR, VIDEO_DIR, _crop, _read_frames

import cv2


def detections(video: str, weights: str, conf: float) -> pd.DataFrame:
    pre = "yolo11x" in weights
    d = run_video(VIDEO_DIR / f"{video}.mp4", weights, imgsz=1920, conf=0.05, classes=(BALL,) if pre else (0,),
                  batch=4)
    d = d[(d.conf >= conf) & (d.cls == (BALL if pre else 0))]
    return d.assign(x=(d.x1 + d.x2) / 2, y=(d.y1 + d.y2) / 2, d=np.maximum(d.x2 - d.x1, d.y2 - d.y1))


def recall(lab: pd.DataFrame, det: pd.DataFrame) -> float:
    by = {f: g[["x", "y"]].to_numpy() for f, g in det.groupby("frame")}
    hit = [len(by.get(r.frame, [])) and np.hypot(*(by[r.frame] - [r.x, r.y]).T).min() <= max(10, r.d)
           for r in lab.itertuples()]
    return float(np.mean(hit)) if hit else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videolar", default="halisaha_veri3,halisaha_gol4")
    ap.add_argument("--model", default="models/top_v1.pt")
    ap.add_argument("--esikler", default="0.1,0.25,0.4")
    ap.add_argument("--izgara", type=float, default=0.25, help="kesinlik ızgarası için güven eşiği")
    a = ap.parse_args()
    lab = pd.concat([pd.read_csv(f) for f in sorted(LABEL_DIR.glob("halisaha_top_dogrulanmis_*.csv"))])
    rows = []
    for v in a.videolar.split(","):
        L = lab[lab.video == v]
        n = int(cv2.VideoCapture(str(VIDEO_DIR / f"{v}.mp4")).get(cv2.CAP_PROP_FRAME_COUNT))
        for w in ("models/yolo11x.pt", a.model):
            for c in map(float, a.esikler.split(",")):
                d = detections(v, w, c)
                rows.append({"video": v, "model": w.split("/")[-1], "esik": c,
                             "yakalama_tum": round(recall(L, d), 3),
                             "yakalama_ara_deger": round(recall(L[L.kaynak == "ara_deger"], d), 3),
                             "kapsama": round(d.frame.nunique() / n, 3), "tespit/kare": round(len(d) / n, 2)})
    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    out = config.OUTPUT_DIR / f"yolo_eval_{a.model.split('/')[-1][:-3]}.csv"
    r.to_csv(out, index=False)
    # kesinlik ızgarası
    rng = np.random.default_rng(0)
    smp = []
    for v in a.videolar.split(","):
        d = detections(v, a.model, a.izgara)
        smp.append(d.iloc[rng.choice(len(d), min(24, len(d)), replace=False)].assign(video=v))
    s = pd.concat(smp).reset_index(drop=True)
    tiles = []
    for v, g in s.groupby("video", sort=False):
        ims = _read_frames(v, g.frame)
        for k, r in g.iterrows():
            t = _crop(ims[int(r.frame)], r.x, r.y, r.d)
            cv2.putText(t, str(k), (3, 15), 0, 0.5, (0, 0, 255), 2); tiles.append(t)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
    img = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    p = GRID_DIR / f"kesinlik_{a.model.split('/')[-1][:-3]}.jpg"
    cv2.imwrite(str(p), img)
    print(p)


if __name__ == "__main__":
    main()
